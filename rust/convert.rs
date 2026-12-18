//! The "drop-in engine" conversion surface: `prefix_to_infix`, `infix_to_prefix`,
//! `convert_expression`, `parse`. These let flash-ansr swap the whole `simplipy_engine` object for
//! the Rust port (it calls `is_valid` / `prefix_to_infix` / `infix_to_prefix` / `parse` on the engine
//! OBJECT), not just route `.simplify`.

use crate::operators::{core_precedence, pow1_power, pow_power, Operators};
use crate::utils::is_numeric_string;

/// How `prefix_to_infix` renders power operators (the `power` parameter).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Power {
    /// `'func'`: keep engine names (`pow(a, b)`, `pow2(x)`). The DEFAULT and dominant deployment mode.
    Func,
    /// `'**'`: Python-style exponentiation (`a ** b`, `x**2`, `x**(1/2)`).
    StarStar,
}

/// `op_associativity`: a LOCAL hardcoded map, NOT from config. Absent operators
/// default to `'left'`. Only `+,-,*,/` (left) and `**,pow` (right) appear.
fn associativity(op: &str) -> &'static str {
    match op {
        "**" | "pow" => "right",
        _ => "left", // +,-,*,/ and the default
    }
}

/// A render-stack element: `(rendered_str, precedence, root_operator)`.
type Item = (String, f64, Option<String>);

/// `prefix_to_infix`: renders a prefix token list to an infix
/// string with minimal parentheses. Returns `Err` where Python raises `ValueError` (malformed prefix:
/// too few / too many operands) -- the FFI maps that to a Python `ValueError`.
///
/// The contract-critical points:
///  * precedence is f64 (`neg`=2.5 sits strictly between `*`=2 and `pow`=3).
///  * THREE distinct unary comparison operators: `neg` strict `<`, `inv` `<=`, `pow{N}`-under-`**`
///    `<=`. Do not unify them.
///  * `inv` PUSHES `op_precedence['/']` (=2) as its node precedence, not its own 4.
///  * under `realization=True`, a realization containing `'.'` renders pure func-form and PREEMPTS the
///    neg/inv/pow special-cases (so only `+,-,*` are ever infix); checked BEFORE `power`.
///  * an equal-precedence right operand always keeps its parens (no flattening), coordinated with
///    the associativity-respecting `infix_to_prefix` so prefix<->infix round-trips.
///  * spacing is load-bearing: `a + b` (spaces) vs `x**2` / `-x` / `1/x` (no spaces).
pub fn prefix_to_infix(
    tokens: &[String],
    ops: &Operators,
    power: Power,
    realization: bool,
) -> Result<String, String> {
    render(tokens, ops, power, realization, None, "")
}

/// The levels of nested rendering at which [`prefix_to_assignments`] gives a node a line of its
/// own by default: far below the 200 nested parentheses Python's parser reads, and high enough
/// that lines are rare (Python compiles each statement at a cost of its own; a line per node made
/// small expressions 27-79 % slower to compile). Every height of at least 2 evaluates the same
/// operations in the same order; 2 gives every operator node a line.
pub const LINE_HEIGHT: usize = 32;

/// [`prefix_to_infix`] in SINGLE-ASSIGNMENT form: lines `(name, rendering)` and the rendering of
/// the whole, which read the lines' names. A node whose nested rendering reaches `height` levels
/// (a leaf one level, a node one more than its deepest operand, a line's name a leaf) is a line
/// of its own, and so is every operand that Python evaluates before an operand holding a line (a
/// leaf excepted: reading one does nothing); the rest renders nested, as [`prefix_to_infix`]
/// renders it. The lines come in the order Python evaluates the nested rendering, each named
/// `temporary` and its place in that order, so they run the nested rendering's operations in its
/// order, and no line nests `height` levels or more: an expression of any depth parses as Python
/// source. `height` 2 gives every operator node a line.
pub fn prefix_to_assignments(
    tokens: &[String],
    ops: &Operators,
    power: Power,
    realization: bool,
    temporary: &str,
    height: usize,
) -> Result<(Vec<(String, String)>, String), String> {
    let mut lines = Vec::new();
    let whole = render(
        tokens,
        ops,
        power,
        realization,
        Some((&mut lines, height.max(2))),
        temporary,
    )?;
    Ok((lines, whole))
}

/// What the single-assignment form knows of an operand while it renders (`render`).
#[derive(Clone, Copy)]
struct Inline {
    /// the operator node's token index while the node renders nested (`None`: a leaf, or the
    /// name of a line)
    node: Option<usize>,
    /// the levels of its nested rendering
    height: usize,
    /// whether a line computes a part of it
    lined: bool,
}

/// A leaf, or the name of a line computing nothing else: one level.
const LEAF: Inline = Inline {
    node: None,
    height: 1,
    lined: false,
};

/// How [`render`] reads `token`: the operator it spells (a realization spelling read back), its
/// canonical operator (an alias resolved), and its arity (`None`: a leaf). A token is an operator
/// when its canonical spelling is an operator token, it spells an alias, or the infix tables give
/// it an arity; its arity is the infix tables' (1 when they give none).
fn render_reading<'a>(token: &'a str, ops: &'a Operators) -> (&'a str, &'a str, Option<usize>) {
    // operator = realization_to_operator.get(token, token): an already-realized input token
    // (e.g. 'simplipy.operators.sin') maps back to canonical first.
    let operator: &str = ops
        .realization_to_operator
        .get(token)
        .map(|s| s.as_str())
        .unwrap_or(token);
    // canonical_operator = operator_aliases.get(operator, operator).
    let canonical: &str = ops
        .operator_aliases
        .get(operator)
        .map(|s| s.as_str())
        .unwrap_or(operator);
    // membership: 3-way OR.
    let is_op = ops.is_operator_token(canonical)
        || ops.operator_aliases.contains_key(operator)
        || ops.operator_arity_compat.contains_key(canonical);
    // arity = operator_arity_compat.get(canonical, 1).
    let arity = is_op.then(|| {
        ops.operator_arity_compat
            .get(canonical)
            .copied()
            .unwrap_or(1) as usize
    });
    (operator, canonical, arity)
}

/// Each operator token's place in the order Python evaluates the nested rendering: arguments
/// left to right, an operator after its arguments (`None` for a leaf, and for an operator a
/// malformed sequence leaves open). The single-assignment lines come in this order, so they run
/// the nested rendering's operations in its order.
fn evaluation_ranks(tokens: &[String], ops: &Operators) -> Vec<Option<usize>> {
    let mut ranks = vec![None; tokens.len()];
    let mut open: Vec<(usize, usize)> = Vec::new(); // (index, arguments still owed)
    let mut next = 0usize;
    for (i, token) in tokens.iter().enumerate() {
        match render_reading(token, ops).2 {
            Some(arity) if arity > 0 => {
                open.push((i, arity));
                continue;
            }
            Some(_) => {
                // an operator of no arguments is complete at once
                ranks[i] = Some(next);
                next += 1;
            }
            None => {} // a leaf
        }
        // an argument of the innermost open operator is complete, and so is every operator
        // it completes
        while let Some(top) = open.last_mut() {
            top.1 -= 1;
            if top.1 > 0 {
                break;
            }
            if let Some((j, _)) = open.pop() {
                ranks[j] = Some(next);
                next += 1;
            }
        }
    }
    ranks
}

/// The renderer behind [`prefix_to_infix`] and [`prefix_to_assignments`] (`assignments`: the
/// lines of the single-assignment form and the height at which a node is a line, `None` for the
/// nested rendering).
fn render(
    tokens: &[String],
    ops: &Operators,
    power: Power,
    realization: bool,
    assignments: Option<(&mut Vec<(String, String)>, usize)>,
    temporary: &str,
) -> Result<String, String> {
    if tokens.is_empty() {
        return Ok(String::new());
    }

    const INF: f64 = f64::INFINITY; // FUNC_PRECEDENCE = TERMINAL_PRECEDENCE
    let mut stack: Vec<Item> = Vec::with_capacity(tokens.len());
    // the single-assignment form: each operator node's place in the evaluation order, the
    // operands' shapes (beside `stack`), and the lines, with their places
    let line_height = assignments.as_ref().map(|(_, height)| *height);
    let ranks = line_height.map(|_| evaluation_ranks(tokens, ops));
    let rank_of = |node: usize| {
        ranks
            .as_ref()
            .and_then(|r| r[node])
            .ok_or_else(|| "Invalid prefix expression: an operator is never complete".to_string())
    };
    let mut inline: Vec<Inline> = Vec::new();
    let mut numbered: Vec<(usize, String)> = Vec::new();

    for (i, token) in tokens.iter().enumerate().rev() {
        let (operator, canonical, arity) = render_reading(token, ops);

        let Some(arity) = arity else {
            // AN INTEGER ZERO WITH A SIGN (`-0`) is the integer 0, as `0` is (an integer has one
            // zero), while the infix text `-0` reads as the negation of 0, float64's -0 in
            // `strict`: it renders as the unsigned spelling, so the rendering reads back as it.
            let token = match token.strip_prefix('-') {
                Some(rest) if is_numeric_string(token) && one_zero(token, rest) => rest,
                _ => token.as_str(),
            };
            // A COMPOUND NUMERIC LEAF spells an operator inside itself: the exact-fraction
            // token `7/3` and the signed `-1/3` are single tokens of the PREFIX language,
            // but the infix language has no atom for them -- they render as the division
            // (and the sign) they contain. Pushing INF here let `* 7/3 7/3` render
            // `7/3 * 7/3`, which re-reads as `((7/3)*7)/3`: a different tree from the one
            // that was serialized. Pushing the precedence of the operator the spelling
            // EMBEDS makes the surrounding parenthesizer bracket it exactly as it brackets
            // the structural spelling, so the rendering re-reads as the same tree.
            let precedence = if token.contains('/') && is_numeric_string(token) {
                if token.starts_with('-') {
                    core_precedence("-").unwrap_or(1.0)
                } else {
                    core_precedence("/").unwrap_or(2.0)
                }
            } else {
                INF
            };
            stack.push((token.to_string(), precedence, None)); // terminal
            inline.push(LEAF);
            continue;
        };

        if stack.len() < arity {
            // ValueError with the RESOLVED operator var (pre-alias).
            return Err(format!(
                "Invalid prefix expression: Not enough operands for operator '{operator}'"
            ));
        }
        // operands_data = [stack.pop() for _ in range(arity)] -> [0]=left, [1]=right.
        let mut operands_data: Vec<Item> = (0..arity).map(|_| stack.pop().unwrap()).collect();
        let mut operands_inline: Vec<Inline> =
            (0..arity).map(|_| inline.pop().unwrap_or(LEAF)).collect();
        // SINGLE ASSIGNMENT, ORDER: Python evaluates the operands left to right, so an operand
        // before one that holds a line is a line too, ahead of it; a leaf needs none
        if line_height.is_some() {
            if let Some(last) = operands_inline.iter().rposition(|o| o.lined) {
                for k in 0..last {
                    if let Some(node) = operands_inline[k].node {
                        let rank = rank_of(node)?;
                        let name = (format!("{temporary}{rank}"), INF, None);
                        numbered.push((rank, std::mem::replace(&mut operands_data[k], name).0));
                        operands_inline[k] = Inline {
                            lined: true,
                            ..LEAF
                        };
                    }
                }
            }
        }

        // write_operator: realization ? realization_map[canonical] : canonical. The map is
        // CLOSED over the core serialization language (`Operators::from_specs` fills any the
        // config omitted from `CORE_SERIALIZATION_OPS`), so a projection can never emit an
        // operator this lookup misses.
        let write_operator: String = if realization {
            ops.operator_realizations
                .get(canonical)
                .cloned()
                .unwrap_or_else(|| canonical.to_string())
        } else {
            canonical.to_string()
        };

        let node = render_node(
            canonical,
            write_operator,
            operands_data,
            arity,
            ops,
            power,
            realization,
        );
        let height = 1 + operands_inline.iter().map(|o| o.height).max().unwrap_or(0);
        let lined = operands_inline.iter().any(|o| o.lined);
        match line_height {
            // SINGLE ASSIGNMENT, NESTING: a node whose rendering reaches the height is a line of
            // its own, named by its place in the evaluation order; it stands for its name, a leaf
            Some(limit) if height >= limit => {
                let rank = rank_of(i)?;
                numbered.push((rank, node.0));
                stack.push((format!("{temporary}{rank}"), INF, None));
                inline.push(Inline {
                    lined: true,
                    ..LEAF
                });
            }
            _ => {
                stack.push(node);
                inline.push(Inline {
                    node: Some(i),
                    height,
                    lined,
                });
            }
        }
    }

    if stack.len() != 1 {
        // Too many operands. The Python message embeds a list-repr of the leftover rendered
        // parts (stack order, reversed vs input); we surface failure-parity, not the exact repr.
        let parts: Vec<String> = stack.iter().map(|(s, _, _)| format!("'{s}'")).collect();
        return Err(format!(
            "Malformed prefix expression: too many operands remain after processing. Stack: [{}]",
            parts.join(", ")
        ));
    }
    if let Some((lines, _)) = assignments {
        numbered.sort_unstable_by_key(|(rank, _)| *rank);
        lines.extend(
            numbered
                .into_iter()
                .map(|(rank, line)| (format!("{temporary}{rank}"), line)),
        );
    }
    Ok(stack.into_iter().next().unwrap().0)
}

/// One operator node's rendering from its operands' (`operands_data`, `[0]` the left): the
/// string, its precedence and its root (the loop of [`render`]).
#[allow(clippy::too_many_arguments)]
fn render_node(
    canonical: &str,
    write_operator: String,
    operands_data: Vec<Item>,
    arity: usize,
    ops: &Operators,
    power: Power,
    realization: bool,
) -> Item {
    const INF: f64 = f64::INFINITY; // FUNC_PRECEDENCE = TERMINAL_PRECEDENCE
                                    // realization '.'-in-name OR arity>2 -> pure func-form, PREEMPTS all special-cases.
    if realization && (write_operator.contains('.') || arity > 2) {
        let joined = join_operands(&operands_data);
        return (
            format!("{write_operator}({joined})"),
            INF,
            Some(canonical.to_string()),
        );
    }

    // current_precedence = op_precedence.get(canonical, op_precedence.get('pow', INF)).
    let mut current_precedence = ops
        .precedence_get(canonical)
        .unwrap_or_else(|| ops.precedence_get("pow").unwrap_or(INF));
    // current_assoc = op_associativity.get(canonical, 'left').
    let mut current_assoc = associativity(canonical);

    if arity == 2 {
        let (mut left_str, left_prec, _left_root) = operands_data[0].clone();
        let (mut right_str, right_prec, right_root) = operands_data[1].clone();
        let mut write_operator = write_operator;

        // `rootn` is a FUNCTION in every dialect: the infix parser reads
        // `rootn(x, n)` as a call, so the generic binary-infix rendering it used to
        // fall into (`x0 rootn 3`) is not merely ugly -- it does not round-trip.
        // Now that even indices survive canonicalization instead of turning into
        // `pow(x, 1/n)`, this path is reached constantly.
        if canonical == "rootn" {
            return (
                format!("{write_operator}({left_str}, {right_str})"),
                INF,
                Some(canonical.to_string()),
            );
        }
        // pow under power='func' -> func-form.
        if canonical == "pow" && power == Power::Func {
            return (
                format!("{write_operator}({left_str}, {right_str})"),
                INF,
                Some(canonical.to_string()),
            );
        }
        // ANY OTHER binary operator has no infix SYMBOL in this language. The reader
        // (`infix_to_prefix`) knows `+ - * /` and `**`; everything else it reads as a
        // function CALL, so the generic binary-infix rendering emitted strings this
        // engine cannot read back (`neg(x0) hypot2 <constant>` for a config-declared
        // `hypot2`) -- a serialization that does not re-parse, the same defect the
        // `rootn` arm above was added for. Config-declared binaries render as calls.
        if !matches!(canonical, "+" | "-" | "*" | "/" | "pow" | "**") {
            // `max` and `min` are lattice bags: a right operand of the same head is one
            // call with it, `max(a, max(b, c))` is `max(a, b, c)`, which the reader nests to
            // the right again (`VARIADIC`), so the rendering re-reads as the same tokens. A
            // realization is a binary function and keeps its nesting.
            let inner = (!realization
                && VARIADIC.contains(&canonical)
                && right_root.as_deref() == Some(canonical))
            .then(|| {
                right_str
                    .strip_prefix(&format!("{write_operator}("))
                    .and_then(|r| r.strip_suffix(')'))
            })
            .flatten();
            let joined = inner.unwrap_or(&right_str);
            return (
                format!("{write_operator}({left_str}, {joined})"),
                INF,
                Some(canonical.to_string()),
            );
        }
        // pow under power='**' -> switch to infix '**', right-assoc.
        if canonical == "pow" && power == Power::StarStar {
            write_operator = "**".to_string();
            current_precedence = ops.precedence_get("**").unwrap_or(current_precedence);
            current_assoc = "right";
        }

        // left paren: left_prec < cur OR (== AND assoc right).
        if left_prec < current_precedence
            || (left_prec == current_precedence && current_assoc == "right")
        {
            left_str = format!("({left_str})");
        }
        // A LEADING UNARY MINUS must parenthesize under '**'
        // regardless of precedence bookkeeping -- a bare negative literal is one
        // atomic-precedence token, so the generic rule above never fires, yet the
        // re-parse (this engine, Python, and SymPy 1.14 alike) binds '**' TIGHTER
        // than the minus: '-2 ** x0' reads as -(2 ** x0), a value change. Measured
        // as an exact bijection: 59/5,494 canonical outputs broke, every one a
        // `pow <negative literal>` base (verify_X10). Composites are already
        // wrapped by the generic rule and never start with '-'.
        if write_operator == "**" && left_str.starts_with('-') {
            left_str = format!("({left_str})");
        }
        // right paren: right_prec < cur OR (== AND assoc left). An equal-precedence right
        // operand always keeps its parens (no flattening) -- paired with the left-assoc parse
        // in `infix_to_prefix`, this preserves prefix<->infix round-trip identity.
        if right_prec < current_precedence
            || (right_prec == current_precedence && current_assoc == "left")
        {
            right_str = format!("({right_str})");
        }
        return (
            format!("{left_str} {write_operator} {right_str}"),
            current_precedence,
            Some(canonical.to_string()),
        );
    }

    if arity == 1 {
        let (mut operand_str, operand_prec, _operand_root) = operands_data[0].clone();
        let is_pow_op = pow_power(canonical).is_some(); // r'pow\d+(?!_)'
        let is_frac_pow_op = pow1_power(canonical).is_some(); // r'pow1_\d+'

        if canonical == "neg" {
            // parens iff operand_prec STRICT-< current.
            if operand_prec < current_precedence {
                operand_str = format!("({operand_str})");
            }
            return (
                format!("-{operand_str}"),
                current_precedence,
                Some(canonical.to_string()),
            );
        }
        if canonical == "inv" {
            // parens iff operand_prec <= current; PUSH op_precedence['/'] (=2), not its own.
            if operand_prec <= current_precedence {
                operand_str = format!("({operand_str})");
            }
            let inv_precedence = ops.precedence_get("/").unwrap_or(current_precedence);
            return (
                format!("1/{operand_str}"),
                inv_precedence,
                Some(canonical.to_string()),
            );
        }
        if power == Power::StarStar && (is_pow_op || is_frac_pow_op) {
            // x**N / x**(1/N); operand parens iff operand_prec <= power_prec.
            let power_precedence = ops.precedence_get("**").unwrap_or(current_precedence);
            if operand_prec <= power_precedence || operand_str.starts_with('-') {
                // the leading-minus arm is render site 2: same defect,
                // same re-parse inversion -- see the binary '**' site's comment.
                operand_str = format!("({operand_str})");
            }
            let rendered = if is_pow_op {
                let exponent = pow_power(canonical).unwrap(); // int(op[3:])
                format!("{operand_str}**{exponent}")
            } else {
                let denominator = pow1_power(canonical).unwrap(); // int(op[5:])
                format!("{operand_str}**(1/{denominator})")
            };
            return (rendered, power_precedence, Some(canonical.to_string()));
        }
        // func fallback.
        return (
            format!("{write_operator}({operand_str})"),
            INF,
            Some(canonical.to_string()),
        );
    }

    // nullary / arity>2 fallback (DEAD for the shipped asset; max arity 2, no nullary ops).
    let joined = join_operands(&operands_data);
    (
        format!("{write_operator}({joined})"),
        INF,
        Some(canonical.to_string()),
    )
}

/// `', '.join(op_str for op_str, _, _ in operands_data)`: join the rendered
/// strings of the popped operands in pop order ([0]=left, ..).
fn join_operands(operands_data: &[Item]) -> String {
    operands_data
        .iter()
        .map(|(s, _, _)| s.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

// ---- infix_to_prefix ----------------------------------------------------------------------------

/// Tokenize the infix string, per the pattern
/// `float_special|<constant>|<c>|number|[A-Za-z_][\w.]*|\*\*|[-+*/^(),]`: scan left to right,
/// at each position take the FIRST alternative (in pattern order) that matches.
/// Numbers/identifiers are emitted as verbatim source substrings. (`\w` is ASCII
/// `[A-Za-z0-9_]`.)
///
/// A CHARACTER OUTSIDE THE GRAMMAR -- one that is not whitespace and starts no alternative
/// (`|`, `!`, `?`, `~`, `$`, brackets, quotes, a NUL, a non-ASCII letter such as a fullwidth
/// `ｘ`) -- is refused, naming the character and its position (counted in characters from 0).
/// It used to be dropped without a token or an error, so `|x0|` read as `x0`, `x0!` as `x0`
/// and `0x1F` as `0*x1F`: text outside the grammar answered as another expression.
///
/// Each token carries whether WHITESPACE separates it from the one before.
///
/// WHITESPACE SEPARATES TOKENS: `sin x0` is two tokens, never the
/// name `sinx0`, and `2 3` is two numbers, never `23`. Two joins survive it, because the text
/// can only mean one thing: `* *` is the power operator (`x0 * * 2` is `x0**2`), and an
/// exponent part after a number joins it (`1 e-5` is `1e-5`; but `1e -5` is `1*e - 5`, since
/// `1e` is no numeral).
fn tokenize_infix(s: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let skip_space = |mut j: usize| {
        while j < n && chars[j].is_whitespace() {
            j += 1;
        }
        j
    };
    let mut tokens: Vec<Token> = Vec::new();
    let mut spaced = false;
    let mut i = 0;
    let push = |tokens: &mut Vec<Token>, text: String, spaced: &mut bool| {
        tokens.push(Token {
            text,
            spaced: *spaced,
        });
        *spaced = false;
    };
    while i < n {
        if chars[i].is_whitespace() {
            i = skip_space(i);
            spaced = true;
            continue;
        }
        // `1 e-5`: an exponent part after whitespace joins the number before it.
        if spaced {
            if let Some(last) = tokens.last_mut() {
                let number_without_exponent =
                    is_number_fullmatch(&last.text) && !last.text.contains(['e', 'E']);
                if let Some(j) = match_exponent(&chars, i).filter(|_| number_without_exponent) {
                    last.text.extend(&chars[i..j]);
                    spaced = false;
                    i = j;
                    continue;
                }
            }
        }
        // The numeric folder's inf/nan tokens stay ATOMIC -- mirrors the Python `float_special`
        // alternation -- else they split on the '(' / '"'. Leads the scan; the token is then
        // classified as a leaf by `is_ident_start` in `infix_to_prefix`.
        if let Some(j) = match_float_special(&chars, i) {
            push(&mut tokens, chars[i..j].iter().collect(), &mut spaced);
            i = j;
            continue;
        }
        if let Some(j) = match_constant(&chars, i) {
            push(&mut tokens, chars[i..j].iter().collect(), &mut spaced);
            i = j;
        } else if let Some(j) = match_number(&chars, i) {
            push(&mut tokens, chars[i..j].iter().collect(), &mut spaced);
            i = j;
        } else if let Some(j) = match_ident(&chars, i) {
            push(&mut tokens, chars[i..j].iter().collect(), &mut spaced);
            i = j;
        } else if chars[i] == '*' && skip_space(i + 1) < n && chars[skip_space(i + 1)] == '*' {
            push(&mut tokens, "**".to_string(), &mut spaced);
            i = skip_space(i + 1) + 1;
        } else if matches!(chars[i], '-' | '+' | '*' | '/' | '^' | '(' | ')' | ',') {
            // ',' is the 2-ary call-syntax argument separator the pretty renderer
            // emits (`rootn(x0, 3)`, `pow(a, b)`). It used to be dropped, which FUSED
            // the two arguments and let operators bind across the boundary:
            // `rootn(x0, x1 - 1)` parsed as rootn(x0 - x1, 1) (a round-trip break of
            // the parser's own output language; 97/2000 fuzz rows).
            push(&mut tokens, chars[i].to_string(), &mut spaced);
            i += 1;
        } else {
            return Err(format!(
                "the infix reader has no token for the character {:?} at position {i} of {s:?}",
                chars[i]
            ));
        }
    }
    Ok(tokens)
}

/// One infix token, and whether whitespace separates it from the one before (see
/// `tokenize_infix`).
struct Token {
    text: String,
    spaced: bool,
}

/// `[eE][+-]?\d+` at `i`, the exponent part `match_number` reads (`1 e5x` is `1e5*x`, as
/// `1e5x` is); the end index, or `None`.
fn match_exponent(s: &[char], i: usize) -> Option<usize> {
    let n = s.len();
    if !(i < n && (s[i] == 'e' || s[i] == 'E')) {
        return None;
    }
    let mut j = i + 1;
    if j < n && (s[j] == '+' || s[j] == '-') {
        j += 1;
    }
    let start = j;
    while j < n && s[j].is_ascii_digit() {
        j += 1;
    }
    (j > start).then_some(j)
}

/// IMPLICIT MULTIPLICATION (infix only -- token lists are expected
/// well formed): an explicit `*` is inserted between two adjacent tokens when the left one
/// is a number or a `)` and the right one starts an operand (a name, a `(`, or -- after a
/// `)` -- a number). So `2x` reads `2*x`, `0x` reads `0*x`, `2(x1 + 1)` reads `2*(x1 + 1)`,
/// `(a)(b)` reads `(a)*(b)`, `2pi` reads `2*pi` and `2sin(x)` reads `2*sin(x)`. The inserted
/// `*` is an ordinary `*`, with its precedence: `1/2x` is `(1/2)*x` and `2^3x` is `(2^3)*x`.
///
/// A NAME never starts a product, even before `(`: `read_infix` passes an unknown function
/// through as a bare leaf (`sqrt(x0)` -> `sqrt x0`, which downstream converters rely on), so
/// `f(x)` stays a call for every name. Two touching numbers are left alone (`1.5.3` tokenizes
/// as `1.5`, `.3` and stays malformed), and so is a number touching a name that starts with
/// `_`: that is Python's digit grouping (`1_000`, `3.14_15`), which must not become a product
/// with a rule-placeholder name (`1*_000`).
///
/// A FUNCTION WITHOUT PARENTHESES: a declared one-argument operator
/// separated by whitespace from the operand after it, or followed by a minus sign, applies to
/// that operand: `sin x0` is `sin(x0)`, `sin -x0` and `sin-x0` are `sin(-x0)` (the latter used to
/// read `-(sin x0)`), and `sin cos x0` is `sin(cos(x0))`. Its argument takes powers and signs, but
/// products, quotients and sums apply to its result: `sin x0^2` is `sin(x0^2)` and
/// `log x0 / 2` is `log(x0)/2`. Such a token comes back marked (`true`); `infix_to_prefix`
/// parses it as a prefix operator.
///
/// Any other two operands separated only by whitespace are a user error, refused rather than
/// guessed: `x0 x1`, `x 1`, `2 3`, `1 000`, `sin x0 x1`.
fn insert_implicit_products(
    tokens: Vec<Token>,
    ops: &Operators,
) -> Result<Vec<(String, bool)>, String> {
    let is_leaf = |t: &str| {
        is_constant_token(t)
            || t.starts_with("float(\"")
            || (is_ident_start(t) && !t.starts_with('_'))
    };
    let is_operand = |t: &str| {
        is_number_fullmatch(t)
            || is_constant_token(t)
            || t.starts_with("float(\"")
            || is_ident_start(t)
    };
    let is_function = |t: &str| {
        let name = ops.operator_aliases.get(t).map(String::as_str).unwrap_or(t);
        ops.syntax_arity(name) == Some(1)
    };
    let mut out: Vec<(String, bool)> = Vec::with_capacity(tokens.len());
    // The paren depth, and the depths at which arguments of functions without parentheses are
    // open (a stack: `sin -(cos x0) 2` opens one at depth 0 and one at depth 1): an implicit
    // product inside one is ambiguous (`sin 2x0` is sin(2x0) in a textbook and sin(2)*x0 by the
    // precedence of `*`), so it is refused.
    let mut depth: i64 = 0;
    let mut open_arguments: Vec<i64> = Vec::new();
    for Token { text: tok, spaced } in tokens {
        if let Some((prev, _)) = out.last() {
            let after_number = is_number_fullmatch(prev);
            let after_paren = prev == ")";
            let starts_operand =
                tok == "(" || is_leaf(&tok) || (after_paren && is_number_fullmatch(&tok));
            if (after_number || after_paren) && starts_operand {
                if open_arguments.last() == Some(&depth) {
                    return Err(format!(
                        "{prev:?} and {tok:?} would multiply inside the argument of a function \
                         without parentheses, which is ambiguous (`sin 2x0` could be sin(2*x0) or \
                         sin(2)*x0): write the parentheses"
                    ));
                }
                out.push(("*".to_string(), false));
            } else if is_function(prev) && ((spaced && is_operand(&tok)) || tok == "-") {
                out.last_mut().unwrap().1 = true;
                if open_arguments.last() != Some(&depth) {
                    open_arguments.push(depth);
                }
            } else if spaced && is_operand(prev) && is_operand(&tok) {
                let call = if is_ident_start(prev) {
                    format!(", a call ({prev}({tok})) if {prev:?} is a function")
                } else {
                    String::new()
                };
                return Err(format!(
                    "{prev:?} and {tok:?} are separated only by whitespace: write the operator \
                     between them (for example {prev}*{tok}){call}, or remove the space"
                ));
            }
            // A binary operator at the argument's depth closes it (`sin x0 * x1` is
            // sin(x0)*x1); a power or a sign stays inside (`sin -x0^2`). A minus is binary
            // exactly where the parser reads it so: after `)` or after an operand that is not
            // an operator name.
            let binary = matches!(tok.as_str(), "+" | "*" | "/" | ",")
                || (tok == "-"
                    && matches!(out.last(), Some((p, false))
                        if p == ")" || (is_operand(p) && ops.precedence_get(p).is_none())));
            if binary && open_arguments.last() == Some(&depth) {
                open_arguments.pop();
            }
        }
        match tok.as_str() {
            "(" => depth += 1,
            ")" => {
                depth -= 1;
                while open_arguments.last().is_some_and(|&d| d > depth) {
                    open_arguments.pop();
                }
            }
            _ => {}
        }
        out.push((tok, false));
    }
    Ok(out)
}

/// A fitted constant at `i`: `<constant>`, its short spelling `<c>` (a token of its own, as in a
/// token list), or a named constant `<constant_NAME>` with NAME alphanumeric
/// (`tokens::is_named_constant`); the end index, or `None`.
fn match_constant(s: &[char], i: usize) -> Option<usize> {
    if s[i..].starts_with(&SHORT_CONSTANT) {
        return Some(i + SHORT_CONSTANT.len());
    }
    const C: &[char] = &['<', 'c', 'o', 'n', 's', 't', 'a', 'n', 't'];
    if s.len() - i < C.len() + 1 || s[i..i + C.len()] != *C {
        return None;
    }
    let j = i + C.len();
    if s[j] == '>' {
        return Some(j + 1);
    }
    if s[j] != '_' {
        return None;
    }
    let mut k = j + 1;
    while k < s.len() && s[k].is_ascii_alphanumeric() {
        k += 1;
    }
    (k > j + 1 && k < s.len() && s[k] == '>').then_some(k + 1)
}

/// `<c>`, the short spelling of the constant placeholder. The reader keeps it as written, as a
/// token list holds it: `to_expression` and `to_skeleton` read it as `<constant>`.
const SHORT_CONSTANT: [char; 3] = ['<', 'c', '>'];

/// Is `t` a fitted constant's token, `<constant>`, `<c>` or a named constant?
fn is_constant_token(t: &str) -> bool {
    t == "<constant>" || t == "<c>" || crate::tokens::is_named_constant(t)
}

/// The numeric folder's inf/nan result tokens, kept ATOMIC (mirrors the Python `float_special`
/// alternation `float\("(?:-?inf|nan)"\)`): `float("inf")` / `float("-inf")` / `float("nan")`.
/// Returns the end index of the literal at `i`, or `None`.
fn match_float_special(s: &[char], i: usize) -> Option<usize> {
    for lit in ["float(\"-inf\")", "float(\"inf\")", "float(\"nan\")"] {
        let l: Vec<char> = lit.chars().collect();
        if s.len() - i >= l.len() && s[i..i + l.len()] == l[..] {
            return Some(i + l.len());
        }
    }
    None
}

/// `(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?` matched at `i`; returns the end index, or `None` if no
/// number starts here. (The `e`/`E` exponent is optional and only consumed if a digit follows.)
fn match_number(s: &[char], i: usize) -> Option<usize> {
    let n = s.len();
    let mut j = i;
    if j < n && s[j].is_ascii_digit() {
        while j < n && s[j].is_ascii_digit() {
            j += 1;
        }
        if j < n && s[j] == '.' {
            j += 1;
            while j < n && s[j].is_ascii_digit() {
                j += 1;
            }
        }
    } else if j < n && s[j] == '.' {
        // `\.\d+` needs at least one digit after the dot
        if !(j + 1 < n && s[j + 1].is_ascii_digit()) {
            return None;
        }
        j += 1;
        while j < n && s[j].is_ascii_digit() {
            j += 1;
        }
    } else {
        return None;
    }
    // optional `[eE][+-]?\d+`
    if j < n && (s[j] == 'e' || s[j] == 'E') {
        let mut k = j + 1;
        if k < n && (s[k] == '+' || s[k] == '-') {
            k += 1;
        }
        if k < n && s[k].is_ascii_digit() {
            while k < n && s[k].is_ascii_digit() {
                k += 1;
            }
            j = k;
        }
    }
    Some(j)
}

/// `[A-Za-z_][\w.]*` matched at `i` (`\w` as ASCII; '.' allowed in the tail). `None` if no identifier
/// starts here.
fn match_ident(s: &[char], i: usize) -> Option<usize> {
    let n = s.len();
    if !(i < n && (s[i].is_ascii_alphabetic() || s[i] == '_')) {
        return None;
    }
    let mut j = i + 1;
    while j < n && (s[j].is_ascii_alphanumeric() || s[j] == '_' || s[j] == '.') {
        j += 1;
    }
    Some(j)
}

/// `re.fullmatch(number_pattern, token)`: does the WHOLE token parse as a number?
fn is_number_fullmatch(token: &str) -> bool {
    let chars: Vec<char> = token.chars().collect();
    !chars.is_empty() && match_number(&chars, 0) == Some(chars.len())
}

/// `re.match(r'[A-Za-z_][\w.]*', token)` (unanchored): the token STARTS with an
/// identifier char. (Since the classifier only ever sees tokenizer outputs, "starts with" suffices.)
fn is_ident_start(token: &str) -> bool {
    token
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
}

/// THE STRICT READING: refuse a call -- a name directly before `(` -- of a name the engine
/// declares no operator for, naming every such name in order of first appearance
/// (`sqrt(x1^2) + foo(x2)` calls `sqrt` and `foo`). The tolerant reading keeps such a call as
/// a bare symbol followed by its argument, which is no expression the engine can read.
fn refuse_undeclared_calls(
    tokens: &[Token],
    infix_expression: &str,
    ops: &Operators,
) -> Result<(), String> {
    let mut unknown: Vec<&str> = Vec::new();
    for pair in tokens.windows(2) {
        let (name, next) = (pair[0].text.as_str(), pair[1].text.as_str());
        let declared = ops.operator_aliases.contains_key(name) || ops.syntax_arity(name).is_some();
        if next == "(" && is_ident_start(name) && !declared && !unknown.contains(&name) {
            unknown.push(name);
        }
    }
    if unknown.is_empty() {
        return Ok(());
    }
    let names: Vec<String> = unknown.iter().map(|n| format!("'{n}'")).collect();
    Err(format!(
        "unknown function{} {} in '{infix_expression}': this engine declares no operator by \
         that name",
        if unknown.len() > 1 { "s" } else { "" },
        names.join(", ")
    ))
}

/// A function without parentheses (`sin x0`) waiting on the stack is marked with this prefix.
const APP_MARK: char = '\u{1}';
/// It binds looser than powers (`sin x0^2` is `sin(x0^2)`) and tighter than unary minus,
/// products, quotients and sums (`log x0 / 2` is `log(x0)/2`).
const APP_PRECEDENCE: f64 = 2.75;

fn unmark(s: String) -> String {
    match s.strip_prefix(APP_MARK) {
        Some(name) => name.to_string(),
        None => s,
    }
}

/// `infix_to_prefix`: a RIGHT-to-LEFT shunting-yard. Malformed inputs produce
/// structurally-degenerate prefix lists, matching Python; the errors are a character outside
/// the grammar (`tokenize_infix`) and two operands that only whitespace separates (`x0 x1`,
/// `2 3`; see `insert_implicit_products`).
/// With `strict`, a call of an undeclared name is refused (`refuse_undeclared_calls`).
pub fn infix_to_prefix(
    infix_expression: &str,
    ops: &Operators,
    strict: bool,
) -> Result<Vec<String>, String> {
    read_infix_tokens(infix_expression, ops, strict, false)
}

/// The legacy CALL spellings of the identity and the reciprocal: `pow1(a)` is `a` and
/// `pow_1(a)` is `inv(a)`. They are rewritten where they are called -- a name followed by `(` --
/// so a bare `pow_1` stays the symbol it spells, as every name does (`x0*pow_1` is the product
/// of two symbols, as `x0*pow_2` is; a token-wise rename read it as `* x0 inv`, an operator
/// with no operand). A dropped `pow1` hands its spacing to its `(`.
fn rewrite_legacy_calls(tokens: Vec<Token>) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::with_capacity(tokens.len());
    let mut it = tokens.into_iter().peekable();
    while let Some(mut t) = it.next() {
        let called = it.peek().is_some_and(|n| n.text == "(");
        match t.text.as_str() {
            "pow1" if called => {
                if let Some(paren) = it.peek_mut() {
                    paren.spaced = t.spaced;
                }
                continue;
            }
            "pow_1" if called => t.text = "inv".to_string(),
            _ => {}
        }
        out.push(t);
    }
    out
}

/// One parenthesized group on the right-to-left stream of [`read_infix_tokens`], opened at its
/// `)`: where its tokens start in the output, and where each top-level `,` cut it.
struct Group {
    start: usize,
    cuts: Vec<usize>,
}

/// A comma separates the arguments of a call, and nothing else.
const STRAY_COMMA: &str = "a comma outside a call's argument list";

/// The operators a call may give any number (at least two) of arguments, read nested to the
/// right: `max(a, b, c)` is `max(a, max(b, c))`, as sympy writes `Max` n-ary. The engine reads
/// any nesting of one of them as ONE lattice bag of members (`ac::expr::lattice`), and the
/// infix printer writes a right-nested chain back as one call.
const VARIADIC: [&str; 2] = ["max", "min"];

/// Close a parenthesized group at its `(`. A group a declared operator's name calls (`callee`,
/// the token just left of the `(`) must give that operator exactly its arity in arguments,
/// except that a binary `max`/`min` takes any number of at least two, nested to the right.
/// A call of an undeclared name passes through as written (the tolerant reading; the strict
/// one has refused it already), and a group nothing calls holds one expression. `prefix` is
/// the reversed output so far.
fn close_group(
    group: Group,
    callee: Option<&str>,
    prefix: &mut Vec<String>,
    ops: &Operators,
) -> Result<(), String> {
    let n_args = if group.cuts.is_empty() {
        usize::from(prefix.len() > group.start)
    } else {
        group.cuts.len() + 1
    };
    let mut prev = group.start;
    for &cut in group.cuts.iter().chain(std::iter::once(&prefix.len())) {
        if cut == prev && n_args > 1 {
            return Err("an empty argument in a call's argument list".to_string());
        }
        prev = cut;
    }
    let callee = callee.filter(|c| is_ident_start(c));
    let declared = callee.and_then(|c| {
        let canonical = ops.operator_aliases.get(c).map_or(c, String::as_str);
        ops.syntax_arity(canonical)
            .map(|arity| (c, canonical, usize::from(arity)))
    });
    match declared {
        Some((_, _, arity)) if n_args == arity => Ok(()),
        Some((written, canonical, 2)) if n_args > 2 && VARIADIC.contains(&canonical) => {
            // On the reversed stream the arguments arrived last-first; a copy of the callee
            // after every cut but the first (between a_k and a_(k-1), k < n) nests them to
            // the right, the callee's own token closing the outermost call.
            for &cut in group.cuts[1..].iter().rev() {
                prefix.insert(cut, written.to_string());
            }
            Ok(())
        }
        Some((written, _, arity)) => Err(format!(
            "{written} takes {arity} argument{}, got {n_args}",
            if arity == 1 { "" } else { "s" }
        )),
        None if callee.is_none() && n_args > 1 => Err(STRAY_COMMA.to_string()),
        None => Ok(()),
    }
}

/// [`infix_to_prefix`]'s reader; `legacy_calls` reads the legacy call spellings
/// ([`rewrite_legacy_calls`]), after the strict refusal of undeclared calls.
fn read_infix_tokens(
    infix_expression: &str,
    ops: &Operators,
    strict: bool,
    legacy_calls: bool,
) -> Result<Vec<String>, String> {
    let mut tokens = tokenize_infix(infix_expression)?;
    if strict {
        refuse_undeclared_calls(&tokens, infix_expression, ops)?;
    }
    if legacy_calls {
        tokens = rewrite_legacy_calls(tokens);
    }
    let (mut tokens, mut apps): (Vec<String>, Vec<bool>) =
        insert_implicit_products(tokens, ops)?.into_iter().unzip();
    tokens.reverse(); // right-to-left parse
    apps.reverse();

    let mut stack: Vec<String> = Vec::new();
    let mut prefix_expr: Vec<String> = Vec::new();
    let mut groups: Vec<Group> = Vec::new();
    let prec = |t: &str| ops.precedence_get(t).unwrap_or(0.0); // `.get(t, 0)`

    let mut i = 0;
    while i < tokens.len() {
        // current token, with '^' normalized to '**'.
        let mut token = tokens[i].clone();
        if token == "^" {
            token = "**".to_string();
        }

        if apps[i] {
            // A function without parentheses: its argument, already parsed on its right, takes
            // the pending powers and prefix operators (`sin -x0^2` is sin(-(x0^2))).
            while let Some(top) = stack.last() {
                let prefix = top == "neg" || top.starts_with(APP_MARK);
                if top != ")" && (prefix || prec(top) > APP_PRECEDENCE) {
                    prefix_expr.push(unmark(stack.pop().unwrap()));
                } else {
                    break;
                }
            }
            stack.push(format!("{APP_MARK}{token}"));
        } else if is_number_fullmatch(&token) {
            prefix_expr.push(token);
        } else if is_ident_start(&token) || is_constant_token(&token) {
            // RESERVED CONSTANT NAMES of the infix language: the pretty renderer spells
            // the canonical constants as bare `pi`/`e`/`inf`/`nan` (`ac::convert::render_prec`),
            // so the parser reads exactly these identifiers back as the constants --
            // emit-parse closure for the leaf alphabet. Everything else (incl. the dotted
            // `np.pi` spelling, one atomic ident) passes through unchanged.
            prefix_expr.push(match token.as_str() {
                "pi" => "np.pi".to_string(),
                "e" => "np.e".to_string(),
                "inf" => "float(\"inf\")".to_string(),
                "nan" => "float(\"nan\")".to_string(),
                _ => token,
            });
        } else if token == ")" {
            stack.push(token);
            groups.push(Group {
                start: prefix_expr.len(),
                cuts: Vec::new(),
            });
        } else if token == "(" {
            while stack.last().is_some_and(|t| t != ")") {
                prefix_expr.push(unmark(stack.pop().unwrap()));
            }
            if stack.last().is_some_and(|t| t == ")") {
                stack.pop();
            }
            // The group's arguments are complete: check them against its callee, the name
            // directly left of the `(` (the next token of the reversed stream).
            if let Some(group) = groups.pop() {
                let callee = tokens
                    .get(i + 1)
                    .filter(|_| !apps[i + 1])
                    .map(String::as_str);
                close_group(group, callee, &mut prefix_expr, ops)?;
            }
        } else if token == "," {
            // Argument separator: flush the just-finished argument's pending operators
            // down to the enclosing ')' (the paren boundary WITHOUT consuming it), so
            // each argument of a call parses independently, and mark where the
            // argument ends.
            while stack.last().is_some_and(|t| t != ")") {
                prefix_expr.push(unmark(stack.pop().unwrap()));
            }
            match groups.last_mut() {
                Some(group) => group.cuts.push(prefix_expr.len()),
                None => return Err(STRAY_COMMA.to_string()),
            }
        } else {
            // A function without parentheses on the right of this operator is complete: the
            // operator takes its result (`x0^sin x1` is x0^(sin(x1))).
            while stack.last().is_some_and(|t| t.starts_with(APP_MARK)) {
                prefix_expr.push(unmark(stack.pop().unwrap()));
            }
            // operator. Unary-minus detection: on the REVERSED stream, tokens[i+1] is the
            // original LEFT neighbor; membership is the FULL precedence_compat keyset, plus a
            // function without parentheses (`sin -x0` is sin(-x0)).
            let next_raw = tokens.get(i + 1).map(|s| s.as_str());
            let after_function = apps.get(i + 1) == Some(&true);
            // '^' is normalized to '**' for the lookahead too, so `x ^ -y` parses the '-' as
            // unary exactly like `x ** -y`.
            let next_norm = match next_raw {
                Some("^") => Some("**"),
                other => other,
            };
            if token == "-"
                && (next_raw.is_none()
                    || after_function
                    || next_norm == Some("(")
                    || next_norm == Some(",")  // `pow(x0, -2)`: unary after a separator
                    || next_norm
                        .map(|t| ops.precedence_get(t).is_some())
                        .unwrap_or(false))
            {
                token = "neg".to_string();
                // EXPONENT POSITION. A unary minus whose original LEFT
                // neighbor is a power operator is the exponent's sign: `x ^ -2` is
                // x^(-2), never -(x^2). The generic precedence machinery cannot say
                // this -- `neg` binds looser than `**` on the base side (`-x ** 2` is
                // -(x**2), pinned below) and tighter on the exponent side, which is
                // positional, not precedential (Python: power ::= primary ['**' u_expr],
                // u_expr ::= power | '-' u_expr). So the exponent case bypasses the
                // stack: on the reversed stream the exponent operand is already fully
                // processed, and `neg` emitted NOW applies to exactly that operand.
                // The minus may sit behind a chain of its own (`x ^ - - 2`): walk the
                // run of '-'s to its original-left terminator before deciding.
                let mut j = i + 1;
                while tokens.get(j).map(|s| s.as_str()) == Some("-") {
                    j += 1;
                }
                let chain_left = match tokens.get(j).map(|s| s.as_str()) {
                    Some("^") => Some("**"),
                    other => other,
                };
                if matches!(chain_left, Some("**") | Some("pow")) {
                    // The exponent's own right-assoc power chain is still parked on
                    // the stack (`x ^ -2 ** 3` is x^(-(2**3))): it belongs to the
                    // operand, so it flushes first. Only a consecutive top run of
                    // power operators can be operand-internal -- functions emit
                    // directly and parens flush at '(' -- and anything below a
                    // lower-precedence top (`x ^ -2 + 1`) is outside the exponent.
                    while stack.last().is_some_and(|t| t == "**" || t == "pow") {
                        prefix_expr.push(unmark(stack.pop().unwrap()));
                    }
                    prefix_expr.push(token);
                    i += 1;
                    continue;
                }
            }
            // `token != ')'` is always true here. The ELSE block is provably a plain
            // push (`stack.insert(-1)` only runs on an empty stack, where it == push).
            // The pop rule respects associativity -- pop on strict `>` for left-assoc, `>=` only
            // for right-assoc ('**'/'pow'). Coordinated with the render half (no equal-precedence
            // right-operand flattening) to preserve prefix<->infix round-trip identity.
            if stack.last().is_some_and(|t| t != ")") {
                let cur = prec(&token);
                let right_assoc = token == "**" || token == "pow";
                while let Some(top) = stack.last() {
                    if top == ")" {
                        break;
                    }
                    let tp = prec(top);
                    let pop = tp > cur || (tp == cur && right_assoc);
                    if pop {
                        prefix_expr.push(unmark(stack.pop().unwrap()));
                    } else {
                        break;
                    }
                }
                stack.push(token);
            } else {
                stack.push(token);
            }
        }
        i += 1;
    }

    while let Some(op) = stack.pop() {
        prefix_expr.push(unmark(op));
    }
    prefix_expr.reverse(); // `[::-1]`
    Ok(prefix_expr)
}

// ---- convert_expression -------------------------------------------------------------------------

/// The nested-list intermediate representation `convert_expression` builds: an arbitrarily-nested
/// list of strings, exactly as Python (`[token]` leaves, `[op, [children]]` nodes, plus the quirky
/// `[base]` extra-nesting the float branch produces). `flatten` linearizes it to a prefix token list.
#[derive(Debug, Clone)]
enum Ir {
    S(String),
    L(Vec<Ir>),
}

/// `flatten_nested_list(list_of_items)[::-1]`:
/// a LIFO reverse-DFS over the items, then reversed -> a prefix token list. (Nesting depth is
/// irrelevant: any list is linearized, so the `[base]` quirk flattens away harmlessly.)
fn flatten_list(items: &[Ir]) -> Vec<String> {
    let mut flat = Vec::new();
    let mut work: Vec<&Ir> = items.iter().collect();
    while let Some(cur) = work.pop() {
        match cur {
            Ir::L(v) => work.extend(v.iter()),
            Ir::S(s) => flat.push(s.clone()),
        }
    }
    flat.reverse();
    flat
}

/// `node[0]` as a string, if it is one (Python `isinstance(x[0], str)`). `None` if the node is a
/// bare string or its first element is itself a list.
fn first_str(ir: &Ir) -> Option<&str> {
    match ir {
        Ir::L(v) => match v.first() {
            Some(Ir::S(s)) => Some(s.as_str()),
            _ => None,
        },
        Ir::S(_) => None,
    }
}

/// Replace `node[0]` (a string leaf) in place: `stack[-1][0] = new`.
fn set_first(ir: &mut Ir, new: String) {
    if let Ir::L(v) = ir {
        if let Some(Ir::S(s)) = v.first_mut() {
            *s = new;
        }
    }
}

/// `re.match(r'-?\d+$', s)`: optional leading `-`, then >=1 digits, whole string.
fn is_int_string(s: &str) -> bool {
    let t = s.strip_prefix('-').unwrap_or(s);
    !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit())
}

/// `re.match(r'pow1_\d+', s)`: starts with `pow1_` + >=1 digit.
fn matches_frac_pow(s: &str) -> bool {
    s.strip_prefix("pow1_")
        .is_some_and(|r| r.bytes().next().is_some_and(|b| b.is_ascii_digit()))
}

/// `int(re.match(r'pow(\d+)', op).group(1))`: the leading digit-run right after `pow`.
fn int_chain_exp(op: &str) -> Option<i128> {
    let rest = op.strip_prefix("pow")?;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    // i128 (not i64): a `pow<N>` exponent can exceed i64 (e.g. `x ** 2^63`); Python's int() is
    // arbitrary-precision, so parsing as i64 would drop a real exponent (-> wrong decomposition).
    rest[..end].parse::<i128>().ok()
}

// The legacy float-approximation chain (`exact_ratio` -> `limit_denominator` ->
// `fraction_limit_denominator`, the CPython `Fraction(float(s)).limit_denominator(1e6)`
// port) is RETIRED: the `**`-exponent fold
// gate is spelling-exact (`Rat::parse_decimal`), so nothing approximates;
// git history holds the port.

/// `['pow', [base, exponent]]` -- the KEEP fallback (gate-fail / non-numeric exponent).
fn pow_keep(base: Ir, exponent: Ir) -> Ir {
    Ir::L(vec![Ir::S("pow".into()), Ir::L(vec![base, exponent])])
}

/// `**` handling: integer / float / integer-fraction exponent. `Err` mirrors the
/// dead len==2 float-division branch's `int()` `ValueError` (failure-parity).
fn handle_pow(base: Ir, exponent: Ir, ops: &Operators) -> Result<Ir, String> {
    let ev = match &exponent {
        Ir::L(v) => v,
        Ir::S(_) => return Ok(pow_keep(base, exponent)),
    };
    if ev.len() == 1 {
        let tok = match &ev[0] {
            Ir::S(s) => s.clone(),
            _ => return Ok(pow_keep(base, exponent)),
        };
        if is_int_string(&tok) {
            // A beyond-i128 integer spelling KEEPS the binary pow.
            // The legacy CPython `int(tok)` was arbitrary-precision and NEVER failed on
            // a digit string (the huge power then died at the factorize gate and kept
            // binary pow anyway) -- the i128 parse error was PORT-MINTED, and it
            // raised on the engine's OWN rendered infix
            // (`^(170141183460469231731687303715884105728)`).
            let Ok(v) = tok.parse::<i128>() else {
                return Ok(pow_keep(base, exponent));
            };
            if v == 0 {
                return Ok(Ir::L(vec![Ir::S("1".into())])); // x**0 -> 1 (not 'pow0')
            }
            // Decomposability gate (phantom powN): only exponents factorizable into the
            // unary pow2..pow{max_power} vocabulary may become powN tokens; non-smooth
            // exponents (7, 11, 14, ...) previously emitted operators like `pow7` with no
            // realization, corrupting arity downstream. Keep binary pow instead.
            if crate::utils::factorize_to_at_most(v.unsigned_abs() as i128, ops.max_power, 1000)
                .is_err()
            {
                return Ok(pow_keep(base, exponent));
            }
            let pow_op = format!("pow{}", v.unsigned_abs());
            if v < 0 {
                // ['inv', [[pow_op, [base]]]]
                Ok(Ir::L(vec![
                    Ir::S("inv".into()),
                    Ir::L(vec![Ir::L(vec![Ir::S(pow_op), Ir::L(vec![base])])]),
                ]))
            } else {
                Ok(Ir::L(vec![Ir::S(pow_op), Ir::L(vec![base])])) // [pow_op, [base]]
            }
        } else if is_numeric_string(&tok) {
            // The fold gate is SPELLING-EXACT. The port (and the
            // legacy CPython original) gated on `limit_denominator(1e6)` of the f64
            // VALUE -- an APPROXIMATION: any exponent within ~5e-7 of 1 collapsed the
            // pow entirely (`x**(1.0000000000000002) -> x`, `x**(0.9999995) -> x`),
            // near-0 exponents folded to 1 (`x**(1e-9) -> 1`), near -1 to `inv`, and
            // under a powN-declaring vocabulary any near-miss of a <=5/<=5 fraction
            // snapped to the wrong function (`x**(0.5000000000000001) -> sqrt(x)`).
            // The (1,1) case emitted NO token, so no vocabulary gate protected it in
            // ANY config -- a silent value change on the DEFAULT parse path, found by
            // the extreme-literal fuzz lane (146/2k smoke rows). The exact
            // decimal denotation now decides: every legacy-intended fold survives
            // (nice spellings ARE exact -- "0.5", "0.2", "1.0", "2.5"), every
            // approximation keeps the verbatim binary pow (the AC core reads the
            // decimal exponent exactly). Beyond-i128 spellings refuse -> keep.
            let Some(r) = crate::ac::rat::Rat::parse_decimal(&tok) else {
                return Ok(pow_keep(base, exponent));
            };
            if r.is_zero() {
                return Ok(Ir::L(vec![Ir::S("1".into())])); // x**0.0 -> 1 (exact zero)
            }
            // A component beyond i128 fails the `<= 5` gate below.
            let (num, den) = r.small_parts().map_or((u128::MAX, u128::MAX), |(p, q)| {
                (p.unsigned_abs(), q.unsigned_abs())
            });
            if num <= 5 && den <= 5 {
                let (num, den) = (num as i128, den as i128);
                // VOCABULARY GATE (the p/q branch below has the same one): the
                // `pow{num}`/`pow1_{den}` spellings exist only in configs that declare
                // the hyper-op family; a clean-vocab config keeps the binary `pow`
                // (the AC core reads the decimal exponent exactly). Gated per factor
                // actually EMITTED (num==1/den==1 need no token), so legacy configs
                // keep byte-identical conversions.
                if (num != 1
                    && crate::utils::factorize_to_at_most(num, ops.max_power, 1000).is_err())
                    || (den != 1
                        && crate::utils::factorize_to_at_most(den, ops.max_fractional_power, 1000)
                            .is_err())
                {
                    return Ok(pow_keep(base, exponent));
                }
                let mut new_expr = Ir::L(vec![base]); // [base]
                if num != 1 {
                    new_expr = Ir::L(vec![Ir::S(format!("pow{num}")), new_expr]);
                }
                if den != 1 {
                    new_expr = Ir::L(vec![Ir::S(format!("pow1_{den}")), new_expr]);
                }
                if r.is_negative() {
                    new_expr = Ir::L(vec![Ir::S("inv".into()), new_expr]);
                }
                Ok(new_expr)
            } else {
                Ok(pow_keep(base, exponent)) // gate-fail / out-of-domain -> KEEP
            }
        } else {
            Ok(pow_keep(base, exponent)) // non-numeric exponent -> KEEP
        }
    } else if ev.len() == 2 {
        // exponent[0][0] == '/' and both operands numeric strings.
        let op0_is_div = matches!(&ev[0], Ir::S(s) if s.starts_with('/'));
        let (num_tok, den_tok) = match &ev[1] {
            Ir::L(operands) if operands.len() == 2 => {
                (first_str(&operands[0]), first_str(&operands[1]))
            }
            _ => (None, None),
        };
        match (op0_is_div, num_tok, den_tok) {
            (true, Some(nt), Some(dt)) if is_numeric_string(nt) && is_numeric_string(dt) => {
                if is_int_string(nt) && is_int_string(dt) {
                    // Beyond-i128 operands keep binary pow (see the unary arm).
                    let (Ok(numerator), Ok(denominator)) = (nt.parse::<i128>(), dt.parse::<i128>())
                    else {
                        return Ok(pow_keep(base, exponent));
                    };
                    // a quotient by zero is no exponent of this form: `x**(0/0)` reads as the
                    // division it is (NaN in float64, no value in the reals), never as `x**0`
                    if denominator == 0 {
                        return Ok(pow_keep(base, exponent));
                    }
                    if numerator == 0 {
                        return Ok(Ir::L(vec![Ir::S("1".into())])); // x**(0/N) -> 1
                    }
                    // Same decomposability gate for the power (pow{num}) and root (pow1_{den}).
                    if crate::utils::factorize_to_at_most(
                        numerator.unsigned_abs() as i128,
                        ops.max_power,
                        1000,
                    )
                    .is_err()
                        || crate::utils::factorize_to_at_most(
                            denominator.unsigned_abs() as i128,
                            ops.max_fractional_power,
                            1000,
                        )
                        .is_err()
                    {
                        return Ok(pow_keep(base, exponent));
                    }
                    let num_power = format!("pow{}", numerator.unsigned_abs());
                    let den_power = format!("pow1_{}", denominator.unsigned_abs());
                    // [den_power, [[num_power, [base]]]]
                    let inner = Ir::L(vec![Ir::S(num_power), Ir::L(vec![base])]);
                    let dnode = Ir::L(vec![Ir::S(den_power), Ir::L(vec![inner])]);
                    // Sign via comparison, not the product: `numerator * denominator`
                    // can overflow i128; wrapping would flip the inv.
                    if (numerator < 0) != (denominator < 0) {
                        Ok(Ir::L(vec![Ir::S("inv".into()), Ir::L(vec![dnode])]))
                    } else {
                        Ok(dnode)
                    }
                } else {
                    // The legacy dead branch RAISED here (`int('2.0')`
                    // failure-parity) -- but the ENGINE'S OWN infix can render an
                    // exponent as a float division (divisor-side literal spelling),
                    // and the engine's own serialization
                    // must always re-parse. KEEP binary pow; the AC core reads the
                    // division exactly.
                    Ok(pow_keep(base, exponent))
                }
            }
            _ => Ok(pow_keep(base, exponent)), // else -> KEEP
        }
    } else {
        Ok(pow_keep(base, exponent))
    }
}

/// `convert_expression`: normalize a prefix expression into the
/// engine's internal form (`**` -> `pow{N}`, chained powers combined, unary negation folded into
/// numeric literals). `Err` mirrors a Python raise (the dead float-division `int()` ValueError).
pub fn convert_expression(prefix_expr: &[String], ops: &Operators) -> Result<Vec<String>, String> {
    // ---- PASS 1: build the nested-list IR (right-to-left) ----
    let mut stack: Vec<Ir> = Vec::new();
    for token in prefix_expr.iter().rev() {
        // An operator is what the operator table declares (`Operators::declared_reading`, the
        // reading the nesting measure shares). A `pow<N>` it does not declare is refused, as the
        // original Python refused it (its arity lookup raised `KeyError`): this pass would read
        // it as unary where every other reader reads a leaf. Pass 2 reads the `pow<N>` tokens
        // THIS pass makes from `**`, which are unary by construction.
        let Some((operator, arity)) = ops.declared_reading(token) else {
            if pow_power(token).is_some() || pow1_power(token).is_some() {
                return Err(format!(
                    "undeclared operator {token:?}: this engine declares no {token}"
                ));
            }
            stack.push(Ir::L(vec![Ir::S(token.clone())])); // [token]
            continue;
        };
        let arity = usize::from(arity);
        if operator == "neg" {
            match stack.last().and_then(first_str).and_then(negated_literal) {
                Some(new) => {
                    let mut top = stack.pop().ok_or("neg: empty stack")?;
                    set_first(&mut top, new);
                    stack.push(top);
                }
                _ => {
                    let operands = pop_operands(&mut stack, arity)?;
                    stack.push(Ir::L(vec![Ir::S("neg".into()), Ir::L(operands)]));
                }
            }
        } else if operator == "**" {
            let base = stack.pop().ok_or("**: missing base")?;
            let exponent = stack.pop().ok_or("**: missing exponent")?;
            stack.push(handle_pow(base, exponent, ops)?);
        } else {
            let operands = pop_operands(&mut stack, arity)?;
            stack.push(Ir::L(vec![Ir::S(operator.into()), Ir::L(operands)]));
        }
    }
    let need_to_convert = flatten_list(&stack); // flatten_nested_list(stack)[::-1]

    // ---- PASS 2: combine pow-chains (right-to-left) ----
    // `depth2[i]` is the explicit depth of `stack2[i]` as written. Combining a chain of powers and
    // factorizing its exponent into the declared `pow<N>` writes a power as up to one operator per
    // factor (an exponent of 2^62 on a table declaring only `pow2` is 62 of them), so this pass
    // measures what it writes and refuses past the explicit limit before its tree, whose derived
    // `Clone` and `Drop` recurse, grows deeper than the limits every method reads within.
    let mut stack2: Vec<Ir> = Vec::new();
    let mut depth2: Vec<usize> = Vec::new();
    let written = |depth: usize| -> Result<usize, String> {
        if depth > crate::nesting::MAX_EXPLICIT_DEPTH {
            return Err(format!(
                "expression nested too deeply: as converted, its explicit depth is at least \
                 {depth} and the limit is {} (this engine writes a power as a chain of its \
                 pow<N> operators, one level each)",
                crate::nesting::MAX_EXPLICIT_DEPTH
            ));
        }
        Ok(depth)
    };
    for token in need_to_convert.iter().rev() {
        let is_pow_token = pow_power(token).is_some() || pow1_power(token).is_some(); // r'pow\d+(?!_)' | r'pow1_\d+'
        if is_pow_token {
            let operator = ops
                .operator_aliases
                .get(token)
                .map(|s| s.as_str())
                .unwrap_or(token);
            let arity = ops
                .operator_arity_compat
                .get(operator)
                .map(|a| *a as usize)
                .unwrap_or(1);
            let operands = take_reversed_tail(&stack2, arity)?;
            let is_frac = matches_frac_pow(operator); // pow1_ pattern first; else int

            // chain detection: descend operands[0] while it is a 2-elem pow node of the same family.
            let mut operator_chain: Vec<String> = vec![operator.to_string()];
            let mut current_operand = operands[0].clone();
            loop {
                let next = match &current_operand {
                    Ir::L(v) if v.len() == 2 => match &v[0] {
                        // The integer chain uses `pow_power` (the `(?!_)` lookahead), so a child
                        // `pow1_M` is NOT absorbed into an integer-power chain.
                        Ir::S(op0)
                            if (is_frac && matches_frac_pow(op0))
                                || (!is_frac && pow_power(op0).is_some()) =>
                        {
                            Some((op0.clone(), v[1].clone()))
                        }
                        _ => None,
                    },
                    _ => None,
                };
                match next {
                    Some((op0, descend)) => {
                        operator_chain.push(op0);
                        current_operand = descend;
                    }
                    None => break,
                }
            }

            // p = product of the chain's exponents.
            // i128: Python's `prod` is arbitrary-precision; i128 pushes the divergence boundary past
            // any reachable exponent (the frac family `pow1_M` stays tiny).
            let mut p: i128 = 1;
            for op in &operator_chain {
                let e = if is_frac {
                    pow1_power(op)
                } else {
                    int_chain_exp(op)
                }
                .unwrap_or(0);
                p = p.saturating_mul(e);
            }
            let max_p = if is_frac {
                ops.max_fractional_power
            } else {
                ops.max_power
            };
            let base_str = if is_frac { "pow1_" } else { "pow" };

            let new_operators: Vec<String> =
                match crate::utils::factorize_to_at_most(p, max_p, 1000) {
                    Ok(factors) => factors.iter().map(|f| format!("{base_str}{f}")).collect(),
                    Err(()) => operator_chain.clone(), // VE fallback: original chain
                };
            // The chain's operand sits one level below the top operand per power absorbed, and
            // the chain is written around it one level per operator.
            let operand_depth = depth2
                .last()
                .map_or(0, |d| d.saturating_sub(operator_chain.len() - 1));
            let depth = written(operand_depth + new_operators.len())?;
            let new_chain = build_chain(&new_operators, current_operand);
            for _ in 0..arity {
                stack2.pop();
                depth2.pop();
            }
            stack2.push(new_chain);
            depth2.push(depth);
        } else if let Some((operator, arity)) = ops.declared_reading(token) {
            let arity = usize::from(arity);
            let operands = take_reversed_tail(&stack2, arity)?;
            let depth = written(
                1 + depth2[depth2.len() - arity..]
                    .iter()
                    .max()
                    .map_or(0, |d| *d),
            )?;
            for _ in 0..arity {
                stack2.pop();
                depth2.pop();
            }
            stack2.push(Ir::L(vec![Ir::S(operator.into()), Ir::L(operands)]));
            depth2.push(depth);
        } else {
            stack2.push(Ir::L(vec![Ir::S(token.clone())])); // [token]
            depth2.push(1);
        }
    }
    let converted = flatten_list(&stack2);
    // What the conversion wrote is held to the limits every method reads within, as what it read
    // was: `read_infix` and `convert_expression` answer only what every method reads.
    if converted.len() > crate::MAX_TOKENS {
        return Err(format!(
            "prefix expression too long as converted ({} tokens > {}); refusing to risk a \
             deep-recursion stack overflow",
            converted.len(),
            crate::MAX_TOKENS
        ));
    }
    if let Some(refusal) = crate::nesting::nesting_refusal(&converted, ops) {
        return Err(refusal);
    }
    Ok(converted)
}

/// The numeral that writes `neg s` as one literal, where `s` is a numeral and the numeral so
/// written denotes its negation: the sign toggled (a leading `-` stripped, a leading `+` turned
/// into `-`, which the grammar needs: `-+5` is no numeral, else `-` prepended). `None` where
/// toggling the sign does not negate the value: an integer, as an exact fraction, has one zero,
/// so `-0` is the integer 0 as `0` is, and `neg 0` stays the negation (float64's -0 in `strict`,
/// as the token list `['neg', '0']` is). A float spelling keeps its zero's sign: `neg 0.0` is
/// `-0.0`.
fn negated_literal(s: &str) -> Option<String> {
    if !is_numeric_string(s) {
        return None;
    }
    let new = match (s.strip_prefix('-'), s.strip_prefix('+')) {
        (Some(rest), _) => rest.to_string(),
        (None, Some(rest)) => format!("-{rest}"),
        (None, None) => format!("-{s}"),
    };
    (!one_zero(s, &new)).then_some(new)
}

/// Are the numerals `a` and `b` one zero, both zero with one sign? The two spellings of an
/// integer zero are (`0` and `-0`: an integer, as an exact fraction, has one zero); the two of a
/// float zero are not (`0.0` and `-0.0`, float64's two zeros).
fn one_zero(a: &str, b: &str) -> bool {
    let value = crate::numeric::leaf_value;
    matches!((value(a), value(b)),
        (Some(x), Some(y)) if x == 0.0 && y == 0.0 && x.is_sign_negative() == y.is_sign_negative())
}

/// `[stack.pop() for _ in range(arity)]` (pop order, [0] = top).
fn pop_operands(stack: &mut Vec<Ir>, arity: usize) -> Result<Vec<Ir>, String> {
    let mut out = Vec::with_capacity(arity);
    for _ in 0..arity {
        out.push(stack.pop().ok_or("missing operand")?);
    }
    Ok(out)
}

/// `list(reversed(stack[-arity:]))`: the last `arity` items, reversed (NOT popped).
fn take_reversed_tail(stack: &[Ir], arity: usize) -> Result<Vec<Ir>, String> {
    if stack.len() < arity {
        return Err("pass-2: not enough operands".into());
    }
    Ok(stack[stack.len() - arity..].iter().rev().cloned().collect())
}

/// Build the nested pow chain from a list of operator names around `current_operand`:
/// `[ops[-1], [current]]` innermost, wrapped outward by `ops[-2::-1]`. Empty
/// ops -> `current_operand` itself (the pow1-vanishes case).
fn build_chain(ops_list: &[String], current_operand: Ir) -> Ir {
    if ops_list.is_empty() {
        return current_operand;
    }
    let mut nc = Ir::L(vec![
        Ir::S(ops_list[ops_list.len() - 1].clone()),
        Ir::L(vec![current_operand]),
    ]);
    for op in ops_list[..ops_list.len() - 1].iter().rev() {
        nc = Ir::L(vec![Ir::S(op.clone()), Ir::L(vec![nc])]);
    }
    nc
}

// ---- parse --------------------------------------------------------------------------------------

/// THE LENGTH GATE OF A TEXT: the longest text, in UTF-8 bytes, that this reader reads within
/// every limit it and the entries after it check ([`crate::MAX_TOKENS`] and both nesting limits),
/// whatever the text says, on a table that declares no `pow<N>` and no `pow1_<N>` and no defined
/// function whose call adds more levels than link 4 allows (every engine SimpliPy publishes). On
/// such a table a text this short is within them unread; [`text_within_the_limits`] reads a
/// longer one, and every text on any other table.
///
/// THE BOUND, link by link (the property test `the_length_gate_bounds_every_reading` checks each
/// on adversarial texts, and fails on a reader that emits a third token per character):
///
/// 1. Characters. [`tokenize_infix`] reads the text's Unicode scalar values (`str::chars`, the
///    code points Python's `len` counts), with no normalization (no NFKC: `ﬃ` stays one
///    character, and one the reader has no token for), and every token it pushes takes at least
///    one of them (`1 e-5` joins an exponent onto the token before it, pushing none). A scalar
///    value takes one to four bytes. So tokens <= characters <= bytes.
/// 2. The read. [`read_infix_tokens`] writes at most two tokens per token of the tokenizer:
///    `(`, `)` and `,` write none, every other token one (`^` as `**`, a unary `-` as `neg`, `pi`
///    as `np.pi`); [`insert_implicit_products`] adds at most one `*` before a token (`2x1` is
///    `* 2 x1`); [`close_group`] adds one token, a copy of the callee's name, per comma of a
///    variadic `max`/`min` after its first (`max(a, b, c)` is `max a max b c`: the name, never an
///    argument); [`rewrite_legacy_calls`] drops `pow1` or renames `pow_1`. So read tokens <= 2 x
///    tokenizer tokens.
/// 3. The conversion. On a table that declares no `pow<N>` and no `pow1_<N>`,
///    [`convert_expression`] writes at most one token per token it reads: an operator or a leaf
///    as itself (an alias as its name), a `neg` folded into its number, `** b e` as `pow b e`, as
///    `1`, as `b` or as `inv b`. It writes a `pow<N>` only where `factorize_to_at_most` splits the
///    exponent into declared powers, which fails on such a table (its `max_power` and
///    `max_fractional_power` are below 2). So converted tokens <= read tokens. A table that
///    declares them writes a power as a chain of them, one operator per factor: `x1**2**62` (14
///    characters) is 62 `pow2` on a table declaring only `pow2`, more than two per character.
/// 4. Depth. Each level of a tree holds at least one token: either nesting depth <= tokens. A
///    defined function is the one exception, as the measure counts a call of one as its
///    definition: `sec(x1)`, 2 tokens, is `inv cos x1`, 3 deep. A call adds the levels its
///    definition is deeper than its tokens, and its name and parentheses, `L + 2` characters,
///    are read as at most two tokens (an implicit `*` and the name); so where each call adds at
///    most `2 (L + 2) - 2` levels (`nesting::calls_within_two_levels_per_character`), a call
///    still accounts for at most two levels per character. Every defined function SimpliPy ships
///    adds one; answers of `simplify` and `prettify` hold none (they are written in the
///    definitions' operators), but the infix text `to_infix` writes from an input can.
///
/// So on such a table a text of `b` bytes reads as at most `2b` tokens nested at most `2b` deep,
/// before and after the conversion, and half the smallest limit is the gate. On any table,
/// [`parse`] measures the tokens it reads and [`convert_expression`] the tokens it writes, so a
/// text is within the limits exactly when [`parse`] reads it.
pub(crate) const TEXT_READ_WITHIN: usize = {
    let smallest = if crate::nesting::MAX_COLLAPSED_DEPTH < crate::nesting::MAX_EXPLICIT_DEPTH {
        crate::nesting::MAX_COLLAPSED_DEPTH
    } else {
        crate::nesting::MAX_EXPLICIT_DEPTH
    };
    (if smallest < crate::MAX_TOKENS {
        smallest
    } else {
        crate::MAX_TOKENS
    }) / 2
};

/// Does every entry read `text` within the limits? Exactly as the entries read it: unread where
/// [`TEXT_READ_WITHIN`] proves it, else by this reader, which measures the tokens it reads and the
/// tokens its conversion writes.
pub(crate) fn text_within_the_limits(text: &str, ops: &Operators) -> bool {
    (text.len() <= TEXT_READ_WITHIN
        && !writes_power_chains(ops)
        && crate::nesting::calls_within_two_levels_per_character(ops))
        || parse(text, ops, true, false, true).is_ok()
}

/// Does the conversion write a power as a chain of `pow<N>` / `pow1_<N>` on this table? Only
/// where it declares one of exponent 2 or more (`factorize_to_at_most` refuses a largest factor
/// below 2).
fn writes_power_chains(ops: &Operators) -> bool {
    ops.max_power >= 2 || ops.max_fractional_power >= 2
}

/// `parse`: `infix_to_prefix` reading the legacy call spellings ([`rewrite_legacy_calls`]) -> (if
/// `convert`) `convert_expression` -> (if `mask_numbers`) `numbers_to_constant`. The high-level entry that
/// closes `simplify(str)` and the flash-ansr canonicalization path. `Err` propagates a
/// `convert_expression` raise. `strict` refuses a call of an undeclared name (the reading of
/// every entry that knows only declared operators); without it the call is kept as written.
pub fn parse(
    infix_expression: &str,
    ops: &Operators,
    convert: bool,
    mask_numbers: bool,
    strict: bool,
) -> Result<Vec<String>, String> {
    let parsed = read_infix_tokens(infix_expression, ops, strict, true)?;
    // The tokenize + shunting stages above are iterative, but
    // `convert_expression` below recurses (its IR flatten) -- cap the TOKENIZED length
    // exactly like the token-list boundary caps its input, or a deep infix string
    // aborts the process where the equivalent token list would raise.
    if parsed.len() > crate::MAX_TOKENS {
        return Err(format!(
            "prefix expression too long ({} tokens > {}); refusing to risk a \
             deep-recursion stack overflow",
            parsed.len(),
            crate::MAX_TOKENS
        ));
    }
    // The tokenizer reads `inf`/`nan`/`1_000` as NAME tokens; refuse them HERE,
    // before `numbers_to_constant` (whose `float()` semantics WOULD read them) can
    // silently absorb a reserved spelling into `<constant>`. Same rule as the token-list
    // boundary (`ensure_tokens_are_tokens`).
    if let Some(t) = parsed
        .iter()
        .find(|t| crate::utils::reserved_numeric_spelling(t))
    {
        return Err(format!(
            "invalid token {t:?}: reserved numeric spelling -- a value to Python or a \
             malformed numeral, but not a simplipy numeric literal; use the canonical \
             spelling ('5', '0.5', '1e-05', '1/3', float(\"inf\"), float(\"-inf\"), \
             float(\"nan\"))"
        ));
    }
    // The nesting limits (`crate::nesting`), on the prefix read, before the conversion walks it.
    if let Some(refusal) = crate::nesting::nesting_refusal(&parsed, ops) {
        return Err(refusal);
    }
    let parsed = if convert {
        convert_expression(&parsed, ops)?
    } else {
        parsed
    };
    Ok(if mask_numbers {
        crate::utils::numbers_to_constant(&parsed)
    } else {
        parsed
    })
}

#[cfg(test)]
mod tests {
    use super::Power;
    use crate::Engine;

    /// The conversion layer's subject is the INPUT LANGUAGE of a table that declares the
    /// legacy sugar (unary hyper-operators, `**`, chain combining) -- exactly what the
    /// in-repo legacy-vocabulary fixture provides (no asset dependence;
    /// the historical expectations below are unchanged, dev_7-3's table verbatim).
    fn engine() -> Option<Engine> {
        Some(crate::legacy_sugar_engine())
    }

    fn p2i(e: &Engine, toks: &[&str], power: Power, realization: bool) -> Result<String, String> {
        let t: Vec<String> = toks.iter().map(|s| s.to_string()).collect();
        e.prefix_to_infix(&t, power, realization)
    }

    /// THE LENGTH GATE'S BOUND (`super::TEXT_READ_WITHIN`), each link on its own: the reader
    /// writes at most two tokens per character of the text, the conversion no more tokens than
    /// it reads, and neither nesting depth passes the token count; so every text up to the gate
    /// reads within every limit. On the shipped table and on the legacy-sugar one (which declares
    /// `pow<N>` and the legacy calls), over adversarial texts and every word of up to four
    /// fragments. A reader that wrote a third token per character fails it.
    #[test]
    fn the_length_gate_bounds_every_reading() {
        use crate::nesting::nesting_depths;
        let shipped = Engine::from_strs(
            include_str!("../assets/engines/acj-4-llm_0.16/config.yaml"),
            "[]",
        )
        .unwrap();
        let sugar = crate::legacy_sugar_engine();
        let mut texts: Vec<String> = [
            // implicit products: the one token the reader writes for no character of its own
            "2x1",
            "2(x1)",
            "(x1)(x2)(x3)",
            "2(x1)3",
            "(x1)2",
            "2x1(x2)(x3)(x4)",
            "1(2)(3)(4)(5)",
            // variadic max/min: one copy of the callee's name per comma after the first
            "max(x1, x2, x3, x4, x5)",
            "min(max(x1, x2, x3), min(x4, x5, x6), x7)",
            "max(1,2,3,4,5,6,7,8,9)",
            "max(max(max(1,2,3),4,5),6,7)",
            // powers: `**`, `^`, negative exponents, chains, the legacy spellings
            "x1**2",
            "x1 ** - - 2",
            "x1^-2",
            "x1^-2^-3^-4",
            "2^2^2^2^2",
            "pow2(x1)",
            "pow1(x1)",
            "pow_1(x1)",
            "pow1_3(x1)",
            "pow3(pow2(x1))",
            "rootn(x1, 3)",
            "x1**(1/3)",
            "x1**-0.5",
            "x1**0",
            "(x1**2)**3",
            // unary minus runs, numbers, the review's literal inputs
            "--x1",
            "-(-(-(-x1)))",
            "x1 - 1/3",
            "-1.5",
            "x1 - -1/3",
            "1 e-5",
            "1e-5*x1",
            "float(\"-inf\")",
            "inf - nan",
            "pi*e",
            // names: one character each where Unicode writes it in several bytes
            "ｘ1*ｘ2",
            "x\u{303}1 + 1",
            "\u{fb03}",
            "\u{bd}",
            "\u{3c0}*x1",
            "\u{3b1}*\u{3b2}*\u{3b3}",
            // the empty text and space
            "",
            " ",
            "  x1  ",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let fragments = [
            "x1", "2", "-", "*", "/", "^", "(", ")", ",", "max(", "sin(", "1/3", "pow2(",
            "\u{ff58}",
        ];
        let mut words = vec![String::new()];
        for _ in 0..4 {
            words = words
                .iter()
                .flat_map(|w| fragments.iter().map(move |f| format!("{w}{f}")))
                .collect();
            texts.extend(words.iter().cloned());
        }
        let (mut read_some, mut converted_some) = (0usize, 0usize);
        assert!(!super::writes_power_chains(shipped.operators_ref()));
        assert!(super::writes_power_chains(sugar.operators_ref()));
        for engine in [&shipped, &sugar] {
            let ops = engine.operators_ref();
            // links 3 and the gate hold where the conversion writes no chain of powers
            let chains = super::writes_power_chains(ops);
            for text in &texts {
                let characters = text.chars().count();
                assert!(characters <= text.len());
                let Ok(read) = super::read_infix_tokens(text, ops, false, true) else {
                    continue;
                };
                read_some += 1;
                assert!(
                    read.len() <= 2 * characters,
                    "{text:?} reads as {} tokens, more than twice its {characters} characters: \
                     {read:?}",
                    read.len()
                );
                let d = nesting_depths(&read, ops);
                assert!(
                    d.collapsed <= d.explicit && d.explicit <= read.len().max(1),
                    "{text:?}"
                );
                if text.len() <= super::TEXT_READ_WITHIN && !chains {
                    assert!(super::text_within_the_limits(text, ops), "{text:?}");
                }
                let Ok(converted) = super::convert_expression(&read, ops) else {
                    continue;
                };
                converted_some += 1;
                assert!(
                    chains || converted.len() <= read.len(),
                    "{text:?} converts to more tokens than it reads: {read:?} -> {converted:?}"
                );
                let d = nesting_depths(&converted, ops);
                assert!(d.explicit <= converted.len().max(1), "{text:?}");
            }
        }
        // the family reaches the reader, not only its refusals
        assert!(
            read_some > 10_000 && converted_some > 5_000,
            "{read_some} {converted_some}"
        );
        // where the table declares powers, link 3 fails: a power is written as a chain of them
        let ops = sugar.operators_ref();
        let text = format!("x1**{}", 1_u64 << 62);
        let read = super::read_infix_tokens(&text, ops, false, true).unwrap();
        let converted = super::convert_expression(&read, ops).unwrap();
        assert_eq!(read.len(), 3, "{read:?}");
        assert_eq!(converted.len(), 32, "{converted:?}"); // pow4 x 31, x1
        assert!(text.len() < converted.len());
        // past the gate the text is read: a product written out 481 deep is refused
        let deep = format!("{}x1", "x1*".repeat(super::TEXT_READ_WITHIN));
        assert!(deep.len() > super::TEXT_READ_WITHIN);
        let ops = shipped.operators_ref();
        assert!(super::text_within_the_limits(&deep, ops));
        let deeper = format!("{}x1", "x1*".repeat(crate::nesting::MAX_EXPLICIT_DEPTH));
        assert!(!super::text_within_the_limits(&deeper, ops));
    }

    /// THE LENGTH GATE AND DEFINED FUNCTIONS (its link 4): the measure counts a call as its
    /// definition. Every definition SimpliPy ships adds one level to a call, within the gate's
    /// two levels per character; on a table defining `f` as fifty nested `sin`, a text of 50
    /// characters is nested 801 deep, so the gate reads every text there, and refuses this one.
    #[test]
    fn a_definition_deeper_than_its_call_allows_takes_the_gate_away() {
        use crate::nesting::{calls_within_two_levels_per_character, nesting_depths};
        let shipped = Engine::from_strs(
            include_str!("../assets/engines/acj-4-llm_0.16/config.yaml"),
            "[]",
        )
        .unwrap();
        assert!(calls_within_two_levels_per_character(
            shipped.operators_ref()
        ));
        let body = format!("{}_0{}", "sin(".repeat(50), ")".repeat(50));
        let yaml = include_str!("../tests/fixtures/vocab32/config.yaml").replacen(
            "defined_functions:\n",
            &format!("defined_functions:\n  f:\n    arity: 1\n    definition: \"{body}\"\n"),
            1,
        );
        let deep = Engine::from_strs(&yaml, "[]").unwrap();
        let ops = deep.operators_ref();
        assert!(!calls_within_two_levels_per_character(ops));
        let text = format!("{}x1{}", "f(".repeat(16), ")".repeat(16));
        assert!(text.len() <= super::TEXT_READ_WITHIN);
        let tokens: Vec<String> = std::iter::repeat("f")
            .take(16)
            .chain(["x1"])
            .map(String::from)
            .collect();
        let d = nesting_depths(&tokens, ops);
        assert_eq!((d.explicit, d.collapsed), (801, 801));
        assert!(!super::text_within_the_limits(&text, ops));
        let refused = super::parse(&text, ops, true, false, true).unwrap_err();
        assert!(
            refused.starts_with("expression nested too deeply"),
            "{refused}"
        );
    }

    /// A table that declares powers writes `** b n` as a chain of them, one level per factor of
    /// `n`: the conversion measures the depth it writes and refuses past the explicit limit while
    /// its tree is still shallow (a text that read 199 deep was written 3,169 deep on this table,
    /// and 6,238 deep with `pow2` its only power, which needed 1.99 MB of stack), and it reads
    /// every `pow<N>` it mints, an exponent of 2^63 or more included (that one read as a leaf).
    #[test]
    fn a_power_is_measured_as_the_conversion_writes_it() {
        let sugar = crate::legacy_sugar_engine();
        let ops = sugar.operators_ref();
        let power = 1_u64 << 62;
        let text = format!(
            "{}x1{}",
            "(".repeat(99),
            format!("*x2)**{power}").repeat(99)
        );
        let read = super::read_infix_tokens(&text, ops, false, true).unwrap();
        let d = crate::nesting::nesting_depths(&read, ops);
        assert_eq!((d.explicit, d.collapsed), (199, 199));
        let refused = super::parse(&text, ops, true, false, true).unwrap_err();
        assert!(
            refused.starts_with(
                "expression nested too deeply: as converted, its explicit depth is at least 481 "
            ),
            "{refused}"
        );
        assert_eq!(super::convert_expression(&read, ops).unwrap_err(), refused);
        // within the limits the chain is written whole
        let shallow = format!("{}x1{}", "(".repeat(3), format!("*x2)**{power}").repeat(3));
        let written = super::parse(&shallow, ops, true, false, true).unwrap();
        assert_eq!(written.iter().filter(|t| *t == "pow4").count(), 3 * 31);
        // every minted power is read back as one, past i64 too
        let past = super::parse(&format!("x1**{}", 1_u128 << 63), ops, true, false, true).unwrap();
        assert_eq!(past.last().map(String::as_str), Some("x1"), "{past:?}");
        let exponent: u128 = past[..past.len() - 1]
            .iter()
            .map(|t| {
                crate::operators::pow_power(t)
                    .map(|p| p as u128)
                    .unwrap_or(0)
            })
            .product();
        assert_eq!(exponent, 1_u128 << 63, "{past:?}");
    }

    /// Branch-discriminating cases pinning the render contract in CI.
    #[test]
    fn prefix_to_infix_traps() {
        let Some(e) = engine() else { return };
        let f = Power::Func;
        let s = Power::StarStar;
        // neg strict-< (equal-prec NO parens) vs inv <= ; realization preempt; paren-keeping.
        assert_eq!(p2i(&e, &["neg", "neg", "x1"], f, false).unwrap(), "--x1");
        assert_eq!(
            p2i(&e, &["inv", "inv", "x1"], f, false).unwrap(),
            "1/(1/x1)"
        );
        assert_eq!(
            p2i(&e, &["*", "x2", "inv", "x1"], f, false).unwrap(),
            "x2 * (1/x1)"
        );
        assert_eq!(
            p2i(&e, &["-", "x1", "+", "x2", "x3"], f, false).unwrap(),
            "x1 - (x2 + x3)"
        );
        assert_eq!(
            p2i(&e, &["/", "/", "x1", "x2", "x3"], f, false).unwrap(),
            "x1 / x2 / x3"
        );
        // An equal-precedence RIGHT operand keeps its parens (no flattening) -- the render half
        // of the round-trip identity.
        assert_eq!(
            p2i(&e, &["*", "/", "x1", "x2", "/", "x3", "x4"], f, false).unwrap(),
            "x1 / x2 * (x3 / x4)"
        );
        assert_eq!(
            p2i(&e, &["+", "a", "+", "b", "c"], f, false).unwrap(),
            "a + (b + c)"
        );
        // pow rendering + spacing.
        assert_eq!(
            p2i(&e, &["pow", "x1", "x2"], f, false).unwrap(),
            "pow(x1, x2)"
        );
        assert_eq!(p2i(&e, &["**", "x1", "x2"], f, false).unwrap(), "x1 ** x2");
        assert_eq!(
            p2i(&e, &["pow", "pow", "x1", "x2", "x3"], s, false).unwrap(),
            "(x1 ** x2) ** x3"
        );
        assert_eq!(
            p2i(&e, &["*", "pow", "x1", "x2", "pow2", "x3"], s, false).unwrap(),
            "x1 ** x2 * x3**2"
        );
        assert_eq!(
            p2i(&e, &["pow2", "neg", "x1"], s, false).unwrap(),
            "(-x1)**2"
        );
        assert_eq!(p2i(&e, &["sqrt", "x1"], s, false).unwrap(), "x1**(1/2)");
        // realization=True: only +,-,* infix; neg/div func-form; power ignored.
        assert_eq!(
            p2i(&e, &["neg", "x1"], f, true).unwrap(),
            "simplipy.operators.neg(x1)"
        );
        assert_eq!(
            p2i(&e, &["pow", "x1", "x2"], s, true).unwrap(),
            "simplipy.operators.pow(x1, x2)"
        );
        assert_eq!(
            p2i(&e, &["+", "*", "x1", "x2", "sin", "x3"], f, true).unwrap(),
            "x1 * x2 + simplipy.operators.sin(x3)"
        );
        // empty -> "" ; malformed -> Err (failure-parity).
        assert_eq!(p2i(&e, &[], f, false).unwrap(), "");
        assert!(p2i(&e, &["+", "x1"], f, false).is_err());
        assert!(p2i(&e, &["+", "x1", "x2", "x3"], f, false).is_err());
    }

    fn i2p(e: &Engine, s: &str) -> Vec<String> {
        e.infix_to_prefix(s).unwrap()
    }

    /// infix_to_prefix traps pinning the parse contract in CI.
    #[test]
    fn infix_to_prefix_traps() {
        let Some(e) = engine() else { return };
        let v = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| s.to_string()).collect() };
        // leading unary (only reachable insert(-1)==push path); standalone '-'.
        assert_eq!(i2p(&e, "-x1"), v(&["neg", "x1"]));
        assert_eq!(i2p(&e, "-"), v(&["neg"]));
        // '^' normalizes to '**' in the unary-minus lookahead too. These two pinned
        // the 9.10 bug for a while (the minus bound OUTSIDE the power, a value
        // change on a public entry point): a minus in exponent position is the
        // exponent's sign.
        assert_eq!(i2p(&e, "x1 ** - x2"), v(&["**", "x1", "neg", "x2"]));
        assert_eq!(i2p(&e, "x1 ^ - x2"), v(&["**", "x1", "neg", "x2"]));
        // The 9.10 exponent-sign corpus: literal and variable exponents, both power
        // spellings, a call base, a chained sign, an exponent power chain, and the
        // one shape where the minus really is outside (prefix position, unchanged).
        assert_eq!(i2p(&e, "2^-3"), v(&["**", "2", "neg", "3"]));
        assert_eq!(i2p(&e, "2**-3"), v(&["**", "2", "neg", "3"]));
        assert_eq!(i2p(&e, "x0^-2"), v(&["**", "x0", "neg", "2"]));
        assert_eq!(i2p(&e, "2^-x0"), v(&["**", "2", "neg", "x0"]));
        assert_eq!(i2p(&e, "sin(x0)^-1"), v(&["**", "sin", "x0", "neg", "1"]));
        assert_eq!(i2p(&e, "x0 ^ - - 2"), v(&["**", "x0", "neg", "neg", "2"]));
        assert_eq!(
            i2p(&e, "x0 ^ -2 ** 3"),
            v(&["**", "x0", "neg", "**", "2", "3"])
        );
        assert_eq!(
            i2p(&e, "x0 ^ -2 + 1"),
            v(&["+", "**", "x0", "neg", "2", "1"])
        );
        assert_eq!(
            i2p(&e, "a ** -b ** c"),
            v(&["**", "a", "neg", "**", "b", "c"])
        );
        assert_eq!(i2p(&e, "x0 ^ (-2)"), v(&["**", "x0", "neg", "2"]));
        // function-name left neighbor -> unary, and the function applies to it (it
        // used to read -(sin x1)); neg float precedence both ways.
        assert_eq!(i2p(&e, "sin - x1"), v(&["sin", "neg", "x1"]));
        assert_eq!(i2p(&e, "sin-x1"), v(&["sin", "neg", "x1"]));
        assert_eq!(i2p(&e, "-x1 ** 2"), v(&["neg", "**", "x1", "2"]));
        assert_eq!(i2p(&e, "-x1 * x2"), v(&["*", "neg", "x1", "x2"]));
        // associativity-respecting pop: left-assoc chains parse left-assoc; '**' right-assoc.
        assert_eq!(
            i2p(&e, "a - b - c - d"),
            v(&["-", "-", "-", "a", "b", "c", "d"])
        );
        assert_eq!(
            i2p(&e, "1/2 * m * v ** 2"),
            v(&["*", "*", "/", "1", "2", "m", "**", "v", "2"])
        );
        assert_eq!(i2p(&e, "a ** b ** c"), v(&["**", "a", "**", "b", "c"]));
        assert_eq!(i2p(&e, "1/x1"), v(&["/", "1", "x1"]));
        // tokenizer: '**' before '*', empty parens.
        assert_eq!(i2p(&e, "x1***x2"), v(&["*", "**", "x1", "x2"]));
        // A character outside the grammar is refused, named with its position (API-1: it
        // used to be dropped, so `|x0|` read as `x0`).
        for (text, named) in [
            ("x1 $ x2", "'$' at position 3"),
            ("|x0|", "'|' at position 0"),
            ("x0!", "'!' at position 2"),
            ("?0 + x1", "'?' at position 0"),
            ("~x0", "'~' at position 0"),
            ("<constant_a-b>*x0", "'<' at position 0"),
            ("ｘ０", "'ｘ' at position 0"),
            ("[x0]", "'[' at position 0"),
            ("x0\0 + 1", "'\\0' at position 2"),
        ] {
            let error = e.infix_to_prefix(text).unwrap_err();
            assert!(error.contains(named), "{text:?}: {error}");
        }
        assert_eq!(i2p(&e, "()"), Vec::<String>::new());
        assert_eq!(i2p(&e, ""), Vec::<String>::new());
        // Implicit multiplication: an ordinary `*`, same precedence.
        assert_eq!(i2p(&e, "2x"), v(&["*", "2", "x"]));
        assert_eq!(i2p(&e, "0x10"), v(&["*", "0", "x10"]));
        // a hexadecimal spelling is no numeral here: `0x1F` is 0 times the variable `x1F`
        assert_eq!(i2p(&e, "0x1F"), v(&["*", "0", "x1F"]));
        assert_eq!(i2p(&e, "2(x1 + 1)"), v(&["*", "2", "+", "x1", "1"]));
        assert_eq!(i2p(&e, "(x1)(x2)"), v(&["*", "x1", "x2"]));
        assert_eq!(i2p(&e, "(x1)2"), v(&["*", "x1", "2"]));
        assert_eq!(i2p(&e, "1/2x1"), v(&["*", "/", "1", "2", "x1"]));
        assert_eq!(i2p(&e, "2^3x1"), v(&["*", "**", "2", "3", "x1"]));
        assert_eq!(i2p(&e, "3e2x1"), v(&["*", "3e2", "x1"]));
        assert_eq!(i2p(&e, "2sin(x1)"), v(&["*", "2", "sin", "x1"]));
        assert_eq!(i2p(&e, "2(-x1)"), v(&["*", "2", "neg", "x1"]));
        // A name never starts a product: `f(x)` is a call for every name, known or not.
        assert_eq!(i2p(&e, "sin(x1)"), v(&["sin", "x1"]));
        assert_eq!(i2p(&e, "sqrt(x1)"), v(&["sqrt", "x1"]));
        assert_eq!(i2p(&e, "x1(x2)"), v(&["x1", "x2"]));
        // Touching numbers stay malformed, and so does Python's digit grouping.
        assert_eq!(i2p(&e, "1.5.3"), v(&["1.5", ".3"]));
        assert_eq!(i2p(&e, "1_000"), v(&["1", "_000"]));
        // Whitespace separates tokens; every whitespace char like a space.
        assert_eq!(i2p(&e, "2\tx1"), v(&["*", "2", "x1"]));
        assert_eq!(i2p(&e, "x1 * * 2"), v(&["**", "x1", "2"]));
        assert_eq!(i2p(&e, "1 e-5 * x1"), v(&["*", "1e-5", "x1"]));
        assert_eq!(i2p(&e, "1e -5"), v(&["-", "*", "1", "np.e", "5"]));
        // the joined exponent reads like the touching one, also before a name
        assert_eq!(i2p(&e, "1 e-5x1"), v(&["*", "1e-5", "x1"]));
        assert_eq!(i2p(&e, "1 e5x1"), v(&["*", "1e5", "x1"]));
        // a character outside the grammar between them is refused, not skipped
        assert!(e.infix_to_prefix("1 $ e5").is_err());
        // A function without parentheses: below powers, above signs, products and sums.
        assert_eq!(i2p(&e, "sin x1"), v(&["sin", "x1"]));
        assert_eq!(i2p(&e, "sin x1^2"), v(&["sin", "**", "x1", "2"]));
        assert_eq!(i2p(&e, "sin x1 / 2"), v(&["/", "sin", "x1", "2"]));
        assert_eq!(
            i2p(&e, "sin x1 * x2 + 1"),
            v(&["+", "*", "sin", "x1", "x2", "1"])
        );
        assert_eq!(i2p(&e, "sin -x1^2"), v(&["sin", "neg", "**", "x1", "2"]));
        assert_eq!(i2p(&e, "-sin x1"), v(&["neg", "sin", "x1"]));
        assert_eq!(i2p(&e, "sin cos x1"), v(&["sin", "cos", "x1"]));
        assert_eq!(i2p(&e, "x1^sin x2"), v(&["**", "x1", "sin", "x2"]));
        assert_eq!(i2p(&e, "x1^-sin x2"), v(&["**", "x1", "neg", "sin", "x2"]));
        assert_eq!(i2p(&e, "2 sin x1"), v(&["*", "2", "sin", "x1"]));
        assert_eq!(
            i2p(&e, "sin x1 + 2x2"),
            v(&["+", "sin", "x1", "*", "2", "x2"])
        );
        assert_eq!(i2p(&e, "sin(2x1)"), v(&["sin", "*", "2", "x1"]));
        // an implicit product inside a bracketless argument is ambiguous and refused
        for text in [
            "sin 2x1",
            "sin 2 x1",
            "sin 2(x1 + 1)",
            "sin x1^2 cos x1",
            "sin -(x1) 2",
            "sin -(cos x1) 2",
            "exp abs((exp x2)) pi",
            "sin x1^(cos x2) 2",
        ] {
            assert!(e.infix_to_prefix(text).is_err(), "{text}");
        }
        assert_eq!(i2p(&e, "sin (x1)^2"), v(&["**", "sin", "x1", "2"]));
        // Two operands separated by whitespace alone are refused, not guessed.
        for text in ["x1 x2", "x 1", "2 3", "1 000", "sin x1 x2"] {
            assert!(e.infix_to_prefix(text).is_err(), "{text}");
        }
        // scientific notation single token.
        assert_eq!(i2p(&e, "1.5e-2 * x1"), v(&["*", "1.5e-2", "x1"]));
        // 2-ary CALL SYNTAX: the comma is a real argument separator -- it
        // used to be silently dropped, fusing the arguments (`rootn(x0, x1 - 1)`
        // parsed as rootn(x0 - x1, 1)). Composite args on either side, nesting,
        // and unary minus directly after the separator.
        assert_eq!(i2p(&e, "rootn(x0, 3)"), v(&["rootn", "x0", "3"]));
        assert_eq!(
            i2p(&e, "rootn(x0, x1 - 1)"),
            v(&["rootn", "x0", "-", "x1", "1"])
        );
        assert_eq!(
            i2p(&e, "pow(x0 + 1, x1 - 2)"),
            v(&["pow", "+", "x0", "1", "-", "x1", "2"])
        );
        assert_eq!(
            i2p(&e, "rootn(pow(x0, 2), x1 + 1)"),
            v(&["rootn", "pow", "x0", "2", "+", "x1", "1"])
        );
        assert_eq!(i2p(&e, "pow(x0, -2)"), v(&["pow", "x0", "neg", "2"]));
        assert_eq!(i2p(&e, "<constant> * x1"), v(&["*", "<constant>", "x1"]));
        // round-trip identity (parse half; paired with the paren-keeping render).
        let pre = v(&["*", "a", "*", "b", "c"]);
        let inf = e.prefix_to_infix(&pre, Power::StarStar, false).unwrap();
        assert_eq!(e.parse(&inf, false, false, false).unwrap(), pre);
    }

    /// RESERVED CONSTANT NAMES of the infix language (emit-parse closure): the pretty
    /// renderer spells the canonical constants as bare `pi`/`e`/`inf`/`nan`, so the infix
    /// parser reads exactly those identifiers back as the constants -- previously they
    /// re-parsed as free VARIABLES and the value silently changed on feed-back.
    #[test]
    fn infix_reserved_constant_names() {
        let Some(e) = engine() else { return };
        let v = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| s.to_string()).collect() };
        assert_eq!(i2p(&e, "x0 + pi"), v(&["+", "x0", "np.pi"]));
        assert_eq!(i2p(&e, "e*x0"), v(&["*", "np.e", "x0"]));
        assert_eq!(i2p(&e, "inf"), v(&["float(\"inf\")"]));
        assert_eq!(i2p(&e, "nan"), v(&["float(\"nan\")"]));
        assert_eq!(i2p(&e, "-inf"), v(&["neg", "float(\"inf\")"]));
        // The dotted spellings stay atomic idents and pass through unmapped.
        assert_eq!(i2p(&e, "np.pi + x0"), v(&["+", "np.pi", "x0"]));
        // Prefixed/suffixed identifiers are NOT reserved (`pie`, `inf2` stay variables).
        assert_eq!(i2p(&e, "pie + inf2"), v(&["+", "pie", "inf2"]));
    }

    /// A call gives its operator exactly its arity in arguments; `max` and `min` take any
    /// number of at least two, nested to the right (sympy prints `Max(x0, x1, x2)`). Every
    /// other count is refused by name, as is a comma no declared operator's call holds.
    #[test]
    fn calls_take_their_operators_arity_and_max_min_nest() {
        use crate::operators::{OperatorSpec, Operators};
        let mut specs: rustc_hash::FxHashMap<String, OperatorSpec> = Default::default();
        let mut order = Vec::new();
        for (name, arity, alias) in [
            ("+", 2, ""),
            ("-", 2, ""),
            ("*", 2, ""),
            ("sin", 1, ""),
            ("max", 2, "Max"),
            ("min", 2, "Min"),
        ] {
            order.push(name.to_string());
            specs.insert(
                name.to_string(),
                OperatorSpec {
                    realization: name.to_string(),
                    alias: if alias.is_empty() {
                        vec![]
                    } else {
                        vec![alias.to_string()]
                    },
                    inverse: None,
                    arity,
                    precedence: None,
                    commutative: false,
                    family: None,
                    slow: false,
                },
            );
        }
        let ops = Operators::from_specs(order, specs);
        let read = |s: &str| super::infix_to_prefix(s, &ops, false);
        let v = |xs: &[&str]| -> Result<Vec<String>, String> {
            Ok(xs.iter().map(|s| s.to_string()).collect())
        };
        let err = |m: &str| -> Result<Vec<String>, String> { Err(m.to_string()) };
        assert_eq!(read("max(x0, x1)"), v(&["max", "x0", "x1"]));
        assert_eq!(
            read("max(x0, x1, x2)"),
            v(&["max", "x0", "max", "x1", "x2"])
        );
        assert_eq!(
            read("Max(x0, x1 + 1, -x2, sin(x3))"),
            v(&["Max", "x0", "Max", "+", "x1", "1", "Max", "neg", "x2", "sin", "x3"])
        );
        assert_eq!(
            read("min(max(x0, x1, x2), x3) * 2"),
            v(&["*", "min", "max", "x0", "max", "x1", "x2", "x3", "2"])
        );
        assert_eq!(read("Min(x0, x1)"), v(&["Min", "x0", "x1"]));
        assert_eq!(read("sin(x0, x1)"), err("sin takes 1 argument, got 2"));
        assert_eq!(read("max(x0)"), err("max takes 2 arguments, got 1"));
        assert_eq!(read("max()"), err("max takes 2 arguments, got 0"));
        assert_eq!(read("sin()"), err("sin takes 1 argument, got 0"));
        let comma = "a comma outside a call's argument list";
        assert_eq!(read("(x0, x1)"), err(comma));
        assert_eq!(read("x0, x1"), err(comma));
        assert_eq!(read("x0 * (x1, x2)"), err(comma));
        assert_eq!(
            read("max(x0, , x1)"),
            err("an empty argument in a call's argument list")
        );
        // a parenthesized argument is one argument
        assert_eq!(read("max((x0, x1), x2)"), err(comma));
        assert_eq!(read("sin((x0))"), v(&["sin", "x0"]));
        // the tolerant reading passes a call of an undeclared name through as written
        assert_eq!(read("foo(x0, x1, x2)"), v(&["foo", "x0", "x1", "x2"]));
        assert_eq!(read("foo()"), v(&["foo"]));
    }

    /// `**` conversion under a CLEAN config (no `pow{N}`/`pow1_{N}` in the vocabulary):
    /// every exponent keeps the core binary `pow` -- the legacy hyper-op spellings exist
    /// only in configs that declare them (the dev_7-3 pins above stay byte-identical).
    /// Previously the float-fraction branch emitted `pow1_2` unconditionally, so
    /// `x0^0.5` produced a token the clean engine then rejected as malformed.
    #[test]
    fn power_conversion_keeps_binary_pow_without_the_hyper_vocabulary() {
        use crate::operators::{OperatorSpec, Operators};
        let mut specs: rustc_hash::FxHashMap<String, OperatorSpec> = Default::default();
        let mut order = Vec::new();
        for (name, arity, prec) in [("+", 2, 1.0), ("*", 2, 2.0), ("pow", 2, 3.0)] {
            order.push(name.to_string());
            specs.insert(
                name.to_string(),
                OperatorSpec {
                    realization: name.to_string(),
                    alias: vec![],
                    inverse: None,
                    arity,
                    precedence: Some(prec),
                    commutative: arity == 2 && name != "pow",
                    family: None,
                    slow: false,
                },
            );
        }
        let ops = Operators::from_specs(order, specs);
        let p = |s: &str| super::parse(s, &ops, true, false, true).unwrap();
        let v = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| s.to_string()).collect() };
        assert_eq!(p("x0^2"), v(&["pow", "x0", "2"]));
        assert_eq!(p("x0^0.5"), v(&["pow", "x0", "0.5"]));
        assert_eq!(p("x0^(-0.5)"), v(&["pow", "x0", "-0.5"]));
        assert_eq!(p("x0^2.0"), v(&["pow", "x0", "2.0"]));
        // the strict reading refuses a call of an undeclared name, naming it; the tolerant
        // reading keeps it as written
        assert_eq!(
            super::parse("sqrt(x0^2)", &ops, true, false, true),
            Err(
                "unknown function 'sqrt' in 'sqrt(x0^2)': this engine declares no operator \
                 by that name"
                    .to_string()
            )
        );
        assert_eq!(
            super::parse("sqrt(x0)", &ops, true, false, false).unwrap(),
            v(&["sqrt", "x0"])
        );
    }

    fn conv(e: &Engine, toks: &[&str]) -> Result<Vec<String>, String> {
        let t: Vec<String> = toks.iter().map(|s| s.to_string()).collect();
        e.convert_expression(&t)
    }

    /// convert_expression traps pinning the normalization contract in CI.
    #[test]
    fn convert_expression_traps() {
        let Some(e) = engine() else { return };
        let v = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| s.to_string()).collect() };
        // integer exponent (live) + negative + pow1-vanish.
        assert_eq!(conv(&e, &["**", "x1", "2"]).unwrap(), v(&["pow2", "x1"]));
        assert_eq!(
            conv(&e, &["**", "x1", "-2"]).unwrap(),
            v(&["inv", "pow2", "x1"])
        );
        assert_eq!(conv(&e, &["**", "x1", "1"]).unwrap(), v(&["x1"]));
        // x**0 -> 1 (never the invalid 'pow0' token).
        assert_eq!(conv(&e, &["**", "x1", "0"]).unwrap(), v(&["1"]));
        // chain factorize order + VE fallback.
        assert_eq!(
            conv(&e, &["**", "x1", "6"]).unwrap(),
            v(&["pow2", "pow3", "x1"])
        );
        // phantom-pow gate: 7 is non-5-smooth -> binary pow kept (a bare pow7 would corrupt arity).
        assert_eq!(
            conv(&e, &["**", "x1", "7"]).unwrap(),
            v(&["pow", "x1", "7"])
        );
        assert_eq!(
            conv(&e, &["**", "x1", "30"]).unwrap(),
            v(&["pow2", "pow3", "pow5", "x1"])
        );
        assert_eq!(
            conv(&e, &["pow2", "pow2", "pow2", "x1"]).unwrap(),
            v(&["pow4", "pow2", "x1"])
        );
        // A fractional power is NOT absorbed into an integer chain (and vice versa).
        assert_eq!(
            conv(&e, &["pow2", "pow1_3", "x1"]).unwrap(),
            v(&["pow2", "pow1_3", "x1"])
        );
        assert_eq!(
            conv(&e, &["pow1_3", "pow2", "x1"]).unwrap(),
            v(&["pow1_3", "pow2", "x1"])
        );
        // Genuine same-family chains still combine.
        assert_eq!(
            conv(&e, &["pow1_2", "pow1_2", "x1"]).unwrap(),
            v(&["pow1_4", "x1"])
        );
        // inner non-smooth exponent stays binary; smooth outer still absorbs to pow2.
        assert_eq!(
            conv(&e, &["**", "**", "x1", "7", "2"]).unwrap(),
            v(&["pow2", "pow", "x1", "7"])
        );
        // neg-of-literal toggles ONE minus.
        assert_eq!(conv(&e, &["neg", "5"]).unwrap(), v(&["-5"]));
        assert_eq!(conv(&e, &["neg", "-5"]).unwrap(), v(&["5"]));
        // ... where the literal so written is the negation: an integer has one zero, a float two.
        assert_eq!(conv(&e, &["neg", "0"]).unwrap(), v(&["neg", "0"]));
        assert_eq!(conv(&e, &["neg", "0.0"]).unwrap(), v(&["-0.0"]));
        // and the renderer writes the integer `-0` as the `0` it is, which reads back as it
        assert_eq!(p2i(&e, &["-0"], Power::Func, false).unwrap(), "0");
        assert_eq!(p2i(&e, &["-0.0"], Power::Func, false).unwrap(), "-0.0");
        assert_eq!(
            conv(&e, &["+", "neg", "2", "x1"]).unwrap(),
            v(&["+", "-2", "x1"])
        );
        // float branch + integer-fraction (live: v^(3/2)).
        assert_eq!(
            conv(&e, &["**", "x1", "0.5"]).unwrap(),
            v(&["pow1_2", "x1"])
        );
        assert_eq!(
            conv(&e, &["**", "x1", "2.5"]).unwrap(),
            v(&["pow1_2", "pow5", "x1"])
        );
        assert_eq!(
            conv(&e, &["**", "x1", "0.2"]).unwrap(),
            v(&["pow1_5", "x1"])
        );
        assert_eq!(
            conv(&e, &["**", "x1", "0.1"]).unwrap(),
            v(&["pow", "x1", "0.1"])
        ); // gate-fail KEEP
        assert_eq!(conv(&e, &["**", "x1", "0.0"]).unwrap(), v(&["1"]));
        assert_eq!(
            conv(&e, &["**", "x1", "/", "3", "2"]).unwrap(),
            v(&["pow1_2", "pow3", "x1"])
        );
        assert_eq!(
            conv(&e, &["**", "x1", "/", "-2", "3"]).unwrap(),
            v(&["inv", "pow1_3", "pow2", "x1"])
        );
        // A float exponent whose exact ratio exceeds i128 KEEPS binary pow.
        // 2^128 / 2^129 wrapped `num0 << e` to numerator 0 and folded x**3.4e38 to `1`;
        // 3*2^127 wrapped to i128::MIN (debug: abs() overflow panic in `reduce`).
        for huge in [
            "3.402823669209385e38",
            "6.80564733841877e38",
            "5.104235503814077e38",
        ] {
            assert_eq!(
                conv(&e, &["**", "x1", huge]).unwrap(),
                v(&["pow", "x1", huge]),
                "out-of-i128-domain exponent {huge} must KEEP"
            );
        }
        // A raw `pow<N>` the table does not declare is refused (the original raised KeyError),
        // never read as an operator the other readers read as a leaf.
        for raw in ["pow7", "pow1"] {
            let refused = conv(&e, &[raw, "x1"]).unwrap_err();
            assert!(
                refused.contains(&format!("undeclared operator {raw:?}")),
                "{refused}"
            );
        }
        // The dead float-division branch KEEPS binary pow now --
        // the legacy raise (int('2.0') failure-parity) fired on the engine's OWN
        // divisor-side rendered infix, and the engine's own output must always
        // re-parse.
        assert_eq!(
            conv(&e, &["**", "x1", "/", "2.0", "3.0"]).unwrap(),
            v(&["pow", "x1", "/", "2.0", "3.0"])
        );
    }

    /// parse traps pinning the high-level parse contract in CI.
    #[test]
    fn parse_traps() {
        let Some(e) = engine() else { return };
        let v = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| s.to_string()).collect() };
        let p = |s: &str, c: bool, m: bool| e.parse(s, c, m, false).unwrap();
        // default (convert=True, mask=False): integer power + negative exponent -> inv,
        // the reciprocal. (Until the 9.10 fix the reader bound the exponent's minus
        // OUTSIDE the power, this pinned `x1 ** -2` to neg(pow2(x1)) = -(x1^2), and the
        // old comment declared 'neg (NOT inv)' as if the wrong value were the contract.)
        assert_eq!(p("x1 ^ 2", true, false), v(&["pow2", "x1"]));
        assert_eq!(p("x1 ** -2", true, false), v(&["inv", "pow2", "x1"]));
        assert_eq!(p("x1 ** -1", true, false), v(&["inv", "x1"]));
        // mask_numbers=True -> numbers_to_constant (float()-based).
        assert_eq!(
            p("3.14 * x1 + 2", true, true),
            v(&["+", "*", "<constant>", "x1", "<constant>"])
        );
        // convert=False -> raw infix_to_prefix (no ** conversion).
        assert_eq!(p("x1 + x2", false, false), v(&["+", "x1", "x2"]));
        // The legacy call spellings are read where they are called; a bare name is a symbol.
        for c in [true, false] {
            assert_eq!(p("pow_1(x0)", c, false), v(&["inv", "x0"]));
            assert_eq!(p("x1*pow1(x0)", c, false), v(&["*", "x1", "x0"]));
            assert_eq!(p("x0*pow_1", c, false), v(&["*", "x0", "pow_1"]));
            assert_eq!(
                p("pow_1 + pow_1(x1)", c, false),
                v(&["+", "pow_1", "inv", "x1"])
            );
        }
    }
}
