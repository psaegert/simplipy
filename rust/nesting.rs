//! NESTING LIMITS: how deeply an expression may nest, checked in one O(n) pass at every entry
//! that reads one, before anything walks its tree.
//!
//! The readers, the canonical state and the printers walk a tree recursively, so the stack an
//! entry needs grows with how deeply the expression nests. Two measures bound it:
//!
//! * the EXPLICIT DEPTH: the number of nodes on the longest path from the root to a leaf, every
//!   operator one level, a tagged bag (`<add> ... </add>`) one level, a section marker
//!   (`<sub>`, `<div>`) none, a leaf one. `sin(x1)` is 2, `x1 + x2*x3` is 3.
//! * the COLLAPSED DEPTH: the same count, except that a `+` or `-` directly under a `+`, `-` or
//!   `<add>`, and a `*` or `/` directly under a `*`, `/` or `<mul>`, adds no level (an `<add>`
//!   in an `<add>`, a `<mul>` in a `<mul>` likewise): a sum or a product written as a chain of
//!   binary operators is one level, as the tagged form writes it as one bag.
//!   `x1 - x2 - x3 - x4` is explicit 4 and collapsed 2.
//!
//! An expression is read when its collapsed depth is at most [`MAX_COLLAPSED_DEPTH`] and its
//! explicit depth at most [`MAX_EXPLICIT_DEPTH`]; anything deeper is refused with one
//! `ValueError` that names the measure over its limit, its value and the limit.
//!
//! A DEFINED FUNCTION (`crate::defined`) counts as its definition: an argument stands as deep
//! below the call as its deepest `_k` stands in the definition (never shallower than written),
//! and the call reaches at least as deep as the definition's own deepest node, with no level
//! collapsed inside it. So the count bounds both readings, the expression as written and the
//! expanded one the canonical state and the evaluators read.
//!
//! A token is an operator here when any reader reads it as one (a declared operator, a core
//! token, a defined function, `**`, an alias or a realization spelling), with the largest
//! arity any reader gives it. Reading more structure than a reader does only deepens the count,
//! so the count bounds every reader's tree. The pass never fails: a malformed sequence is
//! measured as far as it goes, and refused as malformed by its reader.
use crate::operators::Operators;

/// The largest collapsed depth an entry reads.
pub(crate) const MAX_COLLAPSED_DEPTH: usize = 200;
/// The largest explicit depth an entry reads.
pub(crate) const MAX_EXPLICIT_DEPTH: usize = 480;

/// An expression's two nesting depths (the module documentation defines both).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Depths {
    pub explicit: usize,
    pub collapsed: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    Sum,
    Product,
    Other,
}

fn family_of(canonical: &str) -> Family {
    match canonical {
        "+" | "-" | "<add>" => Family::Sum,
        "*" | "/" | "<mul>" => Family::Product,
        _ => Family::Other,
    }
}

/// The canonical operator a reader resolves `token` to (a realization spelling or an alias to
/// its operator), and the largest arity any reader gives it (`None`: a leaf). The converter's
/// own reading, [`Operators::declared_reading`], is one of the readers asked.
fn read_token<'a>(token: &'a str, ops: &'a Operators) -> (&'a str, Option<u8>) {
    let operator = ops
        .realization_to_operator
        .get(token)
        .map_or(token, String::as_str);
    let canonical = ops
        .operator_aliases
        .get(operator)
        .map_or(operator, String::as_str);
    let arity = [token, operator, canonical]
        .into_iter()
        .flat_map(|t| {
            [
                ops.syntax_arity(t),
                ops.declared_reading(t).map(|(_, arity)| arity),
            ]
        })
        .flatten()
        .max();
    (canonical, arity.filter(|&a| a > 0))
}

/// A defined function's shape: the explicit depth of its definition (arguments as leaves) and,
/// per argument, how many levels below the call it stands (its deepest `_k`'s depth in the
/// definition less one, at least 1: never shallower than written; an unused argument 1).
fn definition_shape(def: &crate::defined::DefinedFunction, ops: &Operators) -> (usize, Vec<usize>) {
    use crate::defined::BodyToken;
    let mut offsets = vec![1usize; usize::from(def.arity)];
    let mut owed: Vec<usize> = Vec::new();
    let mut deepest = 0usize;
    for t in &def.body {
        let level = owed.len() + 1;
        deepest = deepest.max(level);
        let arity = match t {
            BodyToken::Token(s) => read_token(s, ops).1.map_or(0, usize::from),
            BodyToken::Argument(k) => {
                if let Some(o) = offsets.get_mut(*k) {
                    *o = (*o).max(level.saturating_sub(1));
                }
                0
            }
        };
        if arity > 0 {
            owed.push(arity);
        } else {
            while let Some(top) = owed.last_mut() {
                *top -= 1;
                if *top > 0 {
                    break;
                }
                owed.pop();
            }
        }
    }
    (deepest, offsets)
}

/// How the pass reads one operator token: its family, the largest arity any reader gives it,
/// and, for a defined function, its shape ([`definition_shape`]).
#[derive(Debug)]
pub(crate) struct Reading {
    family: Family,
    arity: usize,
    shape: Option<(usize, Vec<usize>)>,
}

/// Every token any reader reads as an operator (a declared operator, a core token, a defined
/// function, `**`, an alias, a realization spelling), as the pass reads it; any other token is a
/// leaf. Built once per operator table, on its first pass, so the pass reads one entry a token.
#[derive(Debug, Default)]
pub(crate) struct NestingTable {
    readings: rustc_hash::FxHashMap<String, Reading>,
    /// [`calls_within_two_levels_per_character`], for this table.
    calls_within: bool,
}

/// THE LENGTH GATE'S DEFINED FUNCTIONS (`convert::TEXT_READ_WITHIN`, its link 4): does a call of
/// every defined function, written as infix text, add no more levels than its own characters
/// allow? The measure counts a call as its definition, so a call of `f` with leaf arguments is
/// as deep as `f`'s definition, where its tokens are 2 deep (1 for a function of no argument): it
/// adds the difference. Its name of `L` characters and its parentheses take `L + 2` characters
/// and are read as at most two tokens (an implicit `*` and the name), and the gate allows two
/// levels per character: so `2 + added <= 2 (L + 2)` (`2 (L + 1)` without parentheses). Every
/// defined function SimpliPy ships adds one level (`sec(x1)`, 2 tokens, is `inv cos x1`, 3 deep);
/// a table defining `f` as fifty nested `sin` does not hold, and there the gate reads every text.
pub(crate) fn calls_within_two_levels_per_character(ops: &Operators) -> bool {
    ops.nesting
        .get_or_init(|| NestingTable::build(ops))
        .calls_within
}

impl NestingTable {
    fn build(ops: &Operators) -> Self {
        let names = ops
            .arity
            .keys()
            .chain(ops.operator_arity_compat.keys())
            .chain(ops.operator_aliases.keys())
            .chain(ops.realization_to_operator.keys())
            .chain(ops.defined.keys())
            .map(String::as_str)
            .chain(
                crate::operators::CORE_SERIALIZATION_OPS
                    .iter()
                    .map(|(t, ..)| *t),
            );
        let mut table = rustc_hash::FxHashMap::default();
        for name in names {
            if table.contains_key(name) {
                continue;
            }
            let (canonical, arity) = read_token(name, ops);
            let Some(arity) = arity else {
                continue;
            };
            let shape = ops.defined.get(name).map(|def| definition_shape(def, ops));
            table.insert(
                name.to_string(),
                Reading {
                    family: family_of(canonical),
                    arity: usize::from(arity),
                    shape,
                },
            );
        }
        let calls_within = ops.defined.iter().all(|(name, def)| {
            let (deepest, _) = definition_shape(def, ops);
            let (as_tokens, parentheses) = if def.arity == 0 { (1, 0) } else { (2, 2) };
            let added = deepest.saturating_sub(as_tokens);
            2 + added <= 2 * (name.chars().count() + parentheses)
        });
        Self {
            readings: table,
            calls_within,
        }
    }
}

/// An open node of the pass: an operator still owed arguments, or a bag until its closer.
struct Frame<'a> {
    explicit: usize,
    collapsed: usize,
    family: Family,
    /// arguments still owed (`None`: a bag, open until its closer)
    owed: Option<usize>,
    /// the arguments read so far (a defined function's offsets are per argument)
    read: usize,
    /// a defined function's per-argument offsets: argument `k` stands `offsets[k]` levels
    /// below the call
    offsets: Option<&'a [usize]>,
}

/// The two nesting depths of a token sequence in any dialect (explicit or tagged prefix, mixed,
/// realization-spelled), in one pass, without recursion.
pub(crate) fn nesting_depths(tokens: &[String], ops: &Operators) -> Depths {
    let table = &ops
        .nesting
        .get_or_init(|| NestingTable::build(ops))
        .readings;
    let mut stack: Vec<Frame> = Vec::new();
    let (mut explicit, mut collapsed) = (0usize, 0usize);

    // One argument of the open operators is complete: count it, closing every operator it
    // completes (a bag stays open until its closer).
    fn complete(stack: &mut Vec<Frame>) {
        while let Some(top) = stack.last_mut() {
            let Some(owed) = top.owed.as_mut() else {
                return; // a bag: its closer ends it
            };
            *owed -= 1;
            top.read += 1;
            if *owed > 0 {
                return;
            }
            stack.pop();
        }
    }

    for token in tokens {
        let t = token.as_str();
        match t {
            "<sub>" | "<div>" => continue, // a section marker: no level
            "</add>" | "</mul>" | "</max>" | "</min>" => {
                if stack.last().is_some_and(|f| f.owed.is_none()) {
                    stack.pop();
                    complete(&mut stack);
                }
                continue;
            }
            _ => {}
        }
        let bag = matches!(t, "<add>" | "<mul>" | "<max>" | "<min>");
        let reading = if bag { None } else { table.get(t) };
        let family = match reading {
            Some(r) => r.family,
            None => family_of(t),
        };
        // this node's levels, from the innermost open node
        let (e, c) = match stack.last() {
            None => (1, 1),
            Some(parent) => {
                let below = parent
                    .offsets
                    .map_or(1, |o| o.get(parent.read).copied().unwrap_or(1));
                let joins =
                    parent.offsets.is_none() && family != Family::Other && family == parent.family;
                (
                    parent.explicit + below,
                    parent.collapsed + if joins { 0 } else { below },
                )
            }
        };
        explicit = explicit.max(e);
        collapsed = collapsed.max(c);
        if bag {
            stack.push(Frame {
                explicit: e,
                collapsed: c,
                family,
                owed: None,
                read: 0,
                offsets: None,
            });
            continue;
        }
        let Some(reading) = reading else {
            complete(&mut stack); // a leaf
            continue;
        };
        let offsets = reading.shape.as_ref().map(|(deepest, offsets)| {
            // the call reaches at least as deep as its definition's own deepest node
            explicit = explicit.max(e + deepest.saturating_sub(1));
            collapsed = collapsed.max(c + deepest.saturating_sub(1));
            offsets.as_slice()
        });
        stack.push(Frame {
            explicit: e,
            collapsed: c,
            family: if offsets.is_some() {
                Family::Other
            } else {
                family
            },
            owed: Some(reading.arity),
            read: 0,
            offsets,
        });
    }
    Depths {
        explicit,
        collapsed,
    }
}

/// The refusal of an expression nested deeper than a limit allows: one message naming each
/// measure over its limit, its value and the limit. `None` within both limits.
pub(crate) fn refusal(d: Depths) -> Option<String> {
    let mut over = Vec::new();
    if d.collapsed > MAX_COLLAPSED_DEPTH {
        over.push(format!(
            "its collapsed depth is {} and the limit is {MAX_COLLAPSED_DEPTH}",
            d.collapsed
        ));
    }
    if d.explicit > MAX_EXPLICIT_DEPTH {
        over.push(format!(
            "its explicit depth is {} and the limit is {MAX_EXPLICIT_DEPTH}",
            d.explicit
        ));
    }
    if over.is_empty() {
        return None;
    }
    Some(format!(
        "expression nested too deeply: {} (the explicit depth counts every operator as one \
         level; the collapsed depth counts a chain of + and - or of * and / as one level)",
        over.join(", and ")
    ))
}

/// [`refusal`] of `tokens`, measured with `ops`.
pub(crate) fn nesting_refusal(tokens: &[String], ops: &Operators) -> Option<String> {
    refusal(nesting_depths(tokens, ops))
}

/// The refusal of a rule set holding a side past a limit, its first such side named by the set
/// (`strict` or `permissive`), the rule's index in it (from 0, as the list is indexed) and the
/// side: `rules: the strict set's rule at index 12 (left side): expression nested too deeply:
/// ...`. The loader names the file the set was read from beside it. Compiling a rule walks each
/// side recursively, so a set is refused whole, before any of it compiles.
pub(crate) fn rule_set_refusal<'a>(
    set: &str,
    rules: impl IntoIterator<Item = (&'a [String], &'a [String])>,
    ops: &Operators,
) -> Option<String> {
    rules
        .into_iter()
        .enumerate()
        .find_map(|(index, (lhs, rhs))| {
            [("left", lhs), ("right", rhs)]
                .into_iter()
                .find_map(|(side, tokens)| {
                    nesting_refusal(tokens, ops).map(|r| {
                        format!("rules: the {set} set's rule at index {index} ({side} side): {r}")
                    })
                })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> crate::Engine {
        crate::Engine::from_strs(
            include_str!("../assets/engines/acj-4-llm_0.16/config.yaml"),
            "[]",
        )
        .unwrap()
    }

    fn depths(s: &str) -> (usize, usize) {
        let e = engine();
        let tokens: Vec<String> = s.split_whitespace().map(String::from).collect();
        let d = nesting_depths(&tokens, e.operators_ref());
        (d.explicit, d.collapsed)
    }

    #[test]
    fn leaves_and_unary_chains() {
        assert_eq!(depths("x1"), (1, 1));
        assert_eq!(depths("sin x1"), (2, 2));
        assert_eq!(depths("sin cos exp x1"), (4, 4));
        // `neg` is no member of a family: a chain of it is as deep collapsed as written
        assert_eq!(depths("neg neg neg x1"), (4, 4));
    }

    #[test]
    fn a_chain_of_one_family_is_one_level_collapsed() {
        assert_eq!(depths("+ + + x1 x2 x3 x4"), (4, 2));
        assert_eq!(depths("- x1 - x2 - x3 x4"), (4, 2));
        assert_eq!(depths("+ x1 - x2 + x3 x4"), (4, 2));
        assert_eq!(depths("* x1 / x2 * x3 x4"), (4, 2));
        // the families alternate: every level counts
        assert_eq!(depths("- x1 * x2 / x3 x4"), (4, 3));
        assert_eq!(depths("+ x1 * x2 + x3 * x4 x5"), (5, 5));
        // a unary operator between two members of a family breaks the chain
        assert_eq!(depths("sin + x1 + x2 sin x3"), (5, 4));
        assert_eq!(depths("+ x1 sin + x2 x3"), (4, 4));
    }

    #[test]
    fn a_tagged_bag_is_one_level() {
        assert_eq!(depths("<add> x1 x2 x3 </add>"), (2, 2));
        assert_eq!(depths("<add> x1 <sub> x2 x3 </add>"), (2, 2));
        assert_eq!(depths("<mul> x1 <add> x2 x3 </add> </mul>"), (3, 3));
        assert_eq!(depths("<mul> x1 sin <add> x2 x3 </add> </mul>"), (4, 4));
        // a bag of the family it stands in adds no level collapsed, explicit it does
        assert_eq!(depths("<add> x1 <add> x2 x3 </add> </add>"), (3, 2));
        assert_eq!(depths("<mul> x1 * x2 x3 <div> x4 </mul>"), (3, 2));
        assert_eq!(depths("+ x1 <add> x2 x3 </add>"), (3, 2));
        // the bag closes: what follows stands beside it
        assert_eq!(depths("+ <mul> x1 x2 </mul> sin x3"), (3, 3));
    }

    #[test]
    fn spellings_every_reader_reads_count_alike() {
        let e = engine();
        let ops = e.operators_ref();
        let sin = ops.operator_realizations.get("sin").unwrap().clone();
        let tokens = vec![sin.clone(), sin, "x1".to_string()];
        let d = nesting_depths(&tokens, ops);
        assert_eq!((d.explicit, d.collapsed), (3, 3));
        // `**`, Python's power, is a binary operator to the infix paths
        assert_eq!(depths("** x1 ** x2 x3"), (3, 3));
    }

    #[test]
    fn a_defined_function_counts_as_its_definition() {
        // sec(x) = inv(cos(x)): the argument stands two levels below the call
        assert_eq!(depths("sec x1"), (3, 3));
        assert_eq!(depths("sec sec x1"), (5, 5));
        // sqrt(x) = rootn(x, 2): as deep as written
        assert_eq!(depths("sqrt sqrt x1"), (3, 3));
        // logn(b, x) = log(x) / log(b): each argument two levels below the call, and no level
        // of the definition collapses with the sum around it
        assert_eq!(depths("logn x1 x2"), (3, 3));
        assert_eq!(depths("* x1 logn x2 x3"), (4, 4));
        // the count bounds the expanded expression the evaluators read
        let e = engine();
        let ops = e.operators_ref();
        for s in [
            "sec sec x1",
            "* x1 logn x2 + x3 sec x4",
            "cot acsc - x1 sqrt x2",
            "<add> x1 sec <mul> x2 x3 </mul> </add>",
        ] {
            let tokens: Vec<String> = s.split_whitespace().map(String::from).collect();
            let counted = nesting_depths(&tokens, ops);
            let expanded = nesting_depths(&crate::defined::expand_defined(&tokens, ops), ops);
            assert!(counted.explicit >= expanded.explicit, "{s}");
            assert!(counted.collapsed >= expanded.collapsed, "{s}");
        }
    }

    #[test]
    fn malformed_sequences_are_measured_not_refused() {
        assert_eq!(depths("+ x1"), (2, 2));
        assert_eq!(depths("</add> x1"), (1, 1));
        assert_eq!(depths("x1 x2"), (1, 1));
        assert_eq!(depths("<add> x1 + x2"), (3, 2));
        assert_eq!(depths(""), (0, 0));
    }

    /// The converter and the measure read one operator set (`Operators::declared_reading`):
    /// every token the converter reads as an operator, the measure reads at that arity or more.
    /// A `pow<N>` the table does not declare is a leaf to the measure and refused by the
    /// converter; the converter alone once read it as unary, and a chain of it overflowed the
    /// stack within the limits.
    #[test]
    fn the_converter_reads_no_operator_the_measure_does_not() {
        for e in [engine(), crate::legacy_sugar_engine()] {
            let ops = e.operators_ref();
            let table = &ops
                .nesting
                .get_or_init(|| NestingTable::build(ops))
                .readings;
            let mut tokens: Vec<String> = ops
                .operator_arity_compat
                .keys()
                .chain(ops.operator_aliases.keys())
                .chain(ops.realization_to_operator.keys())
                .chain(ops.defined.keys())
                .cloned()
                .collect();
            tokens.extend(
                crate::operators::CORE_SERIALIZATION_OPS
                    .iter()
                    .map(|(t, ..)| t.to_string()),
            );
            tokens.extend(
                [
                    "pow2",
                    "pow3",
                    "pow5",
                    "pow7",
                    "pow10",
                    "pow1_2",
                    "pow1_3",
                    "pow1_7",
                    "power",
                    "x1",
                    "<constant>",
                ]
                .map(String::from),
            );
            let mut operators = 0;
            for t in &tokens {
                let Some((_, arity)) = ops.declared_reading(t) else {
                    continue;
                };
                operators += 1;
                let measured = table.get(t.as_str()).map(|r| r.arity);
                assert!(
                    measured >= Some(usize::from(arity)),
                    "{t}: the converter reads arity {arity}, the measure {measured:?}"
                );
            }
            assert!(
                operators > 20,
                "the walk covers the operator table ({operators})"
            );
            // an undeclared `pow<N>`: a leaf to the measure, refused by the converter
            for undeclared in ["pow7", "pow1_7"] {
                assert!(ops.declared_reading(undeclared).is_none());
                let chain: Vec<String> = std::iter::repeat_n(undeclared.to_string(), 4000)
                    .chain(["x1".to_string()])
                    .collect();
                let d = nesting_depths(&chain, ops);
                assert_eq!((d.explicit, d.collapsed), (1, 1));
                let refused = crate::convert::convert_expression(&chain, ops).unwrap_err();
                assert!(
                    refused.contains(&format!("undeclared operator \"{undeclared}\"")),
                    "{refused}"
                );
            }
        }
    }

    #[test]
    fn the_refusal_names_each_measure_over_its_limit() {
        let within = Depths {
            explicit: MAX_EXPLICIT_DEPTH,
            collapsed: MAX_COLLAPSED_DEPTH,
        };
        assert_eq!(refusal(within), None);
        let collapsed = refusal(Depths {
            explicit: 300,
            collapsed: 201,
        })
        .unwrap();
        assert!(collapsed.contains("collapsed depth is 201 and the limit is 200"));
        assert!(!collapsed.contains("explicit depth is"));
        let explicit = refusal(Depths {
            explicit: 481,
            collapsed: 2,
        })
        .unwrap();
        assert!(explicit.contains("explicit depth is 481 and the limit is 480"));
        assert!(!explicit.contains("collapsed depth is"));
        let both = refusal(Depths {
            explicit: 600,
            collapsed: 250,
        })
        .unwrap();
        assert!(both.contains("collapsed depth is 250") && both.contains("explicit depth is 600"));
    }
}
