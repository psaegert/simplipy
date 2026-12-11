//! Where numbers land.

use super::*;

/// Permissive's one rounding lands on whichever of the two floats around the value prints
/// shorter: a value between 0.1 and the next float, nearer the next, lands on 0.1 (the
/// nearest, 0.10000000000000002, prints a digit more). A float's own shortest spelling never
/// moves.
#[test]
fn a_landed_literal_takes_the_shorter_of_its_two_floats() {
    let r = Rat::from_big(
        num_bigint::BigInt::from(28823037615171179u64),
        num_bigint::BigInt::from(288230376151711744u64),
    )
    .unwrap();
    assert_eq!(r.to_f64_nearest(), 0.10000000000000002);
    assert_eq!(lossy_literal(&r), Rat::parse_decimal("0.1"));
    assert_eq!(lossy_literal(&Rat::parse_decimal("0.1").unwrap()), None);
    assert_eq!(
        lossy_literal(&Rat::parse_decimal("0.10000000000000002").unwrap()),
        None
    );
}

/// Every number the input writes keeps its spelling; every pure number lands once on
/// one of the two doubles around its exact value; a landed number never lands again.
#[test]
fn a_pure_number_lands_once_a_written_one_keeps_its_spelling() {
    let d = |s: &str| Rat::parse_decimal(s).unwrap();
    // 1.000602477555869 + 6.23278492333406, exactly
    let sum = d("7.233387400889929");
    assert_eq!(lossy_computed(&sum), Some(d("7.23338740088993")));
    assert_eq!(
        lossy_coefficient_computed(&sum),
        Some(d("7.23338740088993"))
    );
    assert_eq!(lossy_literal(&sum), None);
    assert_eq!(lossy_coefficient(&sum), None);
    // a landed value never moves again
    assert_eq!(lossy_computed(&d("7.23338740088993")), None);
    // a value that is a float exactly has no other float around it
    assert_eq!(lossy_computed(&d("0.5")), None);
    // inside a call, a pure number (the exact result of arithmetic on written numbers) keeps its
    // exact value through the walk and lands at the answer; a written number keeps its spelling
    with_view(|view| {
        let _numbers = CallNumbers::open();
        let mut lossy = Cx::bare(view);
        lossy.mode = RuleMode::Permissive;
        let (a, b) = (d("1.000602477555869"), d("6.23278492333406"));
        record_written(&a);
        record_written(&b);
        record_pure(&[a, b], &sum);
        assert_eq!(standing(&sum), Standing::Pure);
        assert_eq!(lossy_literal(&sum), None);
        // and keeps it at the answer: the shorter double is reopened (no fixpoint; coming soon)
        let e = add(vec![x(view), Ex::Num(sum.clone())], &lossy);
        assert_eq!(land_answer_numbers(e.clone(), &lossy), e);
    });
    with_view(|view| {
        let _numbers = CallNumbers::open();
        let mut lossy = Cx::bare(view);
        lossy.mode = RuleMode::Permissive;
        record_written(&sum);
        let e = add(vec![x(view), Ex::Num(sum.clone())], &lossy);
        assert_eq!(land_answer_numbers(e.clone(), &lossy), e);
    });
    // a landed number never lands again; a number derived from it stands as any other
    with_view(|view| {
        let _numbers = CallNumbers::open();
        let mut lossy = Cx::bare(view);
        lossy.mode = RuleMode::Permissive;
        let inv = d("15.945108046060103").checked_inv().unwrap();
        let landed = land(inv, &lossy);
        assert_eq!(landed, d("0.06271515985412789"));
        assert_eq!(standing(&landed), Standing::Landed);
        assert_eq!(lossy_literal(&landed), None);
        // a number derived from it (its reciprocal too) lands by base's rule
        let back = landed.checked_inv().unwrap();
        assert_eq!(standing(&back), Standing::Other);
        assert!(lossy_literal(&back).is_some());
        let thrice = landed.checked_mul(&Rat::int(3)).unwrap();
        assert_eq!(standing(&thrice), Standing::Other);
        record_pure(&[landed.clone(), Rat::int(3)], &thrice);
        assert_eq!(standing(&thrice), Standing::Other);
    });
}

/// A quotient by a decimal lands as the reciprocal of a float around its reciprocal where that
/// prints shorter than both floats around itself (as strict's `x/c`); a decimal, however
/// long, lands on a float, and a landed reciprocal never moves again.
#[test]
fn a_quotient_by_a_decimal_coefficient_may_land_as_the_reciprocal_of_a_float() {
    let d = |t: &str| {
        let _exact = crate::ac::rat::number_domain(false);
        Rat::parse_decimal(t).unwrap()
    };
    // 1/(4*3.1415926535897*8.854e-12), the exact quotient
    let divisor = d("4")
        .checked_mul(&d("3.1415926535897"))
        .and_then(|x| x.checked_mul(&d("8.854e-12")))
        .unwrap();
    let r = divisor.checked_inv().unwrap();
    let landed = lossy_coefficient(&r).unwrap();
    assert_eq!(landed, d("1.112626454195328e-10").checked_inv().unwrap());
    assert_eq!(lossy_coefficient(&landed), None);
    // anywhere else (a sum's constant term, an argument) it lands on a float
    let elsewhere = lossy_literal(&r).unwrap();
    assert_eq!(
        Some(elsewhere.clone()),
        Rat::shortest_reading_as(elsewhere.to_f64_nearest())
    );
    // a long decimal is no quotient: it lands on a float
    let probe = d("0.0766541268471677307861497420516056347394916180597539647375669841");
    assert_eq!(lossy_coefficient(&probe), Some(d("0.07665412684716773")));
    // a product of decimals is none either
    let product = d("2.103167585911208")
        .checked_mul(&d("3.4284727269423514"))
        .unwrap();
    assert_eq!(lossy_coefficient(&product), Some(d("7.210652708485761")));
    // the reciprocal of an integer keeps the integer's exact spelling (c^2 stays c^2)
    let c2 = d("89875517873681764").checked_inv().unwrap();
    assert_eq!(lossy_coefficient(&c2), None);
}

/// Strict writes a number two literals make as the cheaper of its exact value and float64's
/// value of the operation, the exact one at an equal price.
#[test]
fn strict_writes_the_cheaper_of_the_exact_and_the_float64_number() {
    let d = |t: &str| Rat::parse_decimal(t).unwrap();
    with_view(|view| {
        // the simplify walk's context
        let mut cx = Cx::bare(view);
        cx.fold_f64 = true;
        let prod = |v: Vec<Rat>| literal_partition_product(v, false, &cx);
        let sum = |v: Vec<Rat>| literal_partition_sum(v, false, &cx);
        let a = d("0.30000000000000004");
        assert_eq!(prod(vec![a.clone(), a]), vec![d("0.09000000000000002")]);
        assert_eq!(
            prod(vec![d("0.7234567890123457"), d("1.3821548250604163")]),
            vec![d("0.9999292916561291")],
            "float64's product of the two doubles, not the double nearest the exact product"
        );
        assert_eq!(sum(vec![d("0.1"), d("0.2")]), vec![d("0.3")]);
        assert_eq!(prod(vec![d("0.1"), d("3")]), vec![d("0.3")]);
        // the partition is exact, and only its one combined number is rounded
        assert_eq!(
            prod(vec![Rat::new(1, 3).unwrap(), d("1e300"), d("1e-300")]),
            vec![Rat::new(1, 3).unwrap()]
        );
        // a fully numeric product stays exact: the part is valued whole
        let a = d("0.30000000000000004");
        assert_eq!(
            literal_partition_product(vec![a.clone(), a], true, &cx),
            vec![d("0.0900000000000000240000000000000016")]
        );
        // a conversion keeps the exact product
        let bare = Cx::bare(view);
        let a = d("0.30000000000000004");
        assert_eq!(
            literal_partition_product(vec![a.clone(), a], false, &bare),
            vec![d("0.0900000000000000240000000000000016")]
        );
        let mut p = Cx::bare(view);
        p.mode = RuleMode::Permissive;
        let a = d("0.30000000000000004");
        assert_eq!(
            literal_partition_product(vec![a.clone(), a], false, &p),
            vec![d("0.0900000000000000240000000000000016")],
            "permissive rounds where the number lands (`land`)"
        );
    });
    // no float64 value replaces an exact one past the range of the normal doubles
    let third = Rat::new(1, 3).unwrap();
    assert_eq!(strict_number(third.clone(), f64::INFINITY), third);
    assert_eq!(strict_number(third.clone(), 0.0), third);
    assert_eq!(strict_number(third.clone(), 1e-310), third);
    // an integer stays exact
    let big = Rat::int(12157665459056928801);
    assert_eq!(strict_number(big.clone(), 1.2157665459056929e19), big);
    // a written literal of more digits than its double needs, in the simplify walk
    with_view(|view| {
        let mut cx = Cx::bare(view);
        cx.fold_f64 = true;
        assert_eq!(
            strict_literal(d("0.1234567890123456789"), &cx),
            d("0.12345678901234568")
        );
        assert_eq!(
            strict_literal(d("0.1234567890123456789"), &Cx::bare(view)),
            d("0.1234567890123456789"),
            "a conversion keeps the literal as written"
        );
        assert_eq!(strict_literal(d("0.1"), &cx), d("0.1"));
        let mut p = Cx::bare(view);
        p.mode = RuleMode::Permissive;
        assert_eq!(
            strict_literal(d("0.1234567890123456789"), &p),
            d("0.1234567890123456789"),
            "permissive rounds where a literal lands (`land`)"
        );
    });
}

/// The shortest decimal reads back as the float.
#[test]
fn the_shortest_decimal_reads_back_as_its_double() {
    for y in [
        0.1,
        1.0 / 3.0,
        std::f64::consts::PI,
        1e-300,
        5e-324,
        f64::MAX,
        -0.75,
        1e22,
        0.45445993041202365,
    ] {
        let d = Rat::shortest_reading_as(y).unwrap();
        assert_eq!(d.to_f64_nearest(), y, "{y:?}");
    }
    assert_eq!(Rat::shortest_reading_as(f64::INFINITY), None);
}

/// ONE READING of a number strict writes. The double the engine builds a number's
/// operations with, lands it at and reads a built part's number at (`strict_spelled_reading`) is
/// the deployed evaluator's value of the spelling the serializer prints the number in as a
/// product's coefficient, the tokens the judge and verify-mine read (`convert::to_prefix`): a
/// decimal and a fraction `p/q` one token at its nearest double, the reciprocal codeword `1/c` the
/// divisor `x/c`, float64's quotient. Alone a number is one token, read at its nearest double
/// (`strict_literal`): a quotient of two literals the input writes alone is the one exact number
/// its token denotes, and a number a fold builds is float64's double or its exact value, one
/// token at its nearest double.
#[test]
fn the_reading_of_a_number_is_the_evaluators_reading_of_its_printed_spelling() {
    let d = |s: &str| Rat::parse_decimal(s).unwrap();
    with_view(|view| {
        let cx = Cx::bare(view);
        let mut walk = Cx::bare(view);
        walk.fold_f64 = true;
        // the evaluator's value of `e` printed, at x0 = 1
        let value = |e: &Ex| -> Option<f64> {
            let tokens: Vec<String> = crate::ac::convert::to_prefix(e, &cx)
                .iter()
                .map(|t| view.resolve_owned(*t))
                .collect();
            fn node(tokens: &[String], at: &mut usize) -> Option<f64> {
                let t = tokens.get(*at)?;
                *at += 1;
                match crate::operators::core_arity(t) {
                    Some(n) if n <= 2 => {
                        let mut args = [0.0f64; 2];
                        for a in args.iter_mut().take(usize::from(n)) {
                            *a = node(tokens, at)?;
                        }
                        crate::numeric::apply_op(t, &args[..usize::from(n)])
                    }
                    Some(_) => None,
                    None if t == "x0" => Some(1.0),
                    None => crate::numeric::leaf_value(t),
                }
            }
            let mut at = 0;
            let v = node(&tokens, &mut at)?;
            (at == tokens.len()).then_some(v)
        };
        let printed = |r: &Rat| {
            value(&Ex::Mul(vec![
                Ex::Num(r.clone()),
                Ex::Leaf(view.intern("x0")),
            ]))
        };
        let numbers = [
            d("0.1"),
            d("4.068682089059823"),
            d("-2.010813809437"),
            d("0.1234567890123456789"),
            d("5.43660095608037").checked_inv().unwrap(),
            d("-0.6161904304948905").checked_inv().unwrap(),
            d("3.7").checked_inv().unwrap(),
            Rat::new(4021627618874000, 1232380860989781).unwrap(),
            Rat::new(1, 3).unwrap(),
            Rat::new(-22, 7).unwrap(),
        ];
        for r in numbers {
            assert_eq!(
                strict_spelled_reading(&r).map(f64::to_bits),
                printed(&r).map(f64::to_bits),
                "{r:?}"
            );
            // alone: one token at its nearest double; a number no quotient of literals spells
            // lands as float64's double or its exact value, at the exact value's nearest double,
            // and reads back as itself
            assert_eq!(
                value(&Ex::Num(r.clone())),
                Some(r.to_f64_nearest()),
                "{r:?}"
            );
            let landed = strict_literal(r.clone(), &walk);
            let reading = if strict_number(r.clone(), strict_reading(&r)) == r {
                r.to_f64_nearest()
            } else {
                strict_reading(&r)
            };
            assert_eq!(
                value(&Ex::Num(landed.clone())).map(f64::to_bits),
                Some(reading.to_bits()),
                "{r:?} lands as {landed:?}"
            );
            assert_eq!(
                strict_number(landed.clone(), landed.to_f64_nearest()),
                landed,
                "{r:?} lands as {landed:?}"
            );
        }
        // float64's 1/5.43660095608037 is not the exact reciprocal's nearest double: among other
        // members the reading is float64's, as the printed divisor `x/5.43660095608037` is; alone
        // the exact value is its one token `1/5.43660095608037`, the cheapest spelling of itself
        let inv = d("5.43660095608037").checked_inv().unwrap();
        assert_eq!(strict_spelled_reading(&inv), Some(1.0 / 5.43660095608037));
        assert_ne!(strict_spelled_reading(&inv), Some(inv.to_f64_nearest()));
        assert_eq!(strict_literal(inv.clone(), &walk), inv);
        // a fold's 1/32.21378754356854 alone is its exact value, cheaper than float64's
        // 0.031042608654679886: one token, read at 0.03104260865467989, whose decimal is the
        // cheaper spelling
        let inv = d("32.21378754356854").checked_inv().unwrap();
        assert_eq!(strict_literal(inv.clone(), &walk), d("0.03104260865467989"));
        // a quotient of two literals alone is the one exact number its token denotes: the input
        // `/ 1.5 3.7` reads at float64's quotient 0.4054054054054054 among other members, the
        // double beside 15/37's nearest (0.40540540540540543), and alone it is the one token
        let _numbers = CallNumbers::open();
        let r = Rat::new(15, 37).unwrap();
        record_written_reading(&r, 1.5 / 3.7);
        assert_eq!(strict_reading(&r), 1.5 / 3.7);
        assert_ne!(r.to_f64_nearest(), 1.5 / 3.7);
        assert_eq!(strict_literal(r.clone(), &walk), r);
        // so is the reciprocal `1/3.7` (10/37) the input writes as `/ 1 3.7`: the one token,
        // read at 0.2702702702702703, where float64's quotient is 0.27027027027027023
        let r = Rat::new(10, 37).unwrap();
        record_written_reading(&r, 1.0 / 3.7);
        assert_eq!(strict_reading(&r), 1.0 / 3.7);
        assert_ne!(r.to_f64_nearest(), 1.0 / 3.7);
        assert_eq!(strict_literal(r.clone(), &walk), r);
        // and the input's `/ 1 32.21378754356854` is the one exact number, written as its double's
        // decimal, 0.03104260865467989, the cheaper
        let inv = d("32.21378754356854").checked_inv().unwrap();
        record_written_reading(&inv, 1.0 / 32.21378754356854);
        assert_eq!(strict_literal(inv.clone(), &walk), d("0.03104260865467989"));
    });
}

/// THE EXACT NUMBERS: an integer or a small fraction, or an integer of at most 10^6 in magnitude
/// times a power of ten; every other number is arbitrary.
#[test]
fn an_exact_number_is_a_small_fraction_or_a_short_decimal() {
    let d = |s: &str| Rat::parse_decimal(s).unwrap();
    for s in [
        "2",
        "-1",
        "0.5",
        "1.7",
        "0.1",
        "1000000",
        "0.001",
        "0.0001",
        "2.0e-7",
        "6.0e-7",
        "3.71649",
        "-3.71649",
        "6e23",
        "999999e-300",
        "1e300",
    ] {
        assert!(exact_constant(&d(s)), "{s}");
    }
    assert!(exact_constant(&Rat::new(4, 3).unwrap()));
    assert!(exact_constant(&Rat::new(1, 512).unwrap()));
    for s in [
        "1000001",
        "149896229",
        "6.62607015e-34",
        "0.638550856814101",
        "4472.13595499958",
        "56470453368.651",
        "5.31251268768e-11",
        "1000001e-9",
    ] {
        assert!(!exact_constant(&d(s)), "{s}");
    }
    // a denominator past 1000 with a prime other than 2 and 5, and one of 2s alone whose decimal
    // runs past six digits (1/1024 is 0.0009765625)
    assert!(!exact_constant(&Rat::new(1, 3000).unwrap()));
    assert!(!exact_constant(&Rat::new(1, 1024).unwrap()));
}
