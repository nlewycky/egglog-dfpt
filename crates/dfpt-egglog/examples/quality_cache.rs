//! D-E: the quality cache as the screen-then-verify substrate. egglog decides, over a
//! multi-dimensional `Quality { cutoff, kmesh, tol }`, whether a demand is already
//! served by a cached result — directly, or via the cutoff projection morphism — or
//! needs a fresh solve. The directed per-knob order means a cheap coarse screen prunes
//! later coarse demands, while the phantom-quality guard refuses to fake a result at
//! the join of two incomparable cached qualities.
//!
//! Run: cargo run -p dfpt-egglog --example quality_cache

use egglog::EGraph;

const RULES: &str = r#"
(relation cached (i64 i64 i64 i64))
(relation demand (i64 i64 i64 i64))
(relation Served        (i64 i64 i64 i64))
(relation ServedDirect  (i64 i64 i64 i64))
(relation ServedProject (i64 i64 i64 i64))
(rule ((demand sem c k t) (cached sem ac ak at) (>= ac c) (>= ak k) (>= at t)) ((Served sem c k t)))
(rule ((demand sem c k t) (cached sem ac ak at) (= ac c) (>= ak k) (>= at t)) ((ServedDirect sem c k t)))
(rule ((demand sem c k t) (cached sem ac ak at) (> ac c) (>= ak k) (>= at t)) ((ServedProject sem c k t)))
"#;

fn has(eg: &mut EGraph, fact: &str) -> bool {
    eg.parse_and_run_program(None, &format!("(check {fact})")).is_ok()
}

fn main() {
    let mut eg = EGraph::default();
    eg.parse_and_run_program(None, RULES).unwrap();
    println!("Quality cache: demand (cutoff, kmesh, tol); reuse if a cached row serves.\n");
    println!("{:<22} {:<10} {}", "demand (c,k,t)", "outcome", "why");
    println!("{}", "-".repeat(74));

    let mut solves = 0;
    // (label, c, k, t)
    let demands = [
        ("coarse screen", 60, 4, 6),
        ("repeat screen", 60, 4, 6),
        ("looser tol", 60, 4, 5),
        ("finer cutoff", 80, 4, 6),
        ("lower cutoff", 60, 4, 6),
        ("finer k-mesh (incomp.)", 60, 8, 6),
        ("the join (phantom)", 80, 8, 6),
    ];
    for (label, c, k, t) in demands {
        eg.parse_and_run_program(None, &format!("(demand 0 {c} {k} {t})\n(run 5)")).unwrap();
        let outcome;
        let why;
        if has(&mut eg, &format!("(ServedDirect 0 {c} {k} {t})")) {
            outcome = "REUSE";
            why = "a cached row matches the cutoff and is finer-or-equal elsewhere";
        } else if has(&mut eg, &format!("(ServedProject 0 {c} {k} {t})")) {
            outcome = "PROJECT";
            why = "a higher-cutoff row serves via the projection morphism";
        } else {
            solves += 1;
            eg.parse_and_run_program(None, &format!("(cached 0 {c} {k} {t})\n(run 5)")).unwrap();
            outcome = "SOLVE";
            why = "no cached row is finer-or-equal on every knob";
        }
        println!("{label:<22} {outcome:<10} {why}");
    }
    println!("{}", "-".repeat(74));
    println!("\n{solves} solves for 7 demands. The repeat/looser/lower-cutoff demands were");
    println!("served from cache; the JOIN (80,8,6) of the two incomparable rows (80,4,6)");
    println!("and (60,8,6) was NOT faked by merging them — the phantom-quality guard.");
}
