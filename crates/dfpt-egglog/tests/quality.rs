//! D-E E2: the quality relation as egglog rules — the *symbolic* layer that decides
//! reuse vs. solve over a multi-dimensional `Quality { cutoff, kmesh, tol }`.
//!
//! A cached row `(ac, ak, at)` serves a demand `(c, k, t)` iff it is finer-or-equal
//! on EVERY knob (the product partial order): `Served`. It serves *directly* if the
//! cutoff matches, or *by projection* if the cutoff is strictly higher. There is no
//! rule that combines two cached rows, so two incomparable results never merge to
//! fake a finer one — the phantom-quality guard (plan §6) falls out of the partial
//! order, it is not extra logic.

use egglog::EGraph;

const RULES: &str = r#"
(relation cached (i64 i64 i64 i64))   ; sem, cutoff, kmesh, tol  -- a stored quality
(relation demand (i64 i64 i64 i64))   ; sem, cutoff, kmesh, tol  -- a requested quality
(relation Served        (i64 i64 i64 i64))
(relation ServedDirect  (i64 i64 i64 i64))
(relation ServedProject (i64 i64 i64 i64))
; finer-or-equal on every knob -> servable
(rule ((demand sem c k t) (cached sem ac ak at) (>= ac c) (>= ak k) (>= at t))
      ((Served sem c k t)))
; cutoff matches exactly -> direct reuse
(rule ((demand sem c k t) (cached sem ac ak at) (= ac c) (>= ak k) (>= at t))
      ((ServedDirect sem c k t)))
; cutoff strictly higher -> serve via the projection morphism
(rule ((demand sem c k t) (cached sem ac ak at) (> ac c) (>= ak k) (>= at t))
      ((ServedProject sem c k t)))
"#;

#[test]
fn phantom_quality_guard_in_egglog() {
    let mut eg = EGraph::default();
    eg.parse_and_run_program(None, RULES).unwrap();
    eg.parse_and_run_program(
        None,
        r#"
        (cached 0 80 4 6)   ; A: fine cutoff, coarse k-mesh
        (cached 0 60 8 6)   ; B: coarse cutoff, fine k-mesh   (A, B incomparable)
        (demand 0 60 4 6)   ; the MEET, below both
        (demand 0 80 8 6)   ; the JOIN, above both
        (run 5)
        (check (Served 0 60 4 6))         ; meet is servable
        (check (ServedProject 0 60 4 6))  ; A serves it by projection (cutoff 80>60)
        (check (ServedDirect 0 60 4 6))   ; B serves it directly (cutoff 60=60)
        "#,
    )
    .expect("the meet must be servable — directly by B and by projection from A");

    // The JOIN sits above both incomparable rows; neither is finer-or-equal on every
    // knob (A lacks k-mesh, B lacks cutoff), so it is NOT served. The guard forbids
    // synthesizing it by merging A's cutoff-adequacy with B's k-mesh-adequacy.
    assert!(
        eg.parse_and_run_program(None, "(check (Served 0 80 8 6))").is_err(),
        "phantom-quality guard: the join must NOT be served by merging incomparable rows"
    );
}

fn served(eg: &mut EGraph, sem: i64, c: i64, k: i64, t: i64) -> bool {
    eg.parse_and_run_program(None, &format!("(demand {sem} {c} {k} {t})\n(run 5)")).unwrap();
    eg.parse_and_run_program(None, &format!("(check (Served {sem} {c} {k} {t}))")).is_ok()
}

#[test]
fn serve_decision_drives_exactly_one_solve_for_the_join() {
    // The D6 loop: egglog decides whether a demand is already served; the host only
    // issues a solve on a miss (and appends the new row, append-only).
    let mut eg = EGraph::default();
    eg.parse_and_run_program(None, RULES).unwrap();
    let mut solves = 0;
    let demand = |eg: &mut EGraph, solves: &mut i32, c, k, t| {
        if !served(eg, 0, c, k, t) {
            *solves += 1;
            eg.parse_and_run_program(None, &format!("(cached 0 {c} {k} {t})\n(run 5)")).unwrap();
        }
    };

    demand(&mut eg, &mut solves, 80, 4, 6); // A: fresh
    demand(&mut eg, &mut solves, 60, 8, 6); // B: fresh, incomparable to A
    assert_eq!(solves, 2);

    demand(&mut eg, &mut solves, 60, 4, 6); // the meet: served by A (project) / B (direct)
    assert_eq!(solves, 2, "the meet must reuse, not solve");

    demand(&mut eg, &mut solves, 80, 8, 6); // the join: phantom guard -> one fresh solve
    assert_eq!(solves, 3, "the join must raise exactly one solve, not reuse a phantom");
}
