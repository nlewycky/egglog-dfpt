//! D1b value-isolation guards: backend scalars never drive egglog equality.
//! - the scalar back-door lint rejects rules that read a backend scalar;
//! - a scalar-derived decision moves only a relation fact, never object identity;
//! - identical sub-expressions are content-addressed to one kernel call (CSE).

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::{lint_no_scalar_backdoor, new_dfpt_egraph, EHandle};
use std::sync::{Arc, Mutex};

#[test]
fn lint_rejects_value_of_in_rule_body() {
    // Matching on the backend scalar `dfpt-value-of` inside a rule is the D1b
    // back-door (a non-transitive, GPU-noisy float entering the query). Reject it.
    let bad = r#"
        (function tc () Obj :no-merge)
        (relation Big (Obj))
        (rule ((= t (tc)) (> (dfpt-value-of t) 40.0)) ((Big t)))
    "#;
    let err = lint_no_scalar_backdoor(bad).unwrap_err();
    assert!(
        err.iter().any(|(_, p)| p == "dfpt-value-of"),
        "lint must flag dfpt-value-of in a rule, got {err:?}"
    );
}

#[test]
fn lint_rejects_value_of_in_rule_head() {
    // The back-door is just as unsound in an action (it could feed a `union`).
    let bad = r#"
        (function tc () Obj :no-merge)
        (function leak () Obj :no-merge)
        (rule ((= t (tc))) ((set (leak) (dfpt-value-of t))))
    "#;
    assert!(lint_no_scalar_backdoor(bad).is_err());
}

#[test]
fn lint_allows_value_of_in_toplevel_action() {
    // Top-level use (tests / explanations) is fine: no rule, so it never enters
    // egglog's equality relation. `value_of` is exactly for this.
    let ok = r#"
        (function tc () Obj :no-merge)
        (set (tc) (dfpt-allen-dynes 1.5 0.1 500.0))
        (extract (dfpt-value-of (tc)))
    "#;
    assert!(lint_no_scalar_backdoor(ok).is_ok(), "{:?}", lint_no_scalar_backdoor(ok));
}

#[test]
fn lint_passes_predicate_fact_path() {
    // The proper path: gate on the backend-decided predicate fact, not the scalar.
    let good = r#"
        (function tc () Obj :no-merge)
        (relation TargetSatisfied (Obj))
        (set (tc) (dfpt-allen-dynes 1.5 0.1 500.0))
        (rule ((= t (tc)) (dfpt-tc-above? t 40.0)) ((TargetSatisfied t)))
    "#;
    assert!(lint_no_scalar_backdoor(good).is_ok(), "{:?}", lint_no_scalar_backdoor(good));
}

// D1b: a scalar-derived predicate gates only a *relation*; it must never change
// the identity (e-class) of any object. Hold one material fixed and flip the
// decision by moving the threshold across its Tc — the handle id is invariant,
// only the gated relation membership changes. (Standing in for the plan's
// noisy-scalar test: the observable is identical — a decision flips at a boundary
// while the union-find / identities stay byte-equal.)
#[test]
fn scalar_decision_does_not_perturb_identity() {
    let run = |thresh: f64| -> (u64, bool) {
        let backend = Arc::new(Mutex::new(CpuBackend::new()));
        let mut eg = new_dfpt_egraph(backend.clone());
        let src = format!(
            r#"
            (function tc () Obj :no-merge)
            (relation TargetSatisfied (Obj))
            (set (tc) (dfpt-allen-dynes 1.0 0.1 500.0))
            (rule ((= t (tc)) (dfpt-tc-above? t {thresh:?})) ((TargetSatisfied t)))
            (run 1)
            "#
        );
        eg.parse_and_run_program(None, &src).unwrap();
        let v = eg.lookup_function("tc", &[]).expect("tc set");
        let id = eg.value_to_base::<EHandle>(v).id;
        let fired = eg
            .parse_and_run_program(None, "(check (TargetSatisfied (tc)))")
            .is_ok();
        (id, fired)
    };

    let (id_lo, fired_lo) = run(1.0); // threshold below Tc(~34.8) -> fires
    let (id_hi, fired_hi) = run(1e9); // threshold above any Tc     -> does not fire

    assert_eq!(id_lo, id_hi, "object identity must not depend on the scalar decision");
    assert!(fired_lo && !fired_hi, "only the gated relation may change (lo={fired_lo}, hi={fired_hi})");
}

// Phase-1 exit criterion, through the egglog path: the same sub-expression
// referenced twice is content-addressed to a single kernel call, and both
// references resolve to the same handle (CSE / D1 memoization).
#[test]
fn egglog_cse_runs_kernel_once() {
    let backend = Arc::new(Mutex::new(CpuBackend::new()));
    {
        let mut b = backend.lock().unwrap();
        let a = b.dense("A", 2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let bb = b.dense("B", 2, 2, &[5.0, 6.0, 7.0, 8.0]).unwrap();
        b.register_named("A", &a);
        b.register_named("B", &bb);
    }

    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(
        None,
        r#"
        (function p () Obj :no-merge)
        (function q () Obj :no-merge)
        (set (p) (dfpt-matmul (named "A") (named "B")))
        (set (q) (dfpt-matmul (named "A") (named "B")))
        "#,
    )
    .unwrap();

    let pid = eg.value_to_base::<EHandle>(eg.lookup_function("p", &[]).unwrap()).id;
    let qid = eg.value_to_base::<EHandle>(eg.lookup_function("q", &[]).unwrap()).id;
    assert_eq!(pid, qid, "same expression must produce the same handle");

    let b = backend.lock().unwrap();
    assert_eq!(b.kernel_calls("matmul"), 1, "shared matmul must run exactly once");
}
