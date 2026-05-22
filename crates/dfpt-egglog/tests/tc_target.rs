use dfpt_backend::CpuBackend;
use dfpt_egglog::new_dfpt_egraph;
use std::sync::{Arc, Mutex};

// The CDCL(T) target predicate: `TargetSatisfied` is gated on the backend's
// `tc-above` decision (D1b — the comparison is the backend's, not an egglog
// f64). Strong coupling (lambda=1.5) clears Tc>40; weak coupling (lambda=0.4)
// does not — the predicate flips at the threshold.
#[test]
fn egglog_tc_target_flips_at_threshold() {
    let backend = Arc::new(Mutex::new(CpuBackend::new()));
    let mut eg = new_dfpt_egraph(backend);

    eg.parse_and_run_program(
        None,
        r#"
        (function tc-strong () Obj :no-merge)
        (function tc-weak () Obj :no-merge)
        (relation TargetSatisfied (Obj))
        (set (tc-strong) (dfpt-allen-dynes 1.5 0.1 500.0))
        (set (tc-weak)   (dfpt-allen-dynes 0.4 0.1 500.0))
        (rule ((= t (tc-strong)) (dfpt-tc-above? t 40.0)) ((TargetSatisfied t)))
        (rule ((= t (tc-weak))   (dfpt-tc-above? t 40.0)) ((TargetSatisfied t)))
        (run 1)
        (check (TargetSatisfied (tc-strong)))
        "#,
    )
    .expect("strong coupling should satisfy the Tc>40 target");

    // Weak coupling must NOT satisfy the target.
    let weak = eg.parse_and_run_program(None, "(check (TargetSatisfied (tc-weak)))");
    assert!(weak.is_err(), "weak coupling must not satisfy Tc>40");
}
