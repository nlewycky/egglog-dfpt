//! Phase 7: the target property `TargetSatisfied` decided from first-principles-
//! shaped inputs, with each `tc` carrying the regime tag that fixes its D5b clause
//! class. lambda is reduced from the e-ph vertices in the backend (a backend op);
//! egglog computes `tc` from the lambda HANDLE (so the coupling never enters egglog
//! as a float — D1b), gates the target on the backend's `tc > threshold` decision,
//! and reads the regime tag to mark a clause sound only on the Allen-Dynes path.

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::new_dfpt_egraph;
use std::sync::{Arc, Mutex};

#[test]
fn egglog_target_decided_and_clause_classed_by_regime() {
    let backend = Arc::new(Mutex::new(CpuBackend::new()));
    {
        let mut b = backend.lock().unwrap();
        // lambda = 1.2 from a vertex (|g|^2 = 1.0, weight 2/omega = 1.2): monotone
        // regime, and high enough that Allen-Dynes Tc clears the 40 K target.
        let g0 = b.scalar(1.0, 0.0).unwrap();
        let lambda = b.lambda_eph(&[(1.2, g0)]).unwrap();
        b.register_named("lambda", &lambda);
        // A Hermitian Eliashberg kernel for the conjectural (numerical) path. Its top
        // eigenvalue is DEGENERATE (diag(1.3, 1.3)), so it cannot be rigorously
        // isolated — the path stays conjectural (D-B: an *isolated* max would instead
        // be EliashbergEnclosed and sound).
        let kel = b.dense("Kel", 2, 2, &[1.3, 0.0, 0.0, 1.3]).unwrap();
        b.register_named("Kel", &kel);
    }

    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(
        None,
        r#"
        (function tc   () Obj :no-merge)
        (function elig () Obj :no-merge)
        (relation TargetSatisfied (Obj))
        (relation SoundClause (Obj))

        (set (tc)   (dfpt-allen-dynes-h (named "lambda") 0.1 500.0))
        (set (elig) (dfpt-eliashberg-eig (named "Kel")))

        ; target gated on the backend's tc>40 decision (the float compare is the
        ; backend's, D1b — never an egglog f64).
        (rule ((= t (tc)) (dfpt-tc-above? t 40.0)) ((TargetSatisfied t)))
        ; a clause is SOUND only if its tc came from a sound regime (Allen-Dynes
        ; monotone). The same rule on the Eliashberg result will not fire.
        (rule ((= t (tc))   (dfpt-tc-sound-regime? t)) ((SoundClause t)))
        (rule ((= e (elig)) (dfpt-tc-sound-regime? e)) ((SoundClause e)))
        (run 1)

        (check (TargetSatisfied (tc)))
        (check (SoundClause (tc)))
        "#,
    )
    .expect("Allen-Dynes path should satisfy the target and carry a sound clause");

    // The Eliashberg (numerical, non-monotone) result is the conjectural path: it
    // must NOT carry a sound clause.
    let elig_sound = eg.parse_and_run_program(None, "(check (SoundClause (elig)))");
    assert!(elig_sound.is_err(), "Eliashberg-derived value must not carry a sound clause");
}
