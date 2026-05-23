//! Phase 9: incremental parameter sweeps (D6). Each sweep re-runs the pipeline in
//! a FRESH egglog context (a new EGraph) against a SHARED backend — incrementality
//! is entirely the content-addressed cache: unchanged sub-objects re-hash to the
//! same id and hit cache; only the affected subgraph recomputes. Two regimes:
//! a symmetry-preserving change (one representative re-solves) and a symmetry-
//! breaking change (an orbit splits → a new representative is solved fresh, the
//! base reps reused, and no stale Phase-4 equality leaks across the context).

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::{new_dfpt_egraph, BackendRef, EHandle};
use std::sync::{Arc, Mutex};

/// Register a small Hermitian (symmetric) `H` leaf, its diagonal shifted by `p`.
/// A different `p` is a different physical object → it must carry a distinct label
/// (D1: identity is the label, not the data).
fn register_h(backend: &BackendRef, label: &str, p: f64) {
    let mut b = backend.lock().unwrap();
    let h = b
        .dense(label, 3, 3, &[1.0 + p, 0.2, 0.0, 0.2, 0.5, 0.1, 0.0, 0.1, 0.8])
        .unwrap();
    b.register_named(label, &h);
}

fn eig_calls(backend: &BackendRef) -> usize {
    backend.lock().unwrap().kernel_calls("eig_state")
}

/// Solve `eig_state` at each labelled representative inside a fresh egglog context.
fn solve_reps_fresh(backend: &BackendRef, labels: &[&str]) {
    let mut eg = new_dfpt_egraph(backend.clone());
    let mut prog = String::new();
    for (i, label) in labels.iter().enumerate() {
        prog.push_str(&format!("(function psi{i} () Obj :no-merge)\n"));
        prog.push_str(&format!("(set (psi{i}) (dfpt-eig-state (named \"{label}\") 0))\n"));
    }
    eg.parse_and_run_program(None, &prog).unwrap();
}

#[test]
fn symmetry_preserving_sweep_resolves_only_the_changed_representative() {
    let backend: BackendRef = Arc::new(Mutex::new(CpuBackend::new()));
    register_h(&backend, "H0", 0.0);
    register_h(&backend, "H1_v0", 0.3);
    register_h(&backend, "H2", 0.6);

    // Context 1: solve all three representatives.
    solve_reps_fresh(&backend, &["H0", "H1_v0", "H2"]);
    let c1 = eig_calls(&backend);
    assert_eq!(c1, 3, "first sweep solves every representative");
    let hits1 = backend.lock().unwrap().cache_hits();

    // Symmetry-preserving sweep: only representative 1's parameter changes (a new
    // physical object → new label). H0 and H2 are unchanged. Fresh egglog context.
    register_h(&backend, "H1_v1", 0.35);
    solve_reps_fresh(&backend, &["H0", "H1_v1", "H2"]);

    let c2 = eig_calls(&backend);
    assert_eq!(c2 - c1, 1, "only the changed representative re-solves");
    let hits2 = backend.lock().unwrap().cache_hits();
    assert!(hits2 > hits1, "the two unchanged representatives must hit cache");
}

#[test]
fn symmetry_breaking_sweep_solves_new_rep_reuses_base_no_stale_equality() {
    let backend: BackendRef = Arc::new(Mutex::new(CpuBackend::new()));
    register_h(&backend, "Hk0", 0.0);
    register_h(&backend, "Hk1", 0.3);
    register_h(&backend, "Hk2", 0.6);

    // Symmetric context: orbit {1,3} is merged → solve reps {0,1,2}; point 3 is
    // DERIVED from rep 1 by the group action (apply-seitz), not solved.
    let p3_symmetric = {
        let mut eg = new_dfpt_egraph(backend.clone());
        eg.parse_and_run_program(
            None,
            r#"
            (function p0 () Obj :no-merge) (function p1 () Obj :no-merge)
            (function p2 () Obj :no-merge) (function p3 () Obj :no-merge)
            (set (p0) (dfpt-eig-state (named "Hk0") 0))
            (set (p1) (dfpt-eig-state (named "Hk1") 0))
            (set (p2) (dfpt-eig-state (named "Hk2") 0))
            (set (p3) (dfpt-apply-seitz (p1) -1 0.5 -1.5707963267948966 0 0))
            "#,
        )
        .unwrap();
        let v = eg.lookup_function("p3", &[]).unwrap();
        eg.value_to_base::<EHandle>(v).id
    };
    let c_sym = eig_calls(&backend);
    assert_eq!(c_sym, 3, "symmetric mesh solves only the 3 representatives");

    // Symmetry-breaking change: a localized perturbation makes point 3 a distinct
    // object (the orbit splits). A FRESH context has no memory of `p3 = sym(p1)`,
    // so it SOLVES the new representative; H0/H1/H2 are parameter-independent and
    // reused via the shared cache.
    register_h(&backend, "Hk3_broken", 0.9);
    let p3_broken = {
        let mut eg = new_dfpt_egraph(backend.clone());
        eg.parse_and_run_program(
            None,
            r#"
            (function p0 () Obj :no-merge) (function p1 () Obj :no-merge)
            (function p2 () Obj :no-merge) (function p3 () Obj :no-merge)
            (set (p0) (dfpt-eig-state (named "Hk0") 0))
            (set (p1) (dfpt-eig-state (named "Hk1") 0))
            (set (p2) (dfpt-eig-state (named "Hk2") 0))
            (set (p3) (dfpt-eig-state (named "Hk3_broken") 0))
            "#,
        )
        .unwrap();
        let v = eg.lookup_function("p3", &[]).unwrap();
        eg.value_to_base::<EHandle>(v).id
    };

    let c_broken = eig_calls(&backend);
    assert_eq!(c_broken - c_sym, 1, "only the newly-distinct representative is solved; base reps reused");

    // No stale equality: the broken-context point 3 is the fresh eigensolve of the
    // perturbed H, NOT the carried-over symmetry derivation.
    assert_ne!(p3_broken, p3_symmetric, "the split orbit must not reuse the symmetric partner");
    let direct = {
        let mut b = backend.lock().unwrap();
        let h = b.named("Hk3_broken").unwrap();
        b.eig_state(&h, 0).unwrap().0.id()
    };
    assert_eq!(p3_broken, direct, "the new representative is solved from its own Hamiltonian");
}
