use dfpt_backend::{Backend, CpuBackend, ScfOpts};

// Ground-state SCF toy (plan.md Phase 2): n = f(v), v = v_ext + U n, f(v) = a v.
// Closed form n* = a v_ext / (1 - aU), converges for |aU| < 1.
fn scalar_scf(b: &mut CpuBackend, a: f64, u: f64, vext: f64, opts: ScfOpts) -> (f64, bool, i64) {
    let ah = b.dense("a", 1, 1, &[a]).unwrap();
    let uh = b.dense("U", 1, 1, &[u]).unwrap();
    let vh = b.dense("vext", 1, 1, &[vext]).unwrap();
    let (x, rep) = b.solve_linear_scf(&ah, &uh, &vh, opts).unwrap();
    (b.value_of(&x).real, rep.converged(), rep.iterations)
}

#[test]
fn scalar_fixed_point_matches_closed_form() {
    let mut b = CpuBackend::new();
    let (a, u, vext) = (0.5, 0.8, 2.0); // aU = 0.4 < 1 => converges
    let n_star = a * vext / (1.0 - a * u);
    let (got, conv, iters) = scalar_scf(&mut b, a, u, vext, ScfOpts::default());
    assert!(conv, "should converge for |aU| < 1");
    assert!((got - n_star).abs() < 1e-8, "got {got}, expected {n_star}");
    assert!(iters > 1 && iters < 1000, "took {iters} iterations");
}

#[test]
fn diverges_safely_when_unstable() {
    // |aU| > 1: the backend must halt and report non-convergence, never hang
    // or emit a false fixed point (D2).
    let mut b = CpuBackend::new();
    let opts = ScfOpts { mix: 1.0, tol: 1e-10, max_iter: 200 };
    let (_got, conv, iters) = scalar_scf(&mut b, 1.5, 1.2, 1.0, opts); // aU = 1.8
    assert!(!conv, "must NOT report convergence for |aU| > 1");
    assert!(iters <= 200, "must halt at max_iter");
}

#[test]
fn launch_runs_once_then_caches() {
    // The expensive solve runs once; a repeat at the same-or-looser tolerance is
    // a cache hit (D1 memoization + approximation-level reuse).
    let mut b = CpuBackend::new();
    let ah = b.dense("a", 1, 1, &[0.5]).unwrap();
    let uh = b.dense("U", 1, 1, &[0.8]).unwrap();
    let vh = b.dense("vext", 1, 1, &[2.0]).unwrap();

    let (_x1, r1) = b
        .solve_linear_scf(&ah, &uh, &vh, ScfOpts { tol: 1e-10, ..Default::default() })
        .unwrap();
    assert!(r1.converged() && r1.iterations > 0);

    // Same tolerance: pure cache hit, no kernel re-run.
    let (_x2, r2) = b
        .solve_linear_scf(&ah, &uh, &vh, ScfOpts { tol: 1e-10, ..Default::default() })
        .unwrap();
    assert_eq!(b.kernel_calls("scf_linear"), 1, "solve must run once");
    assert_eq!(r2.iterations, 0, "second call served from cache");

    // Looser tolerance: a tighter cached result satisfies it (no recompute).
    let (_x3, _r3) = b
        .solve_linear_scf(&ah, &uh, &vh, ScfOpts { tol: 1e-6, ..Default::default() })
        .unwrap();
    assert_eq!(b.kernel_calls("scf_linear"), 1, "looser request reuses tighter result");
    assert!(b.cache_hits() >= 2);
}
