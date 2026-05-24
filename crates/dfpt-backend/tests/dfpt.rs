use dfpt_backend::{Backend, CpuBackend, ScfOpts};

// DFPT toy (plan.md Phase 3): Dyson form  d_rho = (I - chi0 K)^-1 chi0 dV_ext,
// and the SCF iterate d_rho_{i+1} = chi0 (dV_ext + K d_rho_i) converging when
// rho(chi0 K) < 1. The SCF result must match the closed form.
#[rustfmt::skip]
const CHI0: [f64; 9] = [
    0.50, 0.10, 0.00,
    0.10, 0.40, 0.05,
    0.00, 0.05, 0.30,
];

#[test]
fn dfpt_loop_matches_dyson_closed_form() {
    let mut b = CpuBackend::new();
    let chi0 = b.dense("chi0", 3, 3, &CHI0).unwrap();
    let kk = b.dense("K", 3, 3, &[0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2]).unwrap();
    let dvext = b.dense("dVext", 3, 1, &[1.0, 0.5, -0.3]).unwrap();

    // Backend-owned DFPT self-consistency loop.
    let (scf, rep) = b
        .solve_linear_scf(&chi0, &kk, &dvext, ScfOpts { tol: 1e-12, ..Default::default() })
        .unwrap();
    assert!(rep.converged(), "DFPT loop should converge (rho(chi0 K) < 1)");

    // Dyson closed form via dense kernels: (I - chi0 K)^-1 chi0 dVext.
    let id3 = b.identity(3).unwrap();
    let chi0k = b.matmul(&chi0, &kk).unwrap();
    let m = b.axpy((-1.0, 0.0), &chi0k, &id3).unwrap(); // I - chi0 K
    let minv = b.inverse(&m).unwrap();
    let tmp = b.matmul(&chi0, &dvext).unwrap(); // chi0 dVext
    let dyson = b.matmul(&minv, &tmp).unwrap();

    let diff = b.axpy((-1.0, 0.0), &dyson, &scf).unwrap();
    let err = b.value_of(&diff).norm;
    assert!(err < 1e-7, "SCF vs Dyson mismatch: ||diff|| = {err}");
}

#[test]
fn sternheimer_matrix_free_matches_analytic() {
    // H = diag(1,2,3,4); occupied = {e0, e1}; perturb state with eps = 2.
    // Conduction states 2,3 have (H-eps) = diag(1,2). For b, rhs = -P_c b and
    // x lives in the conduction subspace: x = (0, 0, -b2/1, -b3/2).
    let mut b = CpuBackend::new();
    let h = b.dense("H", 4, 4, &{
        let mut m = [0.0f64; 16];
        m[0] = 1.0; m[5] = 2.0; m[10] = 3.0; m[15] = 4.0;
        m
    }).unwrap();
    // psi_occ = [e0, e1] as a 4x2 column matrix (row-major).
    let psi = b.dense("psi_occ", 4, 2, &[
        1.0, 0.0,
        0.0, 1.0,
        0.0, 0.0,
        0.0, 0.0,
    ]).unwrap();
    let rhs_b = b.dense("b", 4, 1, &[0.5, 0.5, 1.0, -0.7]).unwrap();

    let (x, rep) = b
        .solve_sternheimer(&h, 2.0, &rhs_b, &psi, None, ScfOpts { tol: 1e-12, max_iter: 200, ..Default::default() })
        .unwrap();
    assert!(rep.converged(), "matrix-free CG should converge, status {}", rep.status);

    // Analytic: x = (0, 0, -1.0, 0.35).
    let expected = b.dense("x_expected", 4, 1, &[0.0, 0.0, -1.0, 0.35]).unwrap();
    let diff = b.axpy((-1.0, 0.0), &expected, &x).unwrap();
    let err = b.value_of(&diff).norm;
    assert!(err < 1e-8, "Sternheimer solve mismatch: ||x - x*|| = {err}");
}

#[test]
fn sternheimer_solution_orthogonal_to_occupied() {
    // The solution must have no component along the occupied states (P_c x = x).
    // psi_occ = [e0, e1], so x0 and x1 must both be ~0. value_of exposes entry
    // (0,0); we check x0 here, and the analytic test above pins the full vector.
    let mut b = CpuBackend::new();
    let h = b.dense("H", 4, 4, &{
        let mut m = [0.0f64; 16];
        m[0] = 1.0; m[5] = 2.0; m[10] = 3.0; m[15] = 4.0;
        m
    }).unwrap();
    let psi = b.dense("psi_occ", 4, 2, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    let rhs_b = b.dense("b", 4, 1, &[0.9, -0.4, 1.0, -0.7]).unwrap();
    let (x, _rep) = b
        .solve_sternheimer(&h, 2.0, &rhs_b, &psi, None, ScfOpts { tol: 1e-12, max_iter: 200, ..Default::default() })
        .unwrap();
    let v0 = b.value_of(&x);
    assert!(v0.real.abs() < 1e-9, "x0 not orthogonal to occupied: {}", v0.real);
}

fn diag_h(b: &mut CpuBackend) -> dfpt_backend::Handle {
    b.dense("H", 4, 4, &{
        let mut m = [0.0f64; 16];
        m[0] = 1.0; m[5] = 2.0; m[10] = 3.0; m[15] = 4.0;
        m
    }).unwrap()
}

#[test]
fn sternheimer_certificate_bounds_true_error() {
    // D5b: the kernel is proof-producing. The certified error bound must be a
    // genuine *upper bound* on the true solution error ||x - x*||, and tight
    // when the solve is well-converged.
    let mut b = CpuBackend::new();
    let h = diag_h(&mut b);
    let psi = b.dense("psi_occ", 4, 2, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    let rhs_b = b.dense("b", 4, 1, &[0.5, 0.5, 1.0, -0.7]).unwrap();

    // gap_lower = 1.0: A = P_c(H-2)P_c + P_v has spectrum {1,1,1,2}, so lambda_min = 1.
    let (x, rep) = b
        .solve_sternheimer(&h, 2.0, &rhs_b, &psi, Some(1.0), ScfOpts { tol: 1e-12, max_iter: 200, ..Default::default() })
        .unwrap();
    let bound = rep.error_bound().expect("kernel must produce a certificate");
    assert!(rep.lambda_min > 0.0, "SPD operator => lambda_min > 0");

    // True error against the analytic solution x* = (0, 0, -1.0, 0.35).
    let expected = b.dense("x_expected", 4, 1, &[0.0, 0.0, -1.0, 0.35]).unwrap();
    let diff = b.axpy((-1.0, 0.0), &expected, &x).unwrap();
    let true_err = b.value_of(&diff).norm;

    assert!(true_err <= bound + 1e-12, "bound {bound} must dominate true error {true_err}");
    assert!(bound < 1e-6, "bound should be tight for a converged solve, got {bound}");
}

#[test]
fn sternheimer_certificate_sound_even_when_loose() {
    // The whole point of an a-posteriori bound: it stays valid for a *loosely*
    // converged solve. With a slack CG tolerance the solution is inaccurate, yet
    // residual_verified / lambda_min must still bound the true error.
    let mut b = CpuBackend::new();
    let h = diag_h(&mut b);
    let psi = b.dense("psi_occ", 4, 2, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    let rhs_b = b.dense("b", 4, 1, &[0.5, 0.5, 1.0, -0.7]).unwrap();

    let (x, rep) = b
        .solve_sternheimer(&h, 2.0, &rhs_b, &psi, Some(1.0), ScfOpts { tol: 5e-1, max_iter: 1, ..Default::default() })
        .unwrap();
    let bound = rep.error_bound().expect("certificate must exist even when loose");

    let expected = b.dense("x_expected", 4, 1, &[0.0, 0.0, -1.0, 0.35]).unwrap();
    let diff = b.axpy((-1.0, 0.0), &expected, &x).unwrap();
    let true_err = b.value_of(&diff).norm;

    assert!(rep.residual_verified >= 0.0);
    assert!(true_err <= bound + 1e-12, "loose-solve bound {bound} must still dominate error {true_err}");
}

#[test]
fn sternheimer_self_certifies_without_caller_gap() {
    // B1: with NO caller-supplied gap_lower (None), the kernel derives lambda_min
    // itself (forms the deflated operator A and takes its smallest eigenvalue), so a
    // rigorous a-posteriori error bound is produced anyway.
    let mut b = CpuBackend::new();
    let h = diag_h(&mut b);
    let psi = b.dense("psi_occ", 4, 2, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    let rhs_b = b.dense("b", 4, 1, &[0.5, 0.5, 1.0, -0.7]).unwrap();

    // None => self-certify. (A = P_c(H-2)P_c + P_v has spectrum {1,1,1,2}, so the
    // self-derived lambda_min is 1.0 — no caller had to supply it.)
    let (x, rep) = b
        .solve_sternheimer(&h, 2.0, &rhs_b, &psi, None, ScfOpts { tol: 1e-12, max_iter: 200, ..Default::default() })
        .unwrap();
    let bound = rep.error_bound().expect("self-certified bound must exist with gap_lower = None");
    assert!((rep.lambda_min - 1.0).abs() < 1e-9, "self-derived lambda_min should be 1.0, got {}", rep.lambda_min);

    // The self-derived bound still rigorously dominates the true error.
    let expected = b.dense("x_expected", 4, 1, &[0.0, 0.0, -1.0, 0.35]).unwrap();
    let diff = b.axpy((-1.0, 0.0), &expected, &x).unwrap();
    let true_err = b.value_of(&diff).norm;
    assert!(true_err <= bound + 1e-12, "self-certified bound {bound} must dominate true error {true_err}");
}

#[test]
fn sub_solve_cache_hit_across_perturbations() {
    // Repeating the same Sternheimer solve (e.g. a shared sub-solve reused
    // across perturbations) is a cache hit: the kernel runs once.
    let mut b = CpuBackend::new();
    let h = b.dense("H", 4, 4, &{
        let mut m = [0.0f64; 16];
        m[0] = 1.0; m[5] = 2.0; m[10] = 3.0; m[15] = 4.0;
        m
    }).unwrap();
    let psi = b.dense("psi_occ", 4, 2, &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    let rhs_b = b.dense("b", 4, 1, &[0.5, 0.5, 1.0, -0.7]).unwrap();
    let opts = ScfOpts { tol: 1e-12, max_iter: 200, ..Default::default() };

    let _ = b.solve_sternheimer(&h, 2.0, &rhs_b, &psi, None, opts).unwrap();
    let _ = b.solve_sternheimer(&h, 2.0, &rhs_b, &psi, None, opts).unwrap();
    assert_eq!(b.kernel_calls("sternheimer"), 1, "shared sub-solve must run once");
}
