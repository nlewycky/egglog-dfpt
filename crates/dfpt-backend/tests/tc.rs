use dfpt_backend::{Backend, CpuBackend};

#[test]
fn allen_dynes_matches_formula_and_inverts_soundly() {
    let mut b = CpuBackend::new();
    let (lambda, mu, wlog) = (0.7, 0.1, 500.0);
    let tc_h = b.allen_dynes(lambda, mu, wlog).unwrap();
    let tc = b.value_of(&tc_h).real;

    let denom = lambda - mu * (1.0 + 0.62 * lambda);
    let expect = (wlog / 1.2) * (-1.04 * (1.0 + lambda) / denom).exp();
    assert!((tc - expect).abs() < 1e-6 * expect.max(1.0), "tc {tc} vs {expect}");

    // Monotone inversion: lambda* with Tc(lambda*) = tc recovers lambda (sound clause).
    let lstar = b.allen_dynes_lambda_star(tc, mu, wlog).unwrap();
    assert!((lstar - lambda).abs() < 1e-4, "lambda* {lstar} vs {lambda}");
}

#[test]
fn eliashberg_eigenvalue_carries_inclusion_certificate() {
    let mut b = CpuBackend::new();
    // Hermitian kernel diag(0.5, 1.3): largest eigenvalue 1.3.
    let k = b.dense("K", 2, 2, &[0.5, 0.0, 0.0, 1.3]).unwrap();
    let (_evec, rep) = b.eliashberg_max_eig(&k).unwrap();
    assert!(rep.converged());
    assert!((rep.value - 1.3).abs() < 1e-9, "max eig {} vs 1.3", rep.value);
    let incl = rep.inclusion().expect("inclusion certificate");
    assert!(incl < 1e-9, "exact eigenpair => tiny inclusion radius, got {incl}");
}

#[test]
fn dyn_stability_detects_soft_mode_witness() {
    let mut b = CpuBackend::new();
    let stable = b.dense("Ds", 2, 2, &[1.0, 0.0, 0.0, 2.0]).unwrap();
    let (_w, rs) = b.dyn_stability(&stable, 1e-9).unwrap();
    assert!(rs.is_ok() && rs.value > 0.0, "diag(1,2) is stable");

    // A negative eigenvalue => soft mode => unstable; the witness is stored.
    let unstable = b.dense("Du", 2, 2, &[-0.5, 0.0, 0.0, 2.0]).unwrap();
    let (_w2, ru) = b.dyn_stability(&unstable, 1e-9).unwrap();
    assert!(!ru.is_ok() && ru.value < 0.0, "should detect soft mode, min eig {}", ru.value);
}
