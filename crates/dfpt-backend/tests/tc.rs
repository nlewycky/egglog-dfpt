use dfpt_backend::{Backend, CpuBackend, TcRegime};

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
fn lambda_eph_to_tc_pipeline_is_sound_regime() {
    // Phase 7 pipeline: lambda from the e-ph vertices (|g|^2 weighted by 2/omega)
    // -> Allen-Dynes Tc on the lambda HANDLE (lambda stays in the backend, D1b).
    let mut b = CpuBackend::new();
    let g0 = b.scalar(0.8, 0.0).unwrap();
    let g1 = b.scalar(0.3, 0.4).unwrap(); // complex vertex
    let (w0, w1) = (1.5, 0.5);
    let lambda = b.lambda_eph(&[(w0, g0), (w1, g1)]).unwrap();

    let lam = b.value_of(&lambda).real;
    let lam_ref = w0 * 0.8f64.powi(2) + w1 * (0.3f64.powi(2) + 0.4f64.powi(2));
    assert!((lam - lam_ref).abs() < 1e-12, "lambda {lam} vs {lam_ref}");

    let (mu, wlog) = (0.1, 450.0);
    let tc_h = b.allen_dynes_h(&lambda, mu, wlog).unwrap();
    let tc = b.value_of(&tc_h).real;
    let denom = lam - mu * (1.0 + 0.62 * lam);
    let expect = (wlog / 1.2) * (-1.04 * (1.0 + lam) / denom).exp();
    assert!((tc - expect).abs() < 1e-6 * expect.max(1.0), "tc {tc} vs {expect}");

    // denom > 0 => Allen-Dynes is monotone in lambda => the lambda* inversion is
    // sound => this tc can carry a sound D5b clause.
    assert_eq!(b.tc_regime_of(tc_h.id()), Some(TcRegime::AllenDynesMonotone));
    assert!(b.tc_regime_of(tc_h.id()).unwrap().is_sound());
}

#[test]
fn allen_dynes_below_threshold_is_not_sound_regime() {
    // Tiny lambda with a large mu*: denom <= 0, Tc vanishes, and the formula is not
    // in its monotone regime -> the tc is tagged non-sound (conjectural only).
    let mut b = CpuBackend::new();
    let lambda = b.scalar(0.05, 0.0).unwrap();
    let tc_h = b.allen_dynes_h(&lambda, 0.3, 400.0).unwrap();
    assert!(b.value_of(&tc_h).real.abs() < 1e-12, "Tc should vanish below threshold");
    assert_eq!(b.tc_regime_of(tc_h.id()), Some(TcRegime::NonMonotone));
    assert!(!b.tc_regime_of(tc_h.id()).unwrap().is_sound());
}

#[test]
fn eliashberg_path_is_tagged_conjectural() {
    // The second tc path: a numerical Eliashberg eigenvalue solve. It matches the
    // reference eigenvalue and carries an inclusion certificate, but is tagged
    // EliashbergNumerical (non-monotone) -> NOT sound (D5b).
    let mut b = CpuBackend::new();
    let k = b.dense("Kel", 2, 2, &[0.5, 0.2, 0.2, 1.3]).unwrap();
    let (ev, rep) = b.eliashberg_max_eig(&k).unwrap();
    // largest eigenvalue of [[0.5,0.2],[0.2,1.3]] = (1.8 + sqrt(0.8))/2 ~ 1.347214.
    assert!((rep.value - 1.347214).abs() < 1e-4, "max eig {} vs ~1.3472", rep.value);
    assert!(rep.inclusion().unwrap() < 1e-9, "exact eigenpair => tiny inclusion radius");

    assert_eq!(b.tc_regime_of(ev.id()), Some(TcRegime::EliashbergNumerical));
    assert!(!b.tc_regime_of(ev.id()).unwrap().is_sound(), "Eliashberg path is conjectural");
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
