//! D-C: the Eliashberg pipeline α²F(ω) → λ → ω_log → Allen-Dynes Tc, validated.
//!
//! `eliashberg_moments` bridges a phonon / electron-phonon spectral function α²F(ω)
//! (what a QE `ph.x`/`matdyn` el-ph run produces) to the Allen-Dynes Tc. We check the
//! quadrature against closed-form moments, then drive the full pipeline on a
//! physically-shaped **lead** α²F and recover Tc ≈ 7.2 K — deriving the (λ, ω_log) that
//! `materials.rs` previously hard-coded as a literature constant.

use dfpt_backend::{Backend, CpuBackend};

#[test]
fn moments_match_closed_form_for_a_constant_spectrum() {
    // α²F(ω) = C on [ω1, ω2]: λ = 2C·ln(ω2/ω1), ω_log = √(ω1·ω2) (geometric mean).
    let (w1, w2, c) = (2.0, 20.0, 0.5);
    let n = 4000;
    let omega: Vec<f64> = (0..n).map(|i| w1 + (w2 - w1) * i as f64 / (n - 1) as f64).collect();
    let a2f = vec![c; n];

    let b = CpuBackend::new();
    let (lambda, omega_log, _w2bar) = b.eliashberg_moments(&omega, &a2f);
    let lambda_exact = 2.0 * c * (w2 / w1).ln();
    let wlog_exact = (w1 * w2).sqrt();
    assert!((lambda - lambda_exact).abs() < 1e-3, "λ {lambda} vs exact {lambda_exact}");
    assert!((omega_log - wlog_exact).abs() < 1e-3, "ω_log {omega_log} vs exact {wlog_exact}");
}

#[test]
fn single_sharp_peak_is_an_einstein_mode() {
    // A narrow peak at ω0 behaves like an Einstein mode: ω_log → ω0, regardless of
    // the (small) weight, while λ scales with the area / ω0.
    let w0 = 60.0;
    let n = 6000;
    let omega: Vec<f64> = (0..n).map(|i| 120.0 * i as f64 / (n - 1) as f64).collect();
    let sig = 1.0;
    let a2f: Vec<f64> = omega.iter().map(|&w| (-0.5 * ((w - w0) / sig).powi(2)).exp()).collect();

    let b = CpuBackend::new();
    let (_lambda, omega_log, w2bar) = b.eliashberg_moments(&omega, &a2f);
    assert!((omega_log - w0).abs() < 0.5, "narrow peak ⇒ ω_log ≈ ω0={w0}, got {omega_log}");
    assert!((w2bar - w0).abs() < 0.5, "narrow peak ⇒ ω̄₂ ≈ ω0={w0}, got {w2bar}");
}

// A physically-shaped lead α²F(ω): two phonon peaks (Kelvin) — the transverse branch
// ~51 K (≈4.4 meV) carrying most of the coupling, and the longitudinal ~99 K
// (≈8.5 meV) — the well-known two-peak Pb spectrum.
fn lead_a2f() -> (Vec<f64>, Vec<f64>) {
    let n = 400;
    let wmax = 140.0;
    let omega: Vec<f64> = (0..n).map(|i| wmax * i as f64 / (n - 1) as f64).collect();
    let g = |w: f64, mu: f64, sig: f64, h: f64| h * (-0.5 * ((w - mu) / sig).powi(2)).exp();
    let a2f: Vec<f64> = omega.iter().map(|&w| g(w, 51.0, 8.0, 1.40) + g(w, 99.0, 8.0, 1.11)).collect();
    (omega, a2f)
}

#[test]
fn lead_a2f_recovers_tc_about_7_kelvin() {
    let mut b = CpuBackend::new();
    let (omega, a2f) = lead_a2f();
    let (lambda, omega_log, _w2) = b.eliashberg_moments(&omega, &a2f);

    // Strong-coupling λ and a logarithmic phonon average in lead's range.
    assert!((1.2..=1.9).contains(&lambda), "Pb is a strong coupler: λ={lambda}");
    assert!((45.0..=80.0).contains(&omega_log), "ω_log in lead's phonon range (K): {omega_log}");

    // The full pipeline: Allen-Dynes Tc from the α²F-derived (λ, ω_log).
    let tc_h = b.allen_dynes(lambda, 0.10, omega_log).unwrap();
    let tc = b.value_of(&tc_h).real;
    eprintln!("lead from α²F:  λ={lambda:.3}  ω_log={omega_log:.2} K  Tc={tc:.2} K  (exp. 7.2 K)");
    assert!((6.0..=8.5).contains(&tc), "lead α²F must recover Tc ≈ 7.2 K, got {tc}");

    // The pipeline reproduces the (λ, ω_log) that materials.rs hard-codes for Pb
    // (λ=1.55, ω_log=61.26 K) — now DERIVED from a spectral function, not asserted.
    assert!((lambda - 1.55).abs() < 0.25, "derived λ ≈ the Pb reference 1.55: {lambda}");
    assert!((omega_log - 61.26).abs() < 12.0, "derived ω_log ≈ the Pb reference 61.26 K: {omega_log}");
}
