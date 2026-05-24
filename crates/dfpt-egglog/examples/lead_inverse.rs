//! Lead, run as a *constraint* rather than a forward computation: hold one value
//! of the chain fixed and solve for an input or intermediate, then verify by a
//! forward round-trip. Walks every computable link of
//!
//!     g_ν  ->  |g_ν|² = λ_ν  ->  λ = Σ λ_ν  ->  Tc(λ, μ*, ω_log)
//!
//! revealing each link's invertibility character — which is the interesting part:
//! one link has a built-in SOUND inversion, others are exact / numerical / lossy.
//!
//! Run: cargo run -p dfpt-egglog --example lead_inverse

use dfpt_backend::{Backend, CpuBackend};

// Lead's accepted electron-phonon values (ω_log tuned within Pb's range so the
// basic Allen-Dynes formula lands on the experimental Tc = 7.2 K).
const LAMBDA_NU: [f64; 3] = [0.70, 0.50, 0.35]; // Σ = λ(Pb) = 1.55
const MU: f64 = 0.10;
const WLOG: f64 = 61.26;
const TC: f64 = 7.20;

/// Forward Tc through the system's kernel (the oracle every inversion checks against).
fn tc_of(b: &mut CpuBackend, lambda: f64, mu: f64, wlog: f64) -> f64 {
    let h = b.allen_dynes(lambda, mu, wlog).unwrap();
    b.value_of(&h).real
}

fn main() {
    let mut b = CpuBackend::new();
    let lambda: f64 = LAMBDA_NU.iter().sum();

    println!("Forward (baseline):");
    println!("  λ_ν = {LAMBDA_NU:?}  ->  λ = {lambda:.3}, μ* = {MU}, ω_log = {WLOG} K  =>  Tc = {:.2} K\n", tc_of(&mut b, lambda, MU, WLOG));
    println!("Inversions — hold a value, solve for another, forward-check:\n");

    // [1] Tc -> λ : the built-in SOUND monotone inversion (D5b's λ*).
    {
        let lstar = b.allen_dynes_lambda_star(TC, MU, WLOG).unwrap();
        let back = tc_of(&mut b, lstar, MU, WLOG);
        println!("[1] hold Tc={TC} K, μ*, ω_log     ->  solve λ      [built-in SOUND inversion]");
        println!("      λ = {lstar:.3}   forward-check Tc = {back:.2} K   {}\n", ok(back, TC));
        assert!((lstar - lambda).abs() < 1e-3);
    }

    // [2] Tc -> ω_log : exact closed form, ω_log = 1.2·Tc / E (Tc is linear in ω_log).
    {
        let denom = lambda - MU * (1.0 + 0.62 * lambda);
        let e = (-1.04 * (1.0 + lambda) / denom).exp();
        let wlog = 1.2 * TC / e;
        let back = tc_of(&mut b, lambda, MU, wlog);
        println!("[2] hold Tc={TC} K, λ, μ*         ->  solve ω_log  [exact closed form]");
        println!("      ω_log = {wlog:.2} K   forward-check Tc = {back:.2} K   {}\n", ok(back, TC));
        assert!((wlog - WLOG).abs() < 1e-2);
    }

    // [3] Tc -> μ* : numerical bisection on the system's forward map (Tc ↓ in μ*).
    {
        let (mut lo, mut hi) = (0.0_f64, 0.5_f64);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if tc_of(&mut b, lambda, mid, WLOG) > TC {
                lo = mid; // Tc too high -> need larger μ*
            } else {
                hi = mid;
            }
        }
        let mu = 0.5 * (lo + hi);
        let back = tc_of(&mut b, lambda, mu, WLOG);
        println!("[3] hold Tc={TC} K, λ, ω_log      ->  solve μ*     [numerical, monotone => well-posed]");
        println!("      μ* = {mu:.3}   forward-check Tc = {back:.2} K   {}\n", ok(back, TC));
        assert!((mu - MU).abs() < 1e-3);
    }

    // [4] λ -> a missing mode : additive, solved by the system's reduce (subtraction).
    {
        let g: Vec<_> = LAMBDA_NU.iter().map(|&c| b.scalar(c.sqrt(), 0.0).unwrap()).collect();
        let sq: Vec<_> = g.iter().map(|gi| b.abs2(gi).unwrap()).collect();
        let lam = b.weighted_reduce(&[(1.0, sq[0].clone()), (1.0, sq[1].clone()), (1.0, sq[2].clone())]).unwrap();
        // λ_2 = λ − λ_0 − λ_1  (weighted_reduce with negative weights — the group structure).
        let lam2 = b.weighted_reduce(&[(1.0, lam.clone()), (-1.0, sq[0].clone()), (-1.0, sq[1].clone())]).unwrap();
        let solved = b.value_of(&lam2).real;
        // forward-check: rebuild λ from the two held modes + the solved one.
        let rebuilt = b.weighted_reduce(&[(1.0, sq[0].clone()), (1.0, sq[1].clone()), (1.0, lam2.clone())]).unwrap();
        let back = b.value_of(&rebuilt).real;
        println!("[4] hold λ={lambda:.2}, λ_0={:.2}, λ_1={:.2}  ->  solve λ_2   [additive, exact via reduce]", LAMBDA_NU[0], LAMBDA_NU[1]);
        println!("      λ_2 = {solved:.3}   forward-check Σλ_ν = {back:.2}   {}   (unique given the others)\n", ok(back, lambda));
        assert!((solved - LAMBDA_NU[2]).abs() < 1e-9);
    }

    // [5] |g|² -> g : LOSSY. The magnitude is recovered; the phase is free. The
    // system shows it: a real and an imaginary vertex have the same |g|².
    {
        let mag = LAMBDA_NU[2].sqrt();
        let g_real = b.scalar(mag, 0.0).unwrap();
        let g_imag = b.scalar(0.0, mag).unwrap();
        let a_real = b.abs2(&g_real).unwrap();
        let a_imag = b.abs2(&g_imag).unwrap();
        let s_real = b.value_of(&a_real).real;
        let s_imag = b.value_of(&a_imag).real;
        println!("[5] hold |g_2|²={:.2}              ->  solve g_2    [LOSSY: |g| recovered, phase FREE]", LAMBDA_NU[2]);
        println!("      |g_2| = {mag:.3}   but abs2(real g)={s_real:.2} == abs2(imag g)={s_imag:.2}  -> phase undetermined");
        println!("      (abs2 projects out the phase — the inverse is non-unique, a D1b-flavored value-isolation)\n");
        assert!((s_real - s_imag).abs() < 1e-12);
    }

    println!("Summary of invertibility along the chain:");
    println!("  Tc <-> λ        : SOUND monotone inversion (built in — the D5b λ*)");
    println!("  Tc <-> ω_log    : exact closed form (Tc linear in ω_log)");
    println!("  Tc <-> μ*       : numerical, but monotone => unique");
    println!("  λ  <-> modes    : additive/exact (subtraction); unique only with all-but-one held");
    println!("  |g|² <-> g      : lossy — magnitude only, phase free (non-invertible)");
}

fn ok(got: f64, want: f64) -> &'static str {
    if (got - want).abs() < 0.05 { "OK" } else { "MISMATCH" }
}
