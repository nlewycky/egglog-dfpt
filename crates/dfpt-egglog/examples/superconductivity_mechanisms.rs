//! Superconductivity through egglog-dfpt — one example per pairing *mechanism*.
//!
//! The conventional (BCS) glue is the **electron**-phonon interaction (lead); it is
//! only one route. The key fact the system exploits: the linearized-gap-equation
//! criterion `λ_max(K) ≥ 1` is **mechanism-agnostic** — the glue lives in the
//! pairing kernel `K`, and the gap symmetry in its eigenvector. So a single engine
//! finds superconductivity by several routes, distinguished by *which path fires*,
//! the *gap symmetry* (sign-preserving vs sign-changing), and the *clause class*.
//!
//! Run: cargo run -p dfpt-egglog --example superconductivity_mechanisms

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::{new_dfpt_egraph, EHandle};
use std::sync::{Arc, Mutex};

fn reg(b: &mut CpuBackend, label: &str, rows: usize, cols: usize, data: &[f64]) {
    let h = b.dense(label, rows, cols, data).unwrap();
    b.register_named(label, &h);
}

fn lambda_from_modes(b: &mut CpuBackend, modes: &[f64]) {
    let verts: Vec<_> = modes.iter().map(|&c| b.scalar(c.sqrt(), 0.0).unwrap()).collect();
    let terms: Vec<_> = verts.iter().map(|v| (1.0, v.clone())).collect();
    let lam = b.lambda_eph(&terms).unwrap();
    b.register_named("lambda", &lam);
}

fn main() {
    println!("Superconductivity through egglog-dfpt — one example per pairing mechanism.");
    println!("(λ_max(K) ≥ 1 is mechanism-agnostic; the glue is in the kernel K, the");
    println!(" symmetry in its gap eigenvector. s-wave = sign-preserving, s±/d = sign-changing.)\n");

    conventional_electron_phonon();
    unconventional_spin_fluctuation();
    soft_mode_driven();

    println!("Summary — three routes to superconductivity, all found by the same engine:");
    println!("  A  electron-phonon (BCS)     phonon route SOUND     gap s-wave    rigid lattice");
    println!("  B  spin-fluctuation          phonon route FAILS,    gap s± (sign- conjectural");
    println!("                               pairing route finds it  changing)");
    println!("  C  soft-mode electron-phonon phonon route SOUND     gap s-wave    lattice MARGINAL (soft mode)");
}

// ---- A: conventional electron-phonon (lead-like) — s-wave, sound ----
fn conventional_electron_phonon() {
    let backend = Arc::new(Mutex::new(CpuBackend::new()));
    {
        let mut b = backend.lock().unwrap();
        lambda_from_modes(&mut b, &[0.70, 0.50, 0.35]); // λ = 1.55
        reg(&mut b, "K", 2, 2, &[1.2, 0.3, 0.3, 1.2]); // attractive -> s-wave gap
        reg(&mut b, "s_pat", 2, 1, &[1.0, 1.0]);
        reg(&mut b, "d_pat", 2, 1, &[1.0, -1.0]);
    }
    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(None, r#"
        (function tc () Obj :no-merge) (function gap () Obj :no-merge)
        (function sp () Obj :no-merge) (function dp () Obj :no-merge)
        (relation Superconducting (Obj)) (relation SoundClause (Obj))
        (set (tc)  (dfpt-allen-dynes-h (named "lambda") 0.1 61.26))
        (set (gap) (dfpt-eliashberg-eig (named "K")))
        (set (sp)  (dfpt-eph-vertex (named "s_pat") (dfpt-identity 2) (gap)))
        (set (dp)  (dfpt-eph-vertex (named "d_pat") (dfpt-identity 2) (gap)))
        (rule ((= t (tc)) (dfpt-tc-above? t 0.0)) ((Superconducting t)))
        (rule ((= t (tc)) (dfpt-tc-sound-regime? t)) ((SoundClause t)))
        (rule ((= g (gap)) (dfpt-pairing-unstable? g 1.0)) ((Superconducting g)))
        (run 1)
        (check (Superconducting (tc))) (check (SoundClause (tc))) (check (Superconducting (gap)))
    "#).expect("A: conventional electron-phonon must be superconducting and sound");
    report("A  electron-phonon (BCS, lead-like)", &backend, &mut eg, "tc", "gap", "sp", "dp", true);
}

// ---- B: unconventional spin-fluctuation — s±, conjectural; phonon route fails ----
fn unconventional_spin_fluctuation() {
    let backend = Arc::new(Mutex::new(CpuBackend::new()));
    {
        let mut b = backend.lock().unwrap();
        lambda_from_modes(&mut b, &[0.10, 0.10]); // λ_ph = 0.2 — phonons are NOT the glue
        reg(&mut b, "K", 2, 2, &[0.2, -1.3, -1.3, 0.2]); // repulsive inter-band -> s± gap
        reg(&mut b, "s_pat", 2, 1, &[1.0, 1.0]);
        reg(&mut b, "d_pat", 2, 1, &[1.0, -1.0]);
    }
    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(None, r#"
        (function tc () Obj :no-merge) (function gap () Obj :no-merge)
        (function sp () Obj :no-merge) (function dp () Obj :no-merge)
        (relation Superconducting (Obj)) (relation PhononSC (Obj))
        (set (tc)  (dfpt-allen-dynes-h (named "lambda") 0.1 61.26))
        (set (gap) (dfpt-eliashberg-eig (named "K")))
        (set (sp)  (dfpt-eph-vertex (named "s_pat") (dfpt-identity 2) (gap)))
        (set (dp)  (dfpt-eph-vertex (named "d_pat") (dfpt-identity 2) (gap)))
        ; phonon route would need Tc > 1 K — it does not fire here
        (rule ((= t (tc)) (dfpt-tc-above? t 1.0)) ((PhononSC t)))
        ; the spin-fluctuation pairing kernel does drive an instability
        (rule ((= g (gap)) (dfpt-pairing-unstable? g 1.0)) ((Superconducting g)))
        (run 1)
        (check (Superconducting (gap)))
    "#).expect("B: spin-fluctuation pairing must drive an instability");
    // The conventional (phonon) route must NOT find it.
    assert!(eg.parse_and_run_program(None, "(check (PhononSC (tc)))").is_err(), "phonon route must miss the unconventional case");
    report("B  spin-fluctuation (unconventional)", &backend, &mut eg, "tc", "gap", "sp", "dp", false);
}

// ---- C: soft-mode-enhanced electron-phonon — s-wave, sound, but lattice marginal ----
fn soft_mode_driven() {
    let backend = Arc::new(Mutex::new(CpuBackend::new()));
    {
        let mut b = backend.lock().unwrap();
        // a softening mode boosts λ (∝ |g|²/ω): strong coupling λ = 2.5
        lambda_from_modes(&mut b, &[1.2, 0.8, 0.5]);
        // dynamical matrix with a near-soft mode: smallest frequency² ≈ 0.02 (> 0,
        // so still stable, but on the edge of a structural instability)
        reg(&mut b, "dynC", 3, 3, &[0.02, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0]);
    }
    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(None, r#"
        (function tc () Obj :no-merge) (function dyn () Obj :no-merge)
        (relation Superconducting (Obj)) (relation DynamicallyStable (Obj)) (relation SoundClause (Obj))
        (set (tc)  (dfpt-allen-dynes-h (named "lambda") 0.1 40.0))
        (set (dyn) (dfpt-dyn-stability (named "dynC")))
        (rule ((= t (tc)) (dfpt-tc-above? t 0.0)) ((Superconducting t)))
        (rule ((= t (tc)) (dfpt-tc-sound-regime? t)) ((SoundClause t)))
        (rule ((= d (dyn)) (dfpt-dyn-stable? d)) ((DynamicallyStable d)))
        (run 1)
        (check (Superconducting (tc))) (check (SoundClause (tc))) (check (DynamicallyStable (dyn)))
    "#).expect("C: soft-mode electron-phonon must be superconducting and (marginally) stable");

    let b = backend.lock().unwrap();
    let tc_id = eg.value_to_base::<EHandle>(eg.lookup_function("tc", &[]).unwrap()).id;
    let dyn_id = eg.value_to_base::<EHandle>(eg.lookup_function("dyn", &[]).unwrap()).id;
    let tc = b.value_of(&b.handle_of(tc_id).unwrap()).real;
    let soft = b.spectral_report_of(dyn_id).unwrap().value; // smallest dynamical eigenvalue
    println!("C  soft-mode electron-phonon");
    println!("    phonon route: Tc = {tc:.1} K (SOUND), λ enhanced by mode softening");
    println!("    lattice: smallest dynamical eigenvalue = {soft:.3} -> STABLE but MARGINAL (soft mode)");
    println!("    => superconducting, on the edge of a structural instability\n");
}

#[allow(clippy::too_many_arguments)]
fn report(title: &str, backend: &Arc<Mutex<CpuBackend>>, eg: &mut egglog::EGraph, tc: &str, gap: &str, sp: &str, dp: &str, phonon_route: bool) {
    let id = |eg: &mut egglog::EGraph, n: &str| eg.value_to_base::<EHandle>(eg.lookup_function(n, &[]).unwrap()).id;
    let (tc_id, gap_id, sp_id, dp_id) = (id(eg, tc), id(eg, gap), id(eg, sp), id(eg, dp));
    let b = backend.lock().unwrap();
    let tc_val = b.value_of(&b.handle_of(tc_id).unwrap()).real;
    let lmax = b.spectral_report_of(gap_id).unwrap().value;
    let s_mag = b.value_of(&b.handle_of(sp_id).unwrap()).norm;
    let d_mag = b.value_of(&b.handle_of(dp_id).unwrap()).norm;
    let symmetry = if d_mag > s_mag { "s± / d (sign-CHANGING)" } else { "s-wave (sign-preserving)" };

    println!("{title}");
    if phonon_route {
        println!("    phonon route: Tc = {tc_val:.1} K  -> superconducting (SOUND clause)");
    } else {
        println!("    phonon route: Tc = {tc_val:.4} K -> NOT superconducting (phonons aren't the glue)");
    }
    println!("    pairing kernel: λ_max = {lmax:.2} (≥ 1 -> instability)   gap |⟨s|Δ⟩|={s_mag:.2}, |⟨d|Δ⟩|={d_mag:.2}");
    println!("    => superconducting via the pairing criterion; gap symmetry: {symmetry}\n");
}
