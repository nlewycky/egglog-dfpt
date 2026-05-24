//! A *generalized* superconductivity detector — mechanism-blind.
//!
//! Superconductivity is not detected by recognizing the glue. Every mechanism
//! (electron-phonon, spin/charge/orbital/nematic fluctuations, exciton, plasmon,
//! Kohn-Luttinger, RVB, gauge-field, composite-fermion, color SC, …) enters only
//! through the pairing kernel `K`. What is UNIVERSAL is the order-parameter
//! signature, and that is all the detector checks:
//!
//!   1. Cooper/Thouless instability:  λ_max(K) ≥ 1   => a condensate forms (ODLRO).
//!   2. Meissner effect:  the condensate is CHARGED   => gauge boson gets mass,
//!      field is expelled => SUPERCONDUCTOR. A neutral condensate is a SUPERFLUID
//!      (zero resistance alone does not distinguish the two — Meissner does).
//!
//! `K` is an opaque handle (D7/D8): the detector cannot see what physics produced
//! it. So one detector finds them all; the gap eigenvector reveals the symmetry.
//!
//! Run: cargo run -p dfpt-egglog --example universal_detector

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::{new_dfpt_egraph, BackendRef, EHandle};
use std::sync::{Arc, Mutex};

struct Verdict {
    lambda_max: f64,
    condensate: bool,
    superconductor: bool,
    sign_changing: bool,
}

/// The generalized detector: feed it ANY pairing kernel (the glue) and whether the
/// condensate is charged; it reports the universal signatures. It never inspects
/// the mechanism — only λ_max(K), the gap eigenvector's sign structure, and charge.
fn detect(backend: &BackendRef, label: &str, kernel: [f64; 4], charged: bool) -> Verdict {
    {
        let mut b = backend.lock().unwrap();
        let k = b.dense(label, 2, 2, &kernel).unwrap();
        b.register_named(label, &k);
    }
    let mut eg = new_dfpt_egraph(backend.clone());
    let charged_fact = if charged { "(Charged (gap))" } else { "" };
    eg.parse_and_run_program(
        None,
        &format!(
            r#"
            (function gap () Obj :no-merge)
            (relation Charged (Obj))
            (relation CondensateFormed (Obj))
            (relation Superconducting (Obj))
            (set (gap) (dfpt-eliashberg-eig (named "{label}")))
            {charged_fact}
            ; UNIVERSAL: a pairing instability is a condensate, whatever the glue.
            (rule ((= g (gap)) (dfpt-pairing-unstable? g 1.0)) ((CondensateFormed g)))
            ; a CHARGED condensate expels field (Meissner) => superconductor.
            (rule ((CondensateFormed g) (Charged g)) ((Superconducting g)))
            (run 3)
            "#
        ),
    )
    .unwrap();

    let gap_id = eg.value_to_base::<EHandle>(eg.lookup_function("gap", &[]).unwrap()).id;
    let condensate = eg.parse_and_run_program(None, "(check (CondensateFormed (gap)))").is_ok();
    let superconductor = eg.parse_and_run_program(None, "(check (Superconducting (gap)))").is_ok();

    let mut b = backend.lock().unwrap();
    let lambda_max = b.spectral_report_of(gap_id).unwrap().value;
    // sign structure of the gap: project onto the uniform pattern [1,1]. Large =>
    // sign-preserving (s-wave-like); ~0 => sign-changing (d/p/s±/triplet).
    let uni = b.dense("uniform", 2, 1, &[1.0, 1.0]).unwrap();
    let eye = b.identity(2).unwrap();
    let gap = b.handle_of(gap_id).unwrap();
    let proj = b.eph_vertex(&uni, &eye, &gap).unwrap();
    let sign_changing = b.value_of(&proj).norm < 0.7; // |⟨uniform|Δ⟩|: ~1.41 vs ~0

    Verdict { lambda_max, condensate, superconductor, sign_changing }
}

fn main() {
    println!("A generalized, mechanism-blind superconductivity detector.\n");
    println!("It checks only the universal signatures — Cooper instability (λ_max ≥ 1) and");
    println!("the Meissner effect (charged condensate). The glue is an opaque kernel K.\n");

    // (mechanism, conventional gap symmetry, kernel K, is the condensate charged?)
    let cases: &[(&str, &str, [f64; 4], bool)] = &[
        ("electron-phonon (BCS, lead)",        "s-wave",        [1.2, 0.3, 0.3, 1.2],   true),
        ("AFM spin-fluctuation (cuprate)",     "d-wave / s±",   [0.2, -1.3, -1.3, 0.2], true),
        ("soft-mode electron-phonon",          "s-wave",        [1.3, 0.2, 0.2, 1.3],   true),
        ("FM spin-fluctuation (UGe2)",         "p-wave triplet",[0.0, -1.4, -1.4, 0.0], true),
        ("exciton-mediated (Little)",          "s-wave",        [1.1, 0.4, 0.4, 1.1],   true),
        ("plasmon-mediated",                   "s-wave",        [1.2, 0.35, 0.35, 1.2], true),
        ("Kohn-Luttinger (screened Coulomb)",  "higher-L",      [0.3, -1.2, -1.2, 0.3], true),
        ("RVB (resonating valence bond)",      "d-wave",        [0.1, -1.4, -1.4, 0.1], true),
        ("nematic-fluctuation",                "s±/d",          [0.4, -1.1, -1.1, 0.4], true),
        ("charge-fluctuation",                 "s-wave",        [1.15, 0.4, 0.4, 1.15], true),
        ("orbital-fluctuation (Fe s++)",       "s++",           [1.0, 0.55, 0.55, 1.0], true),
        ("gauge-field-mediated",               "p-wave",        [0.0, -1.3, -1.3, 0.0], true),
        ("composite-fermion (Pfaffian)",       "chiral p-wave", [0.0, -1.5, -1.5, 0.0], true),
        ("color SC (CFL quark matter)",        "CFL (gluon)",   [1.4, 0.5, 0.5, 1.4],   true),
        ("He-3 / neutron matter (NEUTRAL)",    "p-wave triplet",[0.0, -1.4, -1.4, 0.0], false),
        ("normal metal (weak coupling)",       "-",             [0.3, 0.2, 0.2, 0.3],   true),
    ];

    let backend: BackendRef = Arc::new(Mutex::new(CpuBackend::new()));
    println!("{:<34} {:<14} {:>5}  {:<9} {:<8} {}", "mechanism (glue)", "symmetry", "λmax", "charged", "gap", "VERDICT");
    println!("{}", "-".repeat(95));

    let (mut sc, mut sf, mut normal) = (0, 0, 0);
    for (i, (name, sym, k, charged)) in cases.iter().enumerate() {
        let v = detect(&backend, &format!("K{i}"), *k, *charged);
        let gap = if !v.condensate { "-" } else if v.sign_changing { "sign-chg" } else { "s-wave" };
        let verdict = if !v.condensate {
            normal += 1;
            "normal (no condensate)"
        } else if v.superconductor {
            sc += 1;
            "SUPERCONDUCTOR (Meissner)"
        } else {
            sf += 1;
            "superfluid (no Meissner)"
        };
        let charged = if *charged { "yes" } else { "no" };
        println!("{name:<34} {sym:<14} {:>5.2}  {charged:<9} {gap:<8} {verdict}", v.lambda_max);
    }

    println!("{}", "-".repeat(95));
    println!("\nOne detector, {} cases: {sc} superconductors, {sf} (neutral) superfluid, {normal} normal.", cases.len());
    println!("Every glue was caught by the SAME criterion — the detector never knew the mechanism.");
    println!("The Meissner (charge) test is what separates a superconductor from a superfluid;");
    println!("the gap eigenvector's sign structure is what separates s-wave from d/p/s±/triplet.");
}
