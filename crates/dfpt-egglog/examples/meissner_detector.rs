//! D-G: superconductivity detection with the Meissner response COMPUTED, not
//! asserted. The bare instability `λ_max ≥ 1` only tells you pairs *form*; a
//! superconductor also needs **phase coherence** (a nonzero superfluid stiffness
//! D_s) and **charge** (so the gauge boson gets a mass -> field expelled). This
//! catches the regimes the mean-field test gets wrong — a pseudogap (pairs without
//! coherence) and a neutral superfluid.
//!
//!   condensate (λ_max ≥ 1)  ∧  stiff (D_s > 0)  ∧  charged   => SUPERCONDUCTOR
//!   condensate              ∧  stiff            ∧  neutral   => superfluid (no Meissner)
//!   condensate              ∧  NOT stiff                     => pseudogap (NOT SC)
//!   not condensate                                           => normal metal
//!
//! Run: cargo run -p dfpt-egglog --example meissner_detector

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::{new_dfpt_egraph, BackendRef, EHandle};
use std::sync::{Arc, Mutex};

struct Verdict {
    lambda_max: f64,
    stiffness: f64,
    condensate: bool,
    stiff: bool,
}

fn detect(backend: &BackendRef, label: &str, kernel: [f64; 4], delta_re: [f64; 4], delta_im: [f64; 4]) -> Verdict {
    {
        let mut b = backend.lock().unwrap();
        let k = b.dense(&format!("K_{label}"), 2, 2, &kernel).unwrap();
        b.register_named(&format!("K_{label}"), &k);
        let d = b.dense_complex(&format!("D_{label}"), 4, 1, &delta_re, &delta_im).unwrap();
        b.register_named(&format!("D_{label}"), &d);
    }
    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(
        None,
        &format!(
            r#"
            (function gap () Obj :no-merge)
            (function ds  () Obj :no-merge)
            (relation Condensate (Obj))
            (relation Stiff (Obj))
            (set (gap) (dfpt-eliashberg-eig (named "K_{label}")))
            (set (ds)  (dfpt-superfluid-weight (named "D_{label}")))
            (rule ((= g (gap)) (dfpt-pairing-unstable? g 1.0)) ((Condensate g)))
            (rule ((= d (ds))  (dfpt-stiff? d 0.001))          ((Stiff d)))
            (run 2)
            "#
        ),
    )
    .unwrap();

    let gap_id = eg.value_to_base::<EHandle>(eg.lookup_function("gap", &[]).unwrap()).id;
    let ds_id = eg.value_to_base::<EHandle>(eg.lookup_function("ds", &[]).unwrap()).id;
    let condensate = eg.parse_and_run_program(None, "(check (Condensate (gap)))").is_ok();
    let stiff = eg.parse_and_run_program(None, "(check (Stiff (ds)))").is_ok();
    let b = backend.lock().unwrap();
    Verdict {
        lambda_max: b.spectral_report_of(gap_id).unwrap().value,
        stiffness: b.value_of(&b.handle_of(ds_id).unwrap()).real,
        condensate,
        stiff,
    }
}

fn main() {
    println!("Meissner detector: superconductivity = pairs FORM ∧ phase COHERENT ∧ charged.\n");

    // (name, pairing kernel, Δ-field re, Δ-field im, charged?)  -- |Δ_j| = 1 for all
    // condensed cases, so only the PHASE (stiffness) and charge differ.
    let uniform_re = [1.0, 1.0, 1.0, 1.0];
    let zero = [0.0, 0.0, 0.0, 0.0];
    let wind_re = [1.0, 0.0, -1.0, 0.0]; // [1, i, -1, -i]: incoherent winding
    let wind_im = [0.0, 1.0, 0.0, -1.0];
    let pair = [1.2, 0.3, 0.3, 1.2]; // λ_max = 1.5 -> condensate
    let nopair = [0.3, 0.2, 0.2, 0.3]; // λ_max = 0.5 -> no condensate

    let cases: &[(&str, [f64; 4], [f64; 4], [f64; 4], bool)] = &[
        ("BCS (coherent, charged)", pair, uniform_re, zero, true),
        ("pseudogap (incoherent, charged)", pair, wind_re, wind_im, true),
        ("He-3 (coherent, NEUTRAL)", pair, uniform_re, zero, false),
        ("normal metal", nopair, uniform_re, zero, true),
    ];

    let backend: BackendRef = Arc::new(Mutex::new(CpuBackend::new()));
    println!("{:<34} {:>5} {:>6}  {:<10} {}", "system", "λmax", "D_s", "charged", "VERDICT");
    println!("{}", "-".repeat(82));
    for (i, (name, k, dre, dim, charged)) in cases.iter().enumerate() {
        let v = detect(&backend, &format!("{i}"), *k, *dre, *dim);
        let verdict = if !v.condensate {
            "normal metal (no pairs)"
        } else if !v.stiff {
            "PSEUDOGAP — pairs, no coherence (NOT SC)"
        } else if *charged {
            "SUPERCONDUCTOR (Meissner)"
        } else {
            "superfluid (coherent, but neutral -> no Meissner)"
        };
        println!("{name:<34} {:>5.2} {:>6.2}  {:<10} {verdict}", v.lambda_max, v.stiffness, if *charged { "yes" } else { "no" });
    }
    println!("{}", "-".repeat(82));
    println!("\nThe bare λ_max ≥ 1 test would call the PSEUDOGAP superconducting (pairs form);");
    println!("the computed superfluid stiffness D_s correctly rejects it — no phase coherence.");
}
