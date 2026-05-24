//! UGe2 — the ferromagnetic superconductor — through egglog-dfpt.
//!
//! UGe2 is none of A/B/C from the mechanisms example: it is a spin-**triplet**
//! (odd-parity, p-wave) superconductor mediated by **ferromagnetic** spin
//! fluctuations, **coexisting** with ferromagnetism, in a **pressure window** inside
//! the FM phase (peaking near the metamagnetic transition px ≈ 1.2 GPa, gone by the
//! FM critical pressure pc ≈ 1.5 GPa). The distinctive physics:
//!   - a pressure DOME: λ_max(p) ≥ 1 only in a window  (a Phase-9 parameter sweep);
//!   - the gap is ODD under inversion (triplet), not even (singlet) — read off the
//!     pairing eigenvector's parity;
//!   - it COEXISTS with ferromagnetism, which is *why* it must be triplet: the FM
//!     exchange field Pauli-limits the singlet channel below threshold, so only the
//!     equal-spin triplet survives.
//!
//! Run: cargo run -p dfpt-egglog --example uge2

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::{new_dfpt_egraph, BackendRef, EHandle};
use std::sync::{Arc, Mutex};

const PX: f64 = 1.2; // dome centre (metamagnetic transition), GPa
const PC: f64 = 1.5; // ferromagnetic critical pressure, GPa
const LAM_PEAK: f64 = 1.4;
const WIDTH: f64 = 0.22;
const H_EXCHANGE: f64 = 0.6; // FM exchange field's Pauli penalty on the singlet channel

/// Triplet pairing strength vs pressure: a dome peaked at the metamagnetic point.
fn lambda_of_p(p: f64) -> f64 {
    LAM_PEAK * (-((p - PX) / WIDTH).powi(2)).exp()
}

/// Solve the pairing kernel at pressure `p` in a fresh egglog context against the
/// shared backend; return (superconducting?, λ_max, gap handle id). The triplet
/// kernel K = [[0,-t],[-t,0]] has λ_max = t with an ODD eigenvector [1,-1].
fn solve_at_pressure(backend: &BackendRef, p: f64) -> (bool, f64, u64) {
    let t = lambda_of_p(p);
    let label = format!("K_{:.3}", p);
    {
        let mut b = backend.lock().unwrap();
        let k = b.dense(&label, 2, 2, &[0.0, -t, -t, 0.0]).unwrap();
        b.register_named(&label, &k);
    }
    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(
        None,
        &format!(
            r#"
            (function gap () Obj :no-merge)
            (relation Superconducting (Obj))
            (set (gap) (dfpt-eliashberg-eig (named "{label}")))
            (rule ((= g (gap)) (dfpt-pairing-unstable? g 1.0)) ((Superconducting g)))
            (run 1)
            "#
        ),
    )
    .unwrap();
    let gap_id = eg.value_to_base::<EHandle>(eg.lookup_function("gap", &[]).unwrap()).id;
    let sc = eg.parse_and_run_program(None, "(check (Superconducting (gap)))").is_ok();
    let lmax = backend.lock().unwrap().spectral_report_of(gap_id).unwrap().value;
    (sc, lmax, gap_id)
}

fn main() {
    println!("UGe2 — spin-triplet superconductivity coexisting with ferromagnetism, through egglog-dfpt.\n");
    let backend: BackendRef = Arc::new(Mutex::new(CpuBackend::new()));

    // --- pressure dome (a Phase-9 sweep: fresh context per pressure) ---------
    println!("Pressure sweep (SC where λ_max ≥ 1; FM where p < pc = {PC} GPa):\n");
    println!("   p(GPa)  λ_max   SC?    phase");
    let mut window: Vec<f64> = Vec::new();
    for i in 8..=17 {
        let p = i as f64 / 10.0;
        let (sc, lmax, _) = solve_at_pressure(&backend, p);
        let fm = p < PC;
        let phase = match (fm, sc) {
            (true, true) => "FM + SC (triplet)  <-- dome",
            (true, false) => "FM",
            (false, _) => "paramagnet",
        };
        if sc {
            window.push(p);
        }
        println!("   {p:>5.1}   {lmax:>4.2}   {:>4}   {phase}", if sc { "YES" } else { "no" });
    }
    println!(
        "\nSC dome ≈ [{:.1}, {:.1}] GPa — entirely inside the ferromagnetic phase (p < {PC}).\n",
        window.first().copied().unwrap_or(f64::NAN),
        window.last().copied().unwrap_or(f64::NAN),
    );

    // --- at the dome peak: triplet vs singlet, and why it must be triplet ----
    println!("At the dome peak (p = {PX} GPa):");
    let (sc_t, lmax_t, gap_t) = solve_at_pressure(&backend, PX); // triplet kernel
    assert!(sc_t, "triplet channel must superconduct at the peak");

    // The singlet channel at the same pressure: the FM exchange field Pauli-limits
    // it, K_singlet = [[0, t-h],[t-h, 0]] with leading eigenvector [1,1] (even).
    let (sc_s, lmax_s, gap_s) = {
        let t = lambda_of_p(PX);
        {
            let mut b = backend.lock().unwrap();
            let k = b.dense("K_singlet", 2, 2, &[0.0, t - H_EXCHANGE, t - H_EXCHANGE, 0.0]).unwrap();
            b.register_named("K_singlet", &k);
        }
        let mut eg = new_dfpt_egraph(backend.clone());
        eg.parse_and_run_program(
            None,
            r#"
            (function gs () Obj :no-merge)
            (relation Superconducting (Obj))
            (set (gs) (dfpt-eliashberg-eig (named "K_singlet")))
            (rule ((= g (gs)) (dfpt-pairing-unstable? g 1.0)) ((Superconducting g)))
            (run 1)
            "#,
        )
        .unwrap();
        let gs_id = eg.value_to_base::<EHandle>(eg.lookup_function("gs", &[]).unwrap()).id;
        let sc = eg.parse_and_run_program(None, "(check (Superconducting (gs)))").is_ok();
        let lmax = backend.lock().unwrap().spectral_report_of(gs_id).unwrap().value;
        (sc, lmax, gs_id)
    };

    // Parity of each gap: project onto even [1,1] (singlet) and odd [1,-1] (triplet).
    let mut b = backend.lock().unwrap();
    let even = b.dense("even", 2, 1, &[1.0, 1.0]).unwrap();
    let odd = b.dense("odd", 2, 1, &[1.0, -1.0]).unwrap();
    let eye = b.identity(2).unwrap();
    let parity = |b: &mut CpuBackend, gap_id: u64| -> &'static str {
        let g = b.handle_of(gap_id).unwrap();
        let se = b.eph_vertex(&even, &eye, &g).unwrap();
        let so = b.eph_vertex(&odd, &eye, &g).unwrap();
        if b.value_of(&so).norm > b.value_of(&se).norm { "ODD  (triplet, p-wave)" } else { "even (singlet)" }
    };
    let par_t = parity(&mut b, gap_t);
    let par_s = parity(&mut b, gap_s);

    println!("   triplet channel: λ_max = {lmax_t:.2}  -> {}   gap parity {par_t}", if sc_t { "SUPERCONDUCTS" } else { "no" });
    println!("   singlet channel: λ_max = {lmax_s:.2}  -> {}            gap parity {par_s}", if sc_s { "superconducts" } else { "Pauli-limited (no)" });
    println!("   (FM exchange field h = {H_EXCHANGE} suppresses the singlet below threshold)\n");

    assert!(!sc_s, "singlet must be Pauli-limited away in the FM phase");

    println!("==> egglog-dfpt finds UGe2: a SPIN-TRIPLET superconductor COEXISTING with");
    println!("    ferromagnetism, in a pressure window — the only surviving channel is the");
    println!("    odd-parity (triplet) one. Clause class: CONJECTURAL (unconventional, the");
    println!("    numerical Eliashberg path, no enclosure invested).");
}
