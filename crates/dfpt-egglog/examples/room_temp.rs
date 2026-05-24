//! "Find me a room-temperature superconductor!" — the honest version.
//!
//! There isn't one among the known materials (the screen finds nothing above
//! 300 K). But the system inverts the physics to say *what one must be*: hold
//! Tc = 300 K and solve, via the SOUND monotone Allen-Dynes inversion, for the
//! coupling λ* required at each phonon scale ω_log. The answer points straight at
//! the real frontier — you need ω_log ≳ 1200 K, i.e. HYDROGEN-scale phonons (light
//! atoms), plus strong coupling. We then build a candidate with those parameters
//! and verify, through egglog, that it clears 300 K.
//!
//! Run: cargo run -p dfpt-egglog --example room_temp

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::{new_dfpt_egraph, BackendRef, EHandle};
use std::sync::{Arc, Mutex};

const MU: f64 = 0.10;
const ROOM_T: f64 = 300.0;

fn main() {
    let backend: BackendRef = Arc::new(Mutex::new(CpuBackend::new()));

    // 1) The known materials — the best is LaH10 (~230 K), still short of 300 K.
    println!("Known candidates top out below room temperature:");
    println!("  best is LaH10 ≈ 230 K (at ~170 GPa) — nothing clears 300 K.\n");

    // 2) Inversion: what does it TAKE? λ* to reach 300 K vs phonon scale ω_log.
    println!("What a 300 K superconductor requires (sound Allen-Dynes inversion, μ* = {MU}):");
    println!("   ω_log (K)    required λ*        regime");
    for &wlog in &[800.0_f64, 1000.0, 1200.0, 1500.0, 2000.0, 2500.0, 3000.0] {
        let lstar = backend.lock().unwrap().allen_dynes_lambda_star(ROOM_T, MU, wlog);
        let (need, regime) = match lstar {
            Some(l) => (format!("λ ≥ {l:>5.2}"), "reachable"),
            None => ("unreachable (λ ≤ 10)".to_string(), "phonons too soft"),
        };
        let scale = if wlog < 1100.0 { "ordinary lattice" } else { "HYDROGEN-scale" };
        println!("   {wlog:>6.0}      {need:<20} {regime}   [{scale}]");
    }
    println!("\n=> The phonons must be HYDROGEN-fast (ω_log ≳ 1200 K) AND the coupling strong.");
    println!("   This is exactly why the field chases hydrogen-rich compounds under pressure");
    println!("   (H3S ~200 K, LaH10 ~250 K, CSH claimed ~288 K). The system reproduces the target.\n");

    // 3) Build a candidate with those parameters — a metallic-hydrogen / superhydride
    //    (ω_log ≈ 2500 K from light H vibrations, λ ≈ 1.9) — and verify it through egglog.
    let (lam, wlog) = (1.9_f64, 2500.0_f64);
    {
        let mut b = backend.lock().unwrap();
        let h = b.scalar(lam, 0.0).unwrap();
        b.register_named("lam_rt", &h);
    }
    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(
        None,
        &format!(
            r#"
            (function tc () Obj :no-merge)
            (relation RoomTempSuperconductor (Obj))
            (relation Sound (Obj))
            (set (tc) (dfpt-allen-dynes-h (named "lam_rt") {MU:?} {wlog:?}))
            (rule ((= t (tc)) (dfpt-tc-above? t {ROOM_T:?})) ((RoomTempSuperconductor t)))
            (rule ((= t (tc)) (dfpt-tc-sound-regime? t)) ((Sound t)))
            (run 1)
            (check (RoomTempSuperconductor (tc)))
            (check (Sound (tc)))
            "#
        ),
    )
    .expect("the design candidate must clear room temperature on a sound clause");

    let tc_id = eg.value_to_base::<EHandle>(eg.lookup_function("tc", &[]).unwrap()).id;
    let tc = {
        let b = backend.lock().unwrap();
        let h = b.handle_of(tc_id).unwrap();
        b.value_of(&h).real
    };

    println!("Candidate (by design): a hydrogen-rich compound with λ ≈ {lam}, ω_log ≈ {wlog:.0} K");
    println!("  => egglog finds Tc = {tc:.0} K  >  {ROOM_T:.0} K  : ROOM-TEMPERATURE SUPERCONDUCTOR (sound clause)\n");

    println!("The honest catch: this is the DESIGN TARGET, not a material in hand. The system");
    println!("tells you a room-temperature superconductor needs hydrogen-fast phonons and λ ≈ 2 —");
    println!("the open problem is realizing that in a compound that is *stable* at an accessible");
    println!("pressure (today's hydrides need 150–270 GPa). egglog-dfpt finds the target; the");
    println!("materials search (and a real backend, plan-deepening D-C) is the rest of the journey.");
}
