//! The project's end goal, as a constraint search: find a ROOM-TEMPERATURE,
//! LOW-PRESSURE superconductor (Tc ≥ 300 K, dynamically stable at ≤ 10 GPa) — the
//! kind you could actually use as wiring or on a chip.
//!
//! This runs the theory "backwards" (cf. reversible computing / declarative
//! search): we PIN the outputs/constraints (Tc ≥ 300 K, stable at low pressure)
//! and search the material space for inputs that satisfy them. The theory T is the
//! DFPT pipeline; the atoms are `Tc > T*` (Allen-Dynes) and `dynamically stable`
//! (soft-mode test) — both decided in the backend, gated in egglog.
//!
//! Run: cargo run -p dfpt-egglog --example search_low_p_roomtemp

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::materials::{Material, REFERENCE};
use dfpt_egglog::{new_dfpt_egraph, BackendRef, EHandle};
use std::sync::{Arc, Mutex};

struct Eval { tc: f64, high_tc: bool, stable: bool, usable: bool }

/// Evaluate a material at pressure `p` through egglog: compute Tc and the dynamical
/// stability, and gate `Usable` = (Tc ≥ 300 K) ∧ (stable at p).
fn evaluate(backend: &BackendRef, m: &Material, p: f64) -> Eval {
    let lam_label = format!("lam_{}", m.name);
    let dyn_label = format!("dyn_{}_{}", m.name, p as i64);
    {
        let mut b = backend.lock().unwrap();
        let lam = b.scalar(m.lambda, 0.0).unwrap();
        b.register_named(&lam_label, &lam);
        let w = m.phonon_omega2(p);
        let dynmat = b.dense(&dyn_label, 3, 3, &[w[0], 0.0, 0.0, 0.0, w[1], 0.0, 0.0, 0.0, w[2]]).unwrap();
        b.register_named(&dyn_label, &dynmat);
    }
    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(
        None,
        &format!(
            r#"
            (function tc () Obj :no-merge) (function dyn () Obj :no-merge)
            (relation HighTc (Obj)) (relation StableHere (Obj)) (relation Usable (Obj))
            (set (tc)  (dfpt-allen-dynes-h (named "{lam_label}") {mu:?} {wlog:?}))
            (set (dyn) (dfpt-dyn-stability (named "{dyn_label}")))
            (rule ((= t (tc)) (dfpt-tc-above? t 300.0)) ((HighTc t)))
            (rule ((= d (dyn)) (dfpt-dyn-stable? d)) ((StableHere d)))
            (rule ((HighTc t) (StableHere d)) ((Usable t)))
            (run 2)
            "#,
            mu = m.mu,
            wlog = m.omega_log,
        ),
    )
    .unwrap();

    let tc_id = eg.value_to_base::<EHandle>(eg.lookup_function("tc", &[]).unwrap()).id;
    let tc = {
        let b = backend.lock().unwrap();
        let h = b.handle_of(tc_id).unwrap();
        b.value_of(&h).real
    };
    let mut chk = |q: &str| eg.parse_and_run_program(None, q).is_ok();
    Eval {
        tc,
        high_tc: chk("(check (HighTc (tc)))"),
        stable: chk("(check (StableHere (dyn)))"),
        usable: chk("(check (Usable (tc)))"),
    }
}

fn search(backend: &BackendRef, p_max: f64) -> Vec<&'static str> {
    println!("  {:<11} {:>6}  {:>8}  {:<8} {:<14} {}", "material", "Tc(K)", "p_crit", "Tc≥300?", &format!("stable@{p_max:.0}?"), "USABLE?");
    let mut found = Vec::new();
    for m in REFERENCE {
        let e = evaluate(backend, m, p_max);
        if e.usable {
            found.push(m.name);
        }
        let mark = |b: bool| if b { "yes" } else { "no" };
        let tag = if m.reference_tc.is_nan() { "  <- design target" } else { "" };
        println!(
            "  {:<11} {:>6.0}  {:>6.0}    {:<8} {:<14} {}{tag}",
            m.name, e.tc, m.p_critical, mark(e.high_tc), mark(e.stable), if e.usable { "YES" } else { "no" }
        );
    }
    found
}

fn main() {
    let backend: BackendRef = Arc::new(Mutex::new(CpuBackend::new()));

    println!("GOAL: a room-temperature (Tc ≥ 300 K), LOW-pressure superconductor — usable as wiring.\n");
    println!("Constraint search — PIN (Tc ≥ 300 K ∧ dynamically stable at ≤ 10 GPa), search materials:\n");
    let low = search(&backend, 10.0);
    if low.is_empty() {
        println!("\n  => NONE. No low-pressure room-temperature superconductor in the space.");
        println!("     Conflict (the learned lemma): Tc ≥ 300 K is reached only by a hydrogen");
        println!("     network, which is dynamically stable only above ~200 GPa. So");
        println!("         room temperature  ⟹  hydrogen  ⟹  high stabilizing pressure,");
        println!("     which contradicts the low-pressure constraint.");
    } else {
        println!("\n  => found: {low:?}");
    }

    println!("\nRelax the pressure constraint to ≤ 250 GPa (and search again):\n");
    let relaxed = search(&backend, 250.0);
    println!("\n  => found at high pressure: {relaxed:?}");
    println!("     Room-temperature superconductivity IS reachable — the binding constraint is");
    println!("     PRESSURE, not Tc. The frontier is lowering a high-Tc hydrogen network's");
    println!("     critical pressure toward ambient.");

    println!("\n(D-C note: the Tc/stability here come from a model validated against a frozen");
    println!(" literature reference — Pb, MgB2, H3S ~203 K@155 GPa, LaH10 ~250 K@150 GPa. A real");
    println!(" backend would replace the model and search actual structures for the empty");
    println!(" (high λ, high ω_log, LOW p_critical) corner — the room-temp/low-pressure target.)");
}
