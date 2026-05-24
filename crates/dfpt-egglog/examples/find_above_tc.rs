//! "Find a superconductor above a given temperature" — a screen through egglog-dfpt.
//!
//! For a target T*, the system (i) computes each candidate's Tc on the SOUND
//! Allen-Dynes monotone path, (ii) gates `AboveTarget` on the backend's `Tc > T*`
//! decision (D1b), and (iii) knows the critical coupling λ*(T*) from the monotone
//! inversion — so it can say not just *which* materials clear T*, but *what λ* is
//! required to. As T* rises the winners thin out; at room temperature none of the
//! known candidates clear it (the real frontier).
//!
//! Run: cargo run -p dfpt-egglog --example find_above_tc

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::{new_dfpt_egraph, BackendRef, EHandle};
use std::sync::{Arc, Mutex};

struct Mat { name: &'static str, key: &'static str, lambda: f64, mu: f64, wlog: f64 }

// Representative electron-phonon parameters (basic Allen-Dynes; ω_log within each
// material's range so Tc lands near the measured value).
const MATERIALS: &[Mat] = &[
    Mat { name: "Al",    key: "al",    lambda: 0.43, mu: 0.10, wlog: 195.0 },
    Mat { name: "Pb",    key: "pb",    lambda: 1.55, mu: 0.10, wlog: 61.26 },
    Mat { name: "Nb",    key: "nb",    lambda: 1.00, mu: 0.10, wlog: 140.0 },
    Mat { name: "MgB2",  key: "mgb2",  lambda: 0.87, mu: 0.10, wlog: 660.0 },
    Mat { name: "H3S",   key: "h3s",   lambda: 2.00, mu: 0.10, wlog: 1300.0 },
    Mat { name: "LaH10", key: "lah10", lambda: 2.20, mu: 0.10, wlog: 1500.0 },
];

fn tc_program() -> String {
    let mut s = String::new();
    for m in MATERIALS {
        s.push_str(&format!("(function tc_{} () Obj :no-merge)\n", m.key));
        s.push_str(&format!("(set (tc_{}) (dfpt-allen-dynes-h (named \"lam_{}\") {:?} {:?}))\n", m.key, m.key, m.mu, m.wlog));
    }
    s
}

/// Screen: which candidates have Tc > target? Decided through egglog's
/// `dfpt-tc-above?` gate (the comparison is the backend's, D1b).
fn screen(backend: &BackendRef, target: f64) -> Vec<(&'static str, f64, bool)> {
    let mut eg = new_dfpt_egraph(backend.clone());
    let mut prog = tc_program();
    prog.push_str("(relation AboveTarget (Obj))\n");
    for m in MATERIALS {
        prog.push_str(&format!("(rule ((= t (tc_{})) (dfpt-tc-above? t {:?})) ((AboveTarget t)))\n", m.key, target));
    }
    prog.push_str("(run 1)\n");
    eg.parse_and_run_program(None, &prog).unwrap();

    let b = backend.lock().unwrap();
    MATERIALS.iter().map(|m| {
        let id = eg.value_to_base::<EHandle>(eg.lookup_function(&format!("tc_{}", m.key), &[]).unwrap()).id;
        let tc = b.value_of(&b.handle_of(id).unwrap()).real;
        let above = eg.parse_and_run_program(None, &format!("(check (AboveTarget (tc_{})))", m.key)).is_ok();
        (m.name, tc, above)
    }).collect()
}

fn main() {
    let backend: BackendRef = Arc::new(Mutex::new(CpuBackend::new()));
    {
        let mut b = backend.lock().unwrap();
        for m in MATERIALS {
            let lam = b.scalar(m.lambda, 0.0).unwrap(); // λ as a handle (stays opaque to egglog, D1b)
            b.register_named(&format!("lam_{}", m.key), &lam);
        }
    }

    println!("Candidate superconductors (Allen-Dynes Tc, sound monotone path):");
    for (name, tc, _) in screen(&backend, 0.0) {
        println!("  {name:<6} Tc = {tc:>6.1} K");
    }

    for &target in &[35.0_f64, 77.0, 200.0, 300.0] {
        // The sound critical coupling to clear T* at a hydride phonon scale (ω_log
        // = 1000 K): the monotone inversion tells the search what λ is required.
        let lstar = backend.lock().unwrap().allen_dynes_lambda_star(target, 0.10, 1000.0);
        let note = match lstar {
            Some(l) => format!("need λ ≥ {l:.2} (at ω_log = 1000 K)"),
            None => "unreachable for λ ≤ 10".to_string(),
        };
        let found: Vec<_> = screen(&backend, target).into_iter().filter(|(_, _, a)| *a).map(|(n, tc, _)| format!("{n} ({tc:.0} K)")).collect();
        let label = match target as i64 { 77 => " (liquid N2)", 300 => " (room temperature)", _ => "" };
        println!("\nAbove {target:.0} K{label}  —  {note}");
        if found.is_empty() {
            println!("  found: none of the candidates clear it");
        } else {
            println!("  found: {}", found.join(", "));
        }
    }

    println!("\nEach 'above T*' verdict is on the SOUND Allen-Dynes path; the critical λ* comes");
    println!("from the monotone inversion, so the screen can prune candidates that provably");
    println!("cannot reach T* before computing them.");
}
