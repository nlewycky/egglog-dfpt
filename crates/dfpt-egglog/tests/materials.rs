//! D-C validation: the pressure-aware materials model reproduces the frozen
//! literature reference — measured Tc (to basic-Allen-Dynes accuracy) and the
//! dynamical-stability pressures — through the real backend kernels.

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::materials::{Material, REFERENCE};

fn tc(b: &mut CpuBackend, m: &Material) -> f64 {
    let h = b.allen_dynes(m.lambda, m.mu, m.omega_log).unwrap();
    b.value_of(&h).real
}

/// Is `m` dynamically stable at pressure `p`? Decided by the real `dyn_stability`
/// kernel on the pressure-dependent phonon spectrum (the soft mode is the smallest
/// eigenvalue). Unique label per (material, pressure) — the spectrum is the data.
fn stable_at(b: &mut CpuBackend, m: &Material, p: f64) -> bool {
    let w = m.phonon_omega2(p);
    let label = format!("dyn_{}_{}", m.name, p as i64);
    let dynmat = b.dense(&label, 3, 3, &[w[0], 0.0, 0.0, 0.0, w[1], 0.0, 0.0, 0.0, w[2]]).unwrap();
    b.dyn_stability(&dynmat, 1e-9).unwrap().1.is_ok()
}

#[test]
fn model_reproduces_reference_tc() {
    let mut b = CpuBackend::new();
    for m in REFERENCE {
        if m.reference_tc.is_nan() {
            continue; // hypothetical design target — no measurement to match
        }
        let got = tc(&mut b, m);
        assert!(
            (got - m.reference_tc).abs() < 1.5,
            "{}: model Tc {got:.1} K vs reference {:.1} K",
            m.name,
            m.reference_tc
        );
    }
}

#[test]
fn dynamical_stability_tracks_critical_pressure() {
    let mut b = CpuBackend::new();
    let mgb2 = REFERENCE.iter().find(|m| m.name == "MgB2").unwrap();
    let lah10 = REFERENCE.iter().find(|m| m.name == "LaH10").unwrap();

    // MgB2 is ambient-stable (p_critical = 0).
    assert!(stable_at(&mut b, mgb2, 0.0), "MgB2 must be stable at ambient pressure");

    // LaH10 is unstable at low pressure, stable only above its critical pressure.
    assert!(!stable_at(&mut b, lah10, 10.0), "LaH10 must be unstable at 10 GPa (soft mode)");
    assert!(stable_at(&mut b, lah10, 170.0), "LaH10 must be stable at 170 GPa");
}

#[test]
fn the_room_temperature_low_pressure_corner_is_empty() {
    // The end goal: Tc >= 300 K AND stable at low pressure (<= 10 GPa). No reference
    // material occupies that corner — high Tc forces a hydrogen network, stable only
    // under high pressure.
    let mut b = CpuBackend::new();
    let low_p = 10.0;
    let usable: Vec<_> = REFERENCE
        .iter()
        .filter(|m| {
            let hot = if m.reference_tc.is_nan() { tc(&mut b, m) >= 300.0 } else { m.reference_tc >= 300.0 };
            hot && stable_at(&mut b, m, low_p)
        })
        .map(|m| m.name)
        .collect();
    assert!(usable.is_empty(), "unexpectedly found a low-pressure room-temp SC: {usable:?}");
}
