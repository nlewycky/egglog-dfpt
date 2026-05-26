//! D-G: the superfluid stiffness D_s = (1/N)Σ Re(conj(Δ_j)Δ_{j+1}) is the phase-
//! coherence observable that the bare pairing instability misses. Uniform phase ->
//! rigid condensate (D_s = |Δ|²); incoherent/winding phase -> preformed pairs /
//! pseudogap (D_s ≈ 0), pairing present but no phase order.

use dfpt_backend::{Backend, CpuBackend};

#[test]
fn stiffness_measures_phase_coherence() {
    let mut b = CpuBackend::new();

    // Uniform phase (a rigid condensate): Δ_j = 1 -> D_s = 1.
    let coherent = b.dense_complex("coh", 4, 1, &[1.0, 1.0, 1.0, 1.0], &[0.0, 0.0, 0.0, 0.0]).unwrap();
    let ds_c = b.superfluid_weight(&coherent).unwrap();
    assert!((b.value_of(&ds_c).real - 1.0).abs() < 1e-12, "uniform phase D_s should be 1");

    // Winding / incoherent phase Δ = [1, i, -1, -i]: |Δ_j| = 1 (pairing present) but
    // the phases do not lock -> D_s = 0 (no zero-twist rigidity). A pseudogap.
    let incoherent = b.dense_complex("inc", 4, 1, &[1.0, 0.0, -1.0, 0.0], &[0.0, 1.0, 0.0, -1.0]).unwrap();
    let ds_i = b.superfluid_weight(&incoherent).unwrap();
    assert!(b.value_of(&ds_i).real.abs() < 1e-12, "incoherent phase D_s should be ~0, got {}", b.value_of(&ds_i).real);

    // Both fields have the SAME local pairing amplitude (|Δ_j| = 1): the stiffness,
    // not the amplitude, is what separates a superconductor from a pseudogap.
    assert!((b.value_of(&coherent).norm - b.value_of(&incoherent).norm).abs() < 1e-12);
}
