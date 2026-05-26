//! D-C C2: validate our plane-wave basis construction against a real `pw.x` run.
//!
//! Frozen reference — Quantum ESPRESSO `pw.x` (QE built at ~/q-e), FCC silicon:
//!   ibrav=2, celldm(1)=10.20 bohr, ecutwfc=12 Ry (=> ecutrho=48 Ry), Si.pz-vbc.UPF.
//!   reciprocal axes (units 2π/alat):  b1=(-1,-1,1)  b2=(1,1,1)  b3=(-1,1,-1)
//! pw.x reported:
//!   Dense (charge density) grid: 1459 G-vectors,  FFT dimensions (16,16,16)
//!   wavefunctions at Γ (k=0):    169 plane waves        (|G|² ≤ 12 Ry)
//!   total energy -15.614 Ry (the textbook Si LDA value; confirms a sane run)
//!
//! These integer counts depend ONLY on the lattice, the cutoff, and the QE Rydberg
//! convention `KE = |k+G|²` (not ½|k+G|²) with `ecutrho = 4·ecutwfc`. Reproducing them
//! pins those conventions; a factor-of-½ or missing-4× bug would give a different count.

use dfpt_backend::PlaneWaveBasis;
use std::f64::consts::PI;

// Si FCC reciprocal lattice in bohr⁻¹: (2π/alat) · b_cart, alat = 10.20 bohr.
fn si_recip() -> [[f64; 3]; 3] {
    let s = 2.0 * PI / 10.20;
    [
        [-s, -s, s],
        [s, s, s],
        [-s, s, -s],
    ]
}

#[test]
fn wavefunction_basis_size_matches_qe_at_gamma() {
    let basis = PlaneWaveBasis::new(si_recip(), [0.0, 0.0, 0.0], 12.0);
    assert_eq!(basis.len(), 169, "wavefunction PW count at Γ must match pw.x (169)");
}

#[test]
fn density_basis_size_matches_qe() {
    // Charge-density cutoff is 4× the wavefunction cutoff (norm-conserving convention).
    let basis = PlaneWaveBasis::new(si_recip(), [0.0, 0.0, 0.0], 48.0);
    assert_eq!(basis.len(), 1459, "density G-vector count must match pw.x (1459)");

    // FFT grid: our TIGHT minimum is 15³ (2·gmax+1, gmax=7, and 15=3·5 is QE-allowed).
    // QE's grid_set pads to 16³ from its cutoff-sphere projection; both are valid
    // 2,3,5-smooth grids holding all 1459 G-vectors. We pin the exact convention via
    // the G-count above, not QE's heuristic box size.
    let dims = basis.fft_dims();
    assert_eq!(dims, [15, 15, 15], "tight FFT grid (2·gmax+1, 2,3,5-smooth)");
    for d in dims {
        assert!(d >= 15, "grid must hold all density G (≥ 2·gmax+1 = 15)");
        assert!(d <= 16, "QE pads at most to 16 here (its anti-aliasing margin)");
    }
}

#[test]
fn kinetic_spectrum_starts_at_zero_and_is_the_free_electron_ladder() {
    // At Γ the kinetic operator is diag(|G|²); its lowest value is 0 (G=0) and the
    // next shell is the FCC nearest reciprocal vectors |b|² = 3·(2π/alat)².
    let basis = PlaneWaveBasis::new(si_recip(), [0.0, 0.0, 0.0], 12.0);
    let mut ke = basis.kinetic();
    ke.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!(ke[0].abs() < 1e-12, "lowest plane wave is G=0 with zero kinetic energy");
    let s = 2.0 * PI / 10.20;
    let shell1 = 3.0 * s * s; // |(±1,±1,±1)·(2π/alat)|² for the FCC reciprocal lattice
    assert!((ke[1] - shell1).abs() < 1e-9, "first shell must be |b|²={shell1}, got {}", ke[1]);
    // 8 vectors (±1,±1,±1) in the first shell at Γ.
    let n_shell1 = ke.iter().filter(|&&e| (e - shell1).abs() < 1e-9).count();
    assert_eq!(n_shell1, 8, "FCC first reciprocal shell has 8 vectors");
}
