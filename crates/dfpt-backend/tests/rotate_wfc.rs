//! D-C C2: the QE `rotate_wfc` Seitz gauge on a 3D plane-wave wavefunction — the
//! G→SG permutation plus the fractional-translation phase. This extends the 1D
//! Phase-4 nonsymmorphic guard (`tests/seitz.rs`) to a genuine 3D G-permutation: a
//! glide `{Mx | (0,0,½)}`-symmetric Hamiltonian commutes with the glide operator
//! **only when the fractional-translation phase is kept**. Dropping it (treating the
//! glide as a plain mirror `{Mx | 0}`) breaks the symmetry — the silent wrong-answer
//! bug `plan.md` §7 flags for the wavefunction symmetrization convention.

use dfpt_backend::{Backend, CpuBackend, Handle, PlaneWaveBasis};

// Simple-cubic basis (b = 1, Miller = integer G). k = (0, 0.1, 0): k_x = 0 so the
// mirror Mx fixes k (it's in the little group), and k_z = 0 keeps the glide phase a
// clean (-1)^{n3}.
const KFRAC: [f64; 3] = [0.0, 0.1, 0.0];
const DIMS: [usize; 3] = [5, 5, 5];

fn basis() -> PlaneWaveBasis {
    PlaneWaveBasis::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], KFRAC, 4.0)
}

fn selection(b: &mut CpuBackend, nl: &[usize], box_size: usize) -> Handle {
    let npw = nl.len();
    let mut d = vec![0.0; box_size * npw];
    for (i, &cell) in nl.iter().enumerate() {
        d[cell * npw + i] = 1.0;
    }
    b.dense("S_sel", box_size, npw, &d).unwrap()
}

// Glide-symmetric real potential V(r) = sin(2πx)·sin(2πz): invariant under the glide
// {Mx | (0,0,½)} (x→-x flips sin(2πx), z→z+½ flips sin(2πz); the two signs cancel) but
// NOT under the plain mirror {Mx | 0} (only the x-sign flips) — so it tells a glide
// from a mirror, exactly what the fractional-translation phase must encode.
fn glide_potential(b: &mut CpuBackend, box_size: usize) -> Handle {
    use std::f64::consts::PI;
    let mut v = vec![0.0; box_size];
    for i1 in 0..DIMS[0] {
        for i2 in 0..DIMS[1] {
            for i3 in 0..DIMS[2] {
                let x = i1 as f64 / DIMS[0] as f64;
                let z = i3 as f64 / DIMS[2] as f64;
                v[(i1 * DIMS[1] + i2) * DIMS[2] + i3] = (2.0 * PI * x).sin() * (2.0 * PI * z).sin();
            }
        }
    }
    b.dense("Vglide", box_size, 1, &v).unwrap()
}

fn apply3d(b: &mut CpuBackend, psi: &Handle, vdiag: &Handle, s: &Handle, sa: &Handle) -> Handle {
    let box_v = b.matmul(s, psi).unwrap();
    let box_r = b.fft3(&box_v, DIMS, true).unwrap();
    let box_vr = b.matmul(vdiag, &box_r).unwrap();
    let box_g = b.fft3(&box_vr, DIMS, false).unwrap();
    b.matmul(sa, &box_g).unwrap()
}

fn diff_norm(b: &mut CpuBackend, x: &Handle, y: &Handle) -> f64 {
    let d = b.axpy((-1.0, 0.0), y, x).unwrap();
    b.value_of(&d).norm
}

fn commutator_norm(b: &mut CpuBackend, u: &Handle, h: &Handle) -> f64 {
    let uh = b.matmul(u, h).unwrap();
    let hu = b.matmul(h, u).unwrap();
    diff_norm(b, &uh, &hu)
}

#[test]
fn seitz_operator_is_unitary_and_commutes_with_the_kinetic_operator() {
    let mut b = CpuBackend::new();
    let pw = basis();
    let n = pw.len();
    let mx = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let (re, im) = pw.seitz_matrix(mx, [0.0, 0.0, 0.5], KFRAC);
    let u = b.dense_complex("U_glide", n, n, &re, &im).unwrap();

    // Unitary: UᴴU = I.
    let uh = b.adjoint(&u).unwrap();
    let uhu = b.matmul(&uh, &u).unwrap();
    let id = b.identity(n).unwrap();
    assert!(diff_norm(&mut b, &uhu, &id) < 1e-9, "rotate_wfc operator must be unitary");

    // Commutes with the kinetic operator (the permutation preserves |k+G|²).
    let ke = pw.kinetic();
    let ke_col = b.dense("ke", n, 1, &ke).unwrap();
    let t = b.diag(&ke_col).unwrap();
    assert!(commutator_norm(&mut b, &u, &t) < 1e-9, "glide must commute with kinetic T");
}

#[test]
fn glide_symmetry_needs_the_fractional_translation_phase() {
    let mut b = CpuBackend::new();
    let pw = basis();
    let n = pw.len();
    let box_size = DIMS[0] * DIMS[1] * DIMS[2];
    let nl = pw.fft_map(DIMS);
    let s = selection(&mut b, &nl, box_size);
    let sa = b.adjoint(&s).unwrap();

    // H = T + V, with V the glide-symmetric potential (assembled column-by-column).
    let ke = pw.kinetic();
    let ke_col = b.dense("ke", n, 1, &ke).unwrap();
    let t = b.diag(&ke_col).unwrap();
    let v_box = glide_potential(&mut b, box_size);
    let vdiag = b.diag(&v_box).unwrap();
    let cols: Vec<Handle> = (0..n)
        .map(|i| {
            let mut e = vec![0.0; n];
            e[i] = 1.0;
            let ei = b.dense_complex(&format!("e{i}"), n, 1, &e, &vec![0.0; n]).unwrap();
            apply3d(&mut b, &ei, &vdiag, &s, &sa)
        })
        .collect();
    let v_op = b.hstack(&cols).unwrap();
    let h = b.add(&t, &v_op).unwrap();

    let mx = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]];
    // CORRECT: the glide carries the fractional-translation phase τ=(0,0,½).
    let (gre, gim) = pw.seitz_matrix(mx, [0.0, 0.0, 0.5], KFRAC);
    let u_glide = b.dense_complex("U_glide", n, n, &gre, &gim).unwrap();
    // WRONG: the plain mirror drops τ.
    let (mre, mim) = pw.seitz_matrix(mx, [0.0, 0.0, 0.0], KFRAC);
    let u_mirror = b.dense_complex("U_mirror", n, n, &mre, &mim).unwrap();

    let glide_comm = commutator_norm(&mut b, &u_glide, &h);
    let mirror_comm = commutator_norm(&mut b, &u_mirror, &h);
    assert!(glide_comm < 1e-9, "the glide (with phase) must commute with the glide-symmetric H: {glide_comm}");
    assert!(mirror_comm > 1e-3, "the plain mirror (phase dropped) must NOT commute — the phase is essential: {mirror_comm}");
}
