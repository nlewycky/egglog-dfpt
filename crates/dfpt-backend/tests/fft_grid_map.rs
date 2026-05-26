//! D-C C2: the QE `nl`/`igk` FFT-grid index map — the convention that lets a sparse
//! plane-wave wavefunction be scattered onto the dense 3D FFT box, transformed to real
//! space, and gathered back. The decisive convention check is **injectivity**: at a
//! large-enough box each G lands in its own cell, but a too-small box folds two G onto
//! the same cell (aliasing) — the silent wrong-answer bug, and the reason the density
//! FFT grid must hold the full sphere. This generalizes the 1D `apply_local_potential`
//! to a real 3D system.

use dfpt_backend::{Backend, CpuBackend, Handle, PlaneWaveBasis};
use std::collections::HashSet;

// Simple-cubic reciprocal lattice (b = 1 along each axis), so Miller indices are the
// integer G components directly. ecut=4 keeps |G|² ≤ 4 ⇒ |nᵢ| ≤ 2, gmax=2 per axis.
fn basis() -> PlaneWaveBasis {
    PlaneWaveBasis::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0], 4.0)
}

// QE `nl` scatter as a (box × npw) selection matrix: column i is the unit vector at the
// FFT-box cell nl[i]. scatter = S·ψ, gather = Sᴴ·(box).
fn selection(b: &mut CpuBackend, nl: &[usize], box_size: usize) -> Handle {
    let npw = nl.len();
    let mut d = vec![0.0; box_size * npw];
    for (i, &cell) in nl.iter().enumerate() {
        d[cell * npw + i] = 1.0;
    }
    b.dense("S_sel", box_size, npw, &d).unwrap()
}

fn diff_norm(b: &mut CpuBackend, x: &Handle, y: &Handle) -> f64 {
    let d = b.axpy((-1.0, 0.0), y, x).unwrap();
    b.value_of(&d).norm
}

// Apply a local potential to ψ(G) via the full 3D dual-space path: scatter onto the
// FFT box, ifft3 → real space, multiply by V(r), fft3 → G-space, gather.
fn apply3d(b: &mut CpuBackend, psi: &Handle, v_box: &Handle, s: &Handle, sa: &Handle, dims: [usize; 3]) -> Handle {
    let box_v = b.matmul(s, psi).unwrap();
    let box_r = b.fft3(&box_v, dims, true).unwrap();
    let vdiag = b.diag(v_box).unwrap();
    let box_vr = b.matmul(&vdiag, &box_r).unwrap();
    let box_g = b.fft3(&box_vr, dims, false).unwrap();
    b.matmul(sa, &box_g).unwrap()
}

#[test]
fn fft_map_is_injective_at_adequate_dims_and_aliases_when_too_small() {
    let pw = basis();
    // gmax = 2 ⇒ the box must be ≥ 2·2+1 = 5 per axis to avoid aliasing.
    let ok = pw.fft_map([5, 5, 5]);
    let mut seen = HashSet::new();
    assert!(ok.iter().all(|&c| seen.insert(c)), "fft_map must be injective at adequate dims (no aliasing)");
    assert_eq!(ok.len(), pw.len());

    // A too-small box (4 < 5): G with nᵢ=+2 and nᵢ=−2 both fold to cell 2 → collision.
    let small = pw.fft_map([4, 4, 4]);
    let mut seen2 = HashSet::new();
    let aliases = !small.iter().all(|&c| seen2.insert(c));
    assert!(aliases, "a too-small FFT box must alias (the silent wrong-answer bug)");
}

#[test]
fn scatter_fft3_gather_round_trips() {
    let mut b = CpuBackend::new();
    let pw = basis();
    let dims = [5, 5, 5];
    let npw = pw.len();
    let box_size = dims[0] * dims[1] * dims[2];
    let nl = pw.fft_map(dims);
    let s = selection(&mut b, &nl, box_size);
    let sa = b.adjoint(&s).unwrap();

    // An arbitrary complex wavefunction in the G basis.
    let re: Vec<f64> = (0..npw).map(|i| (i as f64 * 0.3).sin()).collect();
    let im: Vec<f64> = (0..npw).map(|i| (i as f64 * 0.2 + 1.0).cos()).collect();
    let psi = b.dense_complex("psi", npw, 1, &re, &im).unwrap();

    // scatter → ifft3 → fft3 → gather must return ψ exactly (fft3∘ifft3 = id and the
    // map is injective so gather inverts scatter).
    let box_v = b.matmul(&s, &psi).unwrap();
    let box_r = b.fft3(&box_v, dims, true).unwrap();
    let box_g = b.fft3(&box_r, dims, false).unwrap();
    let psi_back = b.matmul(&sa, &box_g).unwrap();
    assert!(diff_norm(&mut b, &psi_back, &psi) < 1e-9, "scatter/ifft3/fft3/gather must round-trip");
}

#[test]
fn three_d_local_potential_is_a_scalar_shift_for_constant_v_and_hermitian_for_real_v() {
    let mut b = CpuBackend::new();
    let pw = basis();
    let dims = [5, 5, 5];
    let npw = pw.len();
    let box_size = dims[0] * dims[1] * dims[2];
    let nl = pw.fft_map(dims);
    let s = selection(&mut b, &nl, box_size);
    let sa = b.adjoint(&s).unwrap();

    // Constant V(r) = V0 ⇒ the operator is V0·I.
    let v0 = 1.7;
    let v_const = b.dense("Vc", box_size, 1, &vec![v0; box_size]).unwrap();
    let re: Vec<f64> = (0..npw).map(|i| (i as f64 * 0.5).cos()).collect();
    let psi = b.dense_complex("psi2", npw, 1, &re, &vec![0.0; npw]).unwrap();
    let v_psi = apply3d(&mut b, &psi, &v_const, &s, &sa, dims);
    let zero = b.dense_complex("z", npw, 1, &vec![0.0; npw], &vec![0.0; npw]).unwrap();
    let scaled = b.axpy((v0, 0.0), &psi, &zero).unwrap();
    assert!(diff_norm(&mut b, &v_psi, &scaled) < 1e-9, "constant 3D local potential must act as V0·I");

    // A REAL V(r) ⇒ the local-potential operator (assembled column-by-column) is
    // Hermitian. A wrong index map or FFT sign would break this.
    let v_box: Vec<f64> = (0..box_size).map(|j| 0.4 * (j as f64 * 0.11).cos() + 0.2).collect();
    let v_real = b.dense("Vr", box_size, 1, &v_box).unwrap();
    let cols: Vec<Handle> = (0..npw)
        .map(|i| {
            let mut e = vec![0.0; npw];
            e[i] = 1.0;
            let ei = b.dense_complex(&format!("e{i}"), npw, 1, &e, &vec![0.0; npw]).unwrap();
            apply3d(&mut b, &ei, &v_real, &s, &sa, dims)
        })
        .collect();
    let v_op = b.hstack(&cols).unwrap();
    let v_op_h = b.adjoint(&v_op).unwrap();
    assert!(diff_norm(&mut b, &v_op, &v_op_h) < 1e-9, "a real local potential must give a Hermitian operator");
}
