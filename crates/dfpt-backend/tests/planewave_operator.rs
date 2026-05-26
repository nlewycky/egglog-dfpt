//! D-C C1: the plane-wave Hamiltonian operator. Kinetic part is diagonal in G
//! (`T = diag(|k+G|²)`); the **local potential** is applied matrix-free via the FFT
//! dual-space path (`apply_local_potential`): ψ(G) → ψ(r) → V(r)·ψ(r) → (Vψ)(G). The
//! decisive check is that this FFT path reproduces the explicit convolution operator
//! `V_{G,G'} = Ṽ(G−G')` built independently from the potential's known Fourier content
//! — the standard plane-wave way of applying a local potential, validated against the
//! analytic operator (not against itself).
//!
//! 1D grid, N = 7 reciprocal points, frequencies m = 0,1,2,3,−3,−2,−1 (FFT order), so
//! the kinetic ladder is |m|² = [0,1,4,9,9,4,1].

use dfpt_backend::{Backend, CpuBackend, Handle};
use std::f64::consts::PI;

const N: usize = 7;

fn cvec(b: &mut CpuBackend, name: &str, re: &[f64], im: &[f64]) -> Handle {
    b.dense_complex(name, re.len(), 1, re, im).unwrap()
}

// A potential V(r) = V0·cos(2π r/L) sampled on the N-point grid. Its only Fourier
// components are at m = ±1 with amplitude V0/2, so the convolution operator couples
// each G to its neighbours G±1 with V0/2 (a circulant tridiagonal-with-wrap).
fn cosine_potential(b: &mut CpuBackend, v0: f64) -> Handle {
    let data: Vec<f64> = (0..N).map(|j| v0 * (2.0 * PI * j as f64 / N as f64).cos()).collect();
    b.dense("V_r", N, 1, &data).unwrap()
}

// The analytic convolution operator for the cosine potential, built WITHOUT any FFT:
// V_conv[m,m'] = V0/2 when (m−m') ≡ ±1 (mod N), else 0.
fn analytic_convolution(b: &mut CpuBackend, v0: f64) -> Handle {
    let mut d = vec![0.0; N * N];
    for m in 0..N {
        for mp in 0..N {
            let dd = (m + N - mp) % N;
            if dd == 1 || dd == N - 1 {
                d[m * N + mp] = v0 / 2.0;
            }
        }
    }
    b.dense("V_conv_analytic", N, N, &d).unwrap()
}

fn diff_norm(b: &mut CpuBackend, x: &Handle, y: &Handle) -> f64 {
    let d = b.axpy((-1.0, 0.0), y, x).unwrap(); // x - y
    b.value_of(&d).norm
}

#[test]
fn fft_local_potential_equals_analytic_convolution_operator() {
    let mut b = CpuBackend::new();
    let v0 = 2.0;
    let v_r = cosine_potential(&mut b, v0);
    let v_conv = analytic_convolution(&mut b, v0);

    // A test wavefunction in the G basis (arbitrary complex coefficients).
    let psi = cvec(
        &mut b,
        "psi",
        &[1.0, -0.5, 0.3, 0.0, 0.2, -0.1, 0.4],
        &[0.0, 0.2, -0.3, 0.5, 0.0, 0.1, -0.2],
    );

    // Matrix-free FFT path vs the explicit (independently-built) convolution operator.
    let v_psi_fft = b.apply_local_potential(&psi, &v_r).unwrap();
    let v_psi_mat = b.matmul(&v_conv, &psi).unwrap();
    let err = diff_norm(&mut b, &v_psi_fft, &v_psi_mat);
    assert!(err < 1e-9, "FFT local-potential path must equal the analytic convolution operator, err={err}");
}

#[test]
fn constant_potential_is_a_scalar_shift() {
    // V(r) = V0 everywhere ⇒ Ṽ has only the G=0 component ⇒ the operator is V0·I.
    let mut b = CpuBackend::new();
    let v0 = 1.5;
    let v_const = b.dense("Vc", N, 1, &[v0; N]).unwrap();
    let psi = cvec(&mut b, "psi2", &[0.7, 0.1, -0.4, 0.2, 0.0, 0.3, -0.6], &[0.0; N]);
    let v_psi = b.apply_local_potential(&psi, &v_const).unwrap();
    let zero = b.dense_complex("z", N, 1, &[0.0; N], &[0.0; N]).unwrap();
    let scaled = b.axpy((v0, 0.0), &psi, &zero).unwrap(); // V0·psi + 0
    assert!(diff_norm(&mut b, &v_psi, &scaled) < 1e-9, "a constant local potential must act as V0·I");
}

#[test]
fn full_hamiltonian_is_hermitian_and_kinetic_only_gives_the_ladder() {
    let mut b = CpuBackend::new();

    // Kinetic operator T = diag(|m|²) on the FFT-ordered grid.
    let ke: Vec<f64> = (0..N)
        .map(|m| {
            let mc = if m <= N / 2 { m as i64 } else { m as i64 - N as i64 };
            (mc * mc) as f64
        })
        .collect();
    let ke_col = b.dense("ke", N, 1, &ke).unwrap();
    let t = b.diag(&ke_col).unwrap();

    // Kinetic-only: eigenvalues are the sorted ladder [0,1,1,4,4,9,9].
    let mut spectrum: Vec<f64> = (0..N).map(|band| b.eig_state(&t, band).unwrap().1.value).collect();
    spectrum.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let expect = [0.0, 1.0, 1.0, 4.0, 4.0, 9.0, 9.0];
    for (got, want) in spectrum.iter().zip(expect) {
        assert!((got - want).abs() < 1e-9, "kinetic ladder mismatch: {got} vs {want}");
    }

    // Full H = T + V (local potential assembled matrix-free from the FFT path), Hermitian.
    let v0 = 2.0;
    let v_r = cosine_potential(&mut b, v0);
    let basis: Vec<Handle> = (0..N)
        .map(|m| {
            let mut e = vec![0.0; N];
            e[m] = 1.0;
            let col = b.dense_complex(&format!("e{m}"), N, 1, &e, &[0.0; N]).unwrap();
            b.apply_local_potential(&col, &v_r).unwrap() // column m of V_conv
        })
        .collect();
    let v_op = b.hstack(&basis).unwrap();
    let h = b.add(&t, &v_op).unwrap();

    let hh = b.adjoint(&h).unwrap();
    assert!(diff_norm(&mut b, &h, &hh) < 1e-9, "the plane-wave H = T + V must be Hermitian");

    // Occupied states: the lowest n_occ eigenvalues are the filled bands. With the
    // cosine potential the ground state sits below the bare kinetic minimum (0).
    let n_occ = 2usize;
    let occ: Vec<f64> = (0..n_occ).map(|band| b.eig_state(&h, band).unwrap().1.value).collect();
    assert!(occ[0] < occ[1] + 1e-12 && occ[0] < 0.0, "occupied bands ordered; cosine V lowers the ground state ({occ:?})");
}
