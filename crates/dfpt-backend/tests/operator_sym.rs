//! Phase 4b (operator-level): symmetry reduces the *number* and *size* of the
//! expensive solves. Toy: a C4-symmetric (circulant) SPD Sternheimer-like operator
//! A on 4 sites. The 4 unit displacement perturbations form ONE orbit under C4, so
//! one representative solve + symmetrization (the group action on the solution)
//! rebuilds the full response — matching the brute-force all-4 inverse. In the
//! symmetry-adapted (DFT) basis A block-diagonalizes (Schur), each block smaller
//! than the full operator.

use dfpt_backend::{Backend, CpuBackend, Handle};

/// Cyclic-shift-by-`j` permutation matrix on `n` sites: (shift x)_i = x_{(i-j)%n}.
fn shift_matrix(b: &mut CpuBackend, label: &str, n: usize, j: usize) -> Handle {
    let mut data = vec![0.0; n * n];
    for i in 0..n {
        let k = (i + n - (j % n)) % n;
        data[i * n + k] = 1.0;
    }
    b.dense(label, n, n, &data).unwrap()
}

/// Circulant SPD operator with first row `[4, -1, 0.5, -1]` (C4-invariant).
fn circulant_a(b: &mut CpuBackend, n: usize) -> Handle {
    let row0 = [4.0, -1.0, 0.5, -1.0];
    let mut adata = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            adata[i * n + j] = row0[(i + n - j) % n];
        }
    }
    b.dense("A", n, n, &adata).unwrap()
}

#[test]
fn c4_orbit_reduction_matches_brute_force() {
    let mut b = CpuBackend::new();
    let n = 4usize;
    let a = circulant_a(&mut b, n);

    // One representative solve covers the whole size-4 orbit of perturbations.
    let e0 = b.dense("e0", n, 1, &[1.0, 0.0, 0.0, 0.0]).unwrap();
    let x0 = b.lu_solve(&a, &e0).unwrap();

    // Symmetrize: the other response columns are cyclic shifts of x0 (the group
    // action on the representative solution), assembled into the full response.
    let mut cols = vec![x0.clone()];
    for j in 1..n {
        let sj = shift_matrix(&mut b, &format!("S{j}"), n, j);
        cols.push(b.matmul(&sj, &x0).unwrap());
    }
    let r_sym = b.hstack(&cols).unwrap();

    // The count saving: a single expensive solve, not one per perturbation.
    assert_eq!(b.kernel_calls("lu_solve"), 1, "one representative solve for the size-4 orbit");

    // Brute-force oracle: the full inverse == solving all 4 perturbations directly.
    let r_brute = b.inverse(&a).unwrap();
    let diff = b.axpy((-1.0, 0.0), &r_brute, &r_sym).unwrap();
    let err = b.value_of(&diff).norm;
    assert!(err < 1e-9, "symmetrized response must equal brute force, ||diff||={err}");
}

#[test]
fn c4_symmetry_adapted_basis_block_diagonalizes() {
    let mut b = CpuBackend::new();
    let n = 4usize;
    let a = circulant_a(&mut b, n);

    // DFT (symmetry-adapted) basis F_{j,k} = (1/2) i^{j k}; i^m cycles 1,i,-1,-i.
    let pw = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
    let (mut fre, mut fim) = (vec![0.0; n * n], vec![0.0; n * n]);
    for j in 0..n {
        for k in 0..n {
            let (re, im) = pw[(j * k) % 4];
            fre[j * n + k] = 0.5 * re;
            fim[j * n + k] = 0.5 * im;
        }
    }
    let f = b.dense_complex("F", n, n, &fre, &fim).unwrap();

    // A_block = F^H A F.
    let af = b.matmul(&a, &f).unwrap();
    let fh = b.adjoint(&f).unwrap();
    let a_block = b.matmul(&fh, &af).unwrap();

    // The symmetry-adapted basis decouples A into 1x1 blocks (each smaller than the
    // full 4x4 operator): the off-block Frobenius norm vanishes.
    let off = b.block_offdiag_norm(&a_block, &[1, 1, 1, 1]).unwrap();
    let off_val = b.value_of(&off).real;
    assert!(off_val < 1e-9, "F^H A F must be block-diagonal, off-norm={off_val}");

    // Contrast: in the site basis A is genuinely coupled (nonzero off-diagonals),
    // so the block-diagonalization is doing real work, not trivially true.
    let off_site = b.block_offdiag_norm(&a, &[1, 1, 1, 1]).unwrap();
    assert!(b.value_of(&off_site).real > 0.1, "site-basis A is not already diagonal");
}
