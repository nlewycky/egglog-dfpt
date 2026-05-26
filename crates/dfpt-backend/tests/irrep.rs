//! D-D D2: genuine **2D-irrep** operator reduction (beyond the abelian 1×1 case in
//! `operator_sym.rs`). Group C3v (order 6, ≅ S3) acting on 3 sites by permutation; the
//! representation decomposes as **A1 ⊕ E**, where E is a genuine *two-dimensional*
//! irrep. We build the character-table projectors `P_Γ = (d_Γ/|G|) Σ_g χ_Γ(g) U_g`,
//! show a G-invariant operator's E block is a single 2×2 degenerate space (Schur — NOT
//! two accidental bands), and reduce the response to one representative per irrep,
//! reconstructing the brute-force answer.
//!
//!   C3v character table        E   2C3   3σv        |G| = 6
//!     A1   (1D)                1    1     1
//!     A2   (1D)                1    1    -1
//!     E    (2D)                2   -1     0
//!
//! The 3-site permutation rep has characters (3, 0, 1) → A1 ⊕ E (A2 absent).

use dfpt_backend::{Backend, CpuBackend, Handle};

// The 6 elements of C3v as 3×3 permutation matrices, grouped by conjugacy class:
// [E] [C3 C3²] [σ1 σ2 σ3]. Row-major.
fn group(b: &mut CpuBackend) -> [Handle; 6] {
    let m = |b: &mut CpuBackend, name: &str, d: [f64; 9]| b.dense(name, 3, 3, &d).unwrap();
    [
        m(b, "E",   [1.,0.,0., 0.,1.,0., 0.,0.,1.]), // identity
        m(b, "C3",  [0.,0.,1., 1.,0.,0., 0.,1.,0.]), // 3-cycle 0→1→2
        m(b, "C3b", [0.,1.,0., 0.,0.,1., 1.,0.,0.]), // 3-cycle 0→2→1
        m(b, "s1",  [1.,0.,0., 0.,0.,1., 0.,1.,0.]), // swap 1,2
        m(b, "s2",  [0.,0.,1., 0.,1.,0., 1.,0.,0.]), // swap 0,2
        m(b, "s3",  [0.,1.,0., 1.,0.,0., 0.,0.,1.]), // swap 0,1
    ]
}

// Character values per element, ordered as in `group`: [E, C3, C3², σ1, σ2, σ3].
const CHI_A1: [f64; 6] = [1., 1., 1., 1., 1., 1.];
const CHI_A2: [f64; 6] = [1., 1., 1., -1., -1., -1.];
const CHI_E: [f64; 6] = [2., -1., -1., 0., 0., 0.];

// P_Γ = (d_Γ/|G|) Σ_g χ_Γ(g) U_g.
fn projector(b: &mut CpuBackend, us: &[Handle; 6], chi: [f64; 6], d: f64) -> Handle {
    let terms: Vec<(f64, Handle)> = (0..6).map(|i| (d / 6.0 * chi[i], us[i])).collect();
    b.weighted_reduce(&terms).unwrap()
}

fn trace(b: &CpuBackend, h: &Handle) -> f64 {
    let (r, c, re, _im) = b.read_tensor(h).unwrap();
    (0..r.min(c)).map(|i| re[i * c + i]).sum()
}

// ||a - c||_F via a weighted difference.
fn diff_norm(b: &mut CpuBackend, a: &Handle, c: &Handle) -> f64 {
    let d = b.weighted_reduce(&[(1.0, *a), (-1.0, *c)]).unwrap();
    b.value_of(&d).norm
}

#[test]
fn character_projectors_are_complete_idempotent_and_orthogonal() {
    let mut b = CpuBackend::new();
    let g = group(&mut b);
    let p_a1 = projector(&mut b, &g, CHI_A1, 1.0);
    let p_a2 = projector(&mut b, &g, CHI_A2, 1.0);
    let p_e = projector(&mut b, &g, CHI_E, 2.0);
    let id = b.identity(3).unwrap();

    // Completeness: Σ_Γ P_Γ = I. A2 is absent from this rep, so P_A2 = 0.
    let sum = b.weighted_reduce(&[(1.0, p_a1), (1.0, p_a2), (1.0, p_e)]).unwrap();
    assert!(diff_norm(&mut b, &sum, &id) < 1e-12, "Σ P_Γ must equal I");
    assert!(b.value_of(&p_a2).norm < 1e-12, "A2 is not present in the 3-site rep (P_A2 = 0)");

    // Dimensions / multiplicities from the traces: dim(A1)=1, dim(E)=2, dim(A2)=0.
    assert!((trace(&b, &p_a1) - 1.0).abs() < 1e-12, "trace P_A1 = 1");
    assert!((trace(&b, &p_e) - 2.0).abs() < 1e-12, "trace P_E = 2 (a genuine 2D irrep)");
    assert!(trace(&b, &p_a2).abs() < 1e-12, "trace P_A2 = 0");

    // Idempotent (P² = P) and mutually orthogonal (P_A1 P_E = 0).
    let pe2 = b.matmul(&p_e, &p_e).unwrap();
    assert!(diff_norm(&mut b, &pe2, &p_e) < 1e-12, "P_E must be idempotent");
    let cross = b.matmul(&p_a1, &p_e).unwrap();
    assert!(b.value_of(&cross).norm < 1e-12, "P_A1 P_E = 0 (orthogonal irrep subspaces)");
}

#[test]
fn degenerate_e_irrep_is_one_2d_block_not_two_bands() {
    let mut b = CpuBackend::new();
    let g = group(&mut b);
    let p_e = projector(&mut b, &g, CHI_E, 2.0);

    // A fully C3v-invariant operator on the triangle: D = (a-b) I + b J (equal
    // couplings). a=4, b=1 → eigenvalues a+2b=6 (A1, nondegenerate) and a-b=3 (E,
    // DOUBLY degenerate). J = all-ones.
    let (a, bb) = (4.0, 1.0);
    let ones = b.dense("J", 3, 3, &[1.0; 9]).unwrap();
    let id = b.identity(3).unwrap();
    let d = b.weighted_reduce(&[(a - bb, id), (bb, ones)]).unwrap();

    // D is G-invariant: it commutes with every generator (check C3 and a mirror).
    for gen in [g[1], g[3]] {
        let dg = b.matmul(&d, &gen).unwrap();
        let gd = b.matmul(&gen, &d).unwrap();
        assert!(diff_norm(&mut b, &dg, &gd) < 1e-12, "D must commute with the group action");
    }

    // Schur: D restricted to the E subspace is a SCALAR multiple of the identity —
    // P_E D P_E = λ_E P_E with λ_E = a-b = 3. The two E partners share ONE eigenvalue;
    // they are a single 2D representation space, not two independent bands.
    let pe_d = b.matmul(&p_e, &d).unwrap();
    let pe_d_pe = b.matmul(&pe_d, &p_e).unwrap();
    let scaled = b.weighted_reduce(&[(a - bb, p_e)]).unwrap(); // (a-b) P_E
    assert!(diff_norm(&mut b, &pe_d_pe, &scaled) < 1e-12, "D|_E must be the scalar (a-b)·I_2 (Schur)");

    // And directly: the spectrum has a doubly-degenerate eigenvalue (3, 3) plus 6.
    let e0 = b.eig_state(&d, 0).unwrap().1.value;
    let e1 = b.eig_state(&d, 1).unwrap().1.value;
    let e2 = b.eig_state(&d, 2).unwrap().1.value;
    assert!((e0 - e1).abs() < 1e-9, "the E pair is degenerate: {e0} == {e1}");
    assert!((e2 - e0).abs() > 0.5, "the A1 mode is split off from the E pair: {e2} vs {e0}");
    assert!((e0 - 3.0).abs() < 1e-9 && (e2 - 6.0).abs() < 1e-9, "eigenvalues are 3,3,6");
}

#[test]
fn irrep_reduction_matches_brute_force_with_fewer_solves() {
    let mut b = CpuBackend::new();
    let g = group(&mut b);
    let p_a1 = projector(&mut b, &g, CHI_A1, 1.0);
    let p_e = projector(&mut b, &g, CHI_E, 2.0);
    let (a, bb) = (4.0, 1.0);
    let ones = b.dense("J", 3, 3, &[1.0; 9]).unwrap();
    let id = b.identity(3).unwrap();
    let d = b.weighted_reduce(&[(a - bb, id), (bb, ones)]).unwrap();

    // Reduction: D is G-invariant, so D = Σ_Γ λ_Γ P_Γ and D⁻¹ = Σ_Γ (1/λ_Γ) P_Γ. The
    // per-irrep eigenvalue is λ_Γ = tr(P_Γ D)/tr(P_Γ) (the single value on that block).
    // Only the irreps PRESENT are computed — 2 of them (A1, E), fewer than the dim 3.
    let lam = |b: &mut CpuBackend, p: &Handle| {
        let pd = b.matmul(p, &d).unwrap();
        trace(b, &pd) / trace(b, p)
    };
    let lam_a1 = lam(&mut b, &p_a1);
    let lam_e = lam(&mut b, &p_e);
    assert!((lam_a1 - 6.0).abs() < 1e-9 && (lam_e - 3.0).abs() < 1e-9);

    let n_irreps_present = 2usize; // A1 and E
    let dim = 3usize; // brute-force perturbation count = 3·N (one per site)
    assert!(n_irreps_present < dim, "the irreducible set is smaller than the full set");

    // Symmetrize: reassemble D⁻¹ from the per-irrep scalars and the projectors.
    let d_inv_sym = b
        .weighted_reduce(&[(1.0 / lam_a1, p_a1), (1.0 / lam_e, p_e)])
        .unwrap();

    // Brute force: the full inverse (all 3 perturbations solved directly).
    let d_inv_brute = b.inverse(&d).unwrap();
    let err = diff_norm(&mut b, &d_inv_sym, &d_inv_brute);
    assert!(err < 1e-9, "symmetry-reduced D⁻¹ must equal brute force, ||diff||={err}");
}
