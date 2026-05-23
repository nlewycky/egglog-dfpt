//! Phase 5: weighted reductions over the Phase-4 irreducible set. Full-BZ
//! quantities are reconstructed from representatives and validated against an
//! explicit full-mesh oracle (weights all 1). Two flavors:
//!   - a scalar-invariant sum (band energy) -> simple star-weighted reduce;
//!   - a transforming tensor (density matrix) -> symmetrize the representative via
//!     the group action, then reduce.
//! Plus the incrementality seam (D6/Phase 9): delta-maintain a sum in O(1) terms.
//! The expensive solve runs once per representative; the rest are cache hits or
//! cheap group-action derivations.

use dfpt_backend::{Backend, CpuBackend, Handle};
use dfpt_egglog::symmetry::{irreducible_set, k_of, mirror_action};
use std::f64::consts::PI;

/// Glide-symmetric 1D plane-wave H(k) (V_d = (-1)^d V_{-d} for {mirror|tau=1/2}).
fn glide_h(b: &mut CpuBackend, label: &str, k: f64, nmax: i64, a: f64, bb: f64) -> Handle {
    let n = (2 * nmax + 1) as usize;
    let two_pi = 2.0 * PI;
    let mut re = vec![0.0f64; n * n];
    let mut im = vec![0.0f64; n * n];
    for i in 0..n {
        for ip in 0..n {
            let (m, mp) = (i as i64 - nmax, ip as i64 - nmax);
            let idx = i * n + ip;
            match m - mp {
                0 => {
                    let g = k + two_pi * (m as f64);
                    re[idx] = 0.5 * g * g;
                }
                1 => im[idx] = -bb / 2.0,
                -1 => im[idx] = bb / 2.0,
                2 | -2 => re[idx] = a / 2.0,
                _ => {}
            }
        }
    }
    b.dense_complex(label, n, n, &re, &im).unwrap()
}

/// Rank-1 density matrix psi psi^H = matmul(psi, adjoint(psi)).
fn outer(b: &mut CpuBackend, psi: &Handle) -> Handle {
    let ad = b.adjoint(psi).unwrap();
    b.matmul(psi, &ad).unwrap()
}

const NMAX: i64 = 3;
const A: f64 = 1.0;
const B: f64 = 2.0;

#[test]
fn weighted_band_energy_matches_full_mesh_oracle() {
    let mut b = CpuBackend::new();
    let n = 4usize;
    let reps = irreducible_set(n, &[mirror_action(n)]); // [(0,1),(1,2),(2,1)]

    // --- symmetry path: solve only representatives, weight by star size ---
    let mut sym_terms: Vec<(f64, Handle)> = Vec::new();
    for &(j, w) in &reps {
        let h = glide_h(&mut b, &format!("Hs{j}"), k_of(j, n), NMAX, A, B);
        let (_v, rep) = b.eig_state(&h, 0).unwrap();
        let eps = b.scalar(rep.value, 0.0).unwrap();
        sym_terms.push((w as f64, eps));
    }
    let e_sym = b.weighted_reduce(&sym_terms).unwrap();
    let sym_solves = b.kernel_calls("eig_state");
    assert_eq!(sym_solves, reps.len(), "symmetry path solves once per representative");

    // --- oracle: explicit sum over the full mesh (weights all 1) ---
    let mut full_terms: Vec<(f64, Handle)> = Vec::new();
    for j in 0..n {
        let h = glide_h(&mut b, &format!("Ho{j}"), k_of(j, n), NMAX, A, B);
        let (_v, rep) = b.eig_state(&h, 0).unwrap();
        let eps = b.scalar(rep.value, 0.0).unwrap();
        full_terms.push((1.0, eps));
    }
    let e_full = b.weighted_reduce(&full_terms).unwrap();
    assert_eq!(b.kernel_calls("eig_state") - sym_solves, n, "oracle solves the whole mesh");

    let de = (b.value_of(&e_sym).real - b.value_of(&e_full).real).abs();
    assert!(de < 1e-9, "weighted IBZ band energy != full-mesh oracle (|d|={de})");
    assert!(reps.len() < n, "and the irreducible set is genuinely smaller than the mesh");
}

#[test]
fn density_matrix_reduction_matches_full_mesh_oracle() {
    let mut b = CpuBackend::new();
    let n = 4usize;
    let reps = irreducible_set(n, &[mirror_action(n)]);

    // --- symmetry path: psi at reps only; star partners by the group action ---
    let mut sym_terms: Vec<(f64, Handle)> = Vec::new();
    for &(j, w) in &reps {
        let h = glide_h(&mut b, &format!("Ds{j}"), k_of(j, n), NMAX, A, B);
        let (psi, _) = b.eig_state(&h, 0).unwrap();
        let rho = outer(&mut b, &psi);
        sym_terms.push((1.0, rho));
        if w == 2 {
            // partner at -k via the Seitz action (tau=1/2); rho is phase-invariant.
            let partner = b.apply_symmetry(&psi, -1, 0.5, k_of(j, n), false, 0).unwrap();
            let rho_p = outer(&mut b, &partner);
            sym_terms.push((1.0, rho_p));
        }
    }
    let rho_sym = b.weighted_reduce(&sym_terms).unwrap();
    let sym_solves = b.kernel_calls("eig_state");
    assert_eq!(sym_solves, reps.len(), "density reduction solves once per representative");

    // --- oracle: psi psi^H summed over the explicit full mesh ---
    let mut full_terms: Vec<(f64, Handle)> = Vec::new();
    for j in 0..n {
        let h = glide_h(&mut b, &format!("Do{j}"), k_of(j, n), NMAX, A, B);
        let (psi, _) = b.eig_state(&h, 0).unwrap();
        let rho = outer(&mut b, &psi);
        full_terms.push((1.0, rho));
    }
    let rho_oracle = b.weighted_reduce(&full_terms).unwrap();
    assert_eq!(b.kernel_calls("eig_state") - sym_solves, n, "oracle solves the whole mesh");

    let diff = b.axpy((-1.0, 0.0), &rho_oracle, &rho_sym).unwrap();
    let err = b.value_of(&diff).norm;
    assert!(err < 1e-9, "symmetrized density matrix != full-mesh oracle (||diff||={err})");
}

#[test]
fn delta_maintained_sum_is_value_equal_but_provenance_distinct() {
    // Incrementality seam (D6, exploited in Phase 9): one representative's
    // contribution changes. Because + is a group, the new total is old - old_term +
    // new_term in O(1) reduce terms, value-equal to a fresh O(N) re-sum. The handle
    // differs (distinct provenance), which is fine under D1b.
    let mut b = CpuBackend::new();
    let r0 = b.dense("r0", 2, 1, &[1.0, 0.5]).unwrap();
    let r1 = b.dense("r1", 2, 1, &[0.0, 1.0]).unwrap();
    let r2 = b.dense("r2", 2, 1, &[2.0, -1.0]).unwrap();
    let r1_new = b.dense("r1_new", 2, 1, &[3.0, 0.25]).unwrap();

    let old_sum = b.weighted_reduce(&[(1.0, r0.clone()), (1.0, r1.clone()), (1.0, r2.clone())]).unwrap();

    // Fresh full re-sum with the updated term (the O(N) baseline).
    let fresh = b.weighted_reduce(&[(1.0, r0.clone()), (1.0, r1_new.clone()), (1.0, r2.clone())]).unwrap();

    // Delta maintenance: old - r1 + r1_new (O(1) terms regardless of N).
    let delta = b
        .weighted_reduce(&[(1.0, old_sum.clone()), (-1.0, r1.clone()), (1.0, r1_new.clone())])
        .unwrap();

    let err = {
        let d = b.axpy((-1.0, 0.0), &fresh, &delta).unwrap();
        b.value_of(&d).norm
    };
    assert!(err < 1e-12, "delta-maintained sum must be value-equal to a fresh re-sum (||diff||={err})");
    assert_ne!(delta.id(), fresh.id(), "delta result is provenance-distinct from the fresh sum (D1b)");
}
