//! Phase 4 (state-level, k-axis): orbit/star reduction picks an irreducible set,
//! and an egglog program solves the expensive eigenproblem *once per
//! representative* while the remaining star points are derived by the Seitz group
//! action (D4) — verified against a direct solve up to the gauge phase.

use dfpt_backend::{Backend, CpuBackend, Handle};
use dfpt_egglog::symmetry::{irreducible_set, k_of, mirror_action};
use dfpt_egglog::{new_dfpt_egraph, EHandle};
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

#[test]
fn glide_mesh_irreducible_set() {
    // N=4 mirror mesh: orbits {0}, {1,3}, {2} -> reps 0,1,2 with weights 1,2,1.
    let reps = irreducible_set(4, &[mirror_action(4)]);
    assert_eq!(reps, vec![(0, 1), (1, 2), (2, 1)]);
    assert_eq!(reps.iter().map(|(_, w)| w).sum::<usize>(), 4, "star weights tile the mesh");
    assert!(reps.len() < 4, "irreducible set must be smaller than the full mesh");
}

#[test]
fn no_symmetry_keeps_every_point() {
    let n = 5;
    let reps = irreducible_set(n, &[(0..n).collect()]); // identity generator only
    assert_eq!(reps.len(), n, "with no symmetry every point is its own representative");
    assert!(reps.iter().all(|&(_, w)| w == 1));
}

/// Glide-symmetric 1D plane-wave H(k) (same construction as the backend test):
/// V_d = (-1)^d V_{-d} for {mirror | tau=1/2}.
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

#[test]
fn egglog_solves_once_per_representative() {
    let backend = Arc::new(Mutex::new(CpuBackend::new()));
    let (n, nmax) = (4usize, 3i64);
    let reps = irreducible_set(n, &[mirror_action(n)]); // [(0,1),(1,2),(2,1)]

    // Register a glide-symmetric H(k) leaf for each representative k-point.
    {
        let mut b = backend.lock().unwrap();
        for &(j, _w) in &reps {
            let label = format!("H{j}");
            let h = glide_h(&mut b, &label, k_of(j, n), nmax, 1.0, 2.0);
            b.register_named(&label, &h);
        }
    }

    // egglog drives: eig-state on each representative, the 4th point (mirror
    // partner of point 1) derived by the group action — no extra solve.
    let mut eg = new_dfpt_egraph(backend.clone());
    let k1 = k_of(1, n);
    let prog = format!(
        r#"
        (function psi (i64) Obj :no-merge)
        (function partner3 () Obj :no-merge)
        (set (psi 0) (dfpt-eig-state (named "H0") 0))
        (set (psi 1) (dfpt-eig-state (named "H1") 0))
        (set (psi 2) (dfpt-eig-state (named "H2") 0))
        (set (psi 3) (dfpt-apply-seitz (psi 1) -1 0.5 {k1:?} 0 0))
        (set (partner3) (psi 3))
        "#
    );
    eg.parse_and_run_program(None, &prog).unwrap();

    let derived = {
        let b = backend.lock().unwrap();
        assert_eq!(b.kernel_calls("eig_state"), reps.len(), "one eigensolve per representative");
        assert_eq!(b.kernel_calls("apply_symmetry"), 1, "star point derived, not re-solved");
        let v = eg.lookup_function("partner3", &[]).expect("partner3 set");
        eg.value_to_base::<EHandle>(v)
    };

    // The derived partner is the genuine state at k_3: it overlaps a directly-solved
    // eigenstate of H(k_3) with unit magnitude (same nondegenerate state, up to the
    // gauge phase). This is the phase-sensitive correctness check on the reduction.
    {
        let mut b = backend.lock().unwrap();
        let hk3 = glide_h(&mut b, "H3direct", k_of(3, n), nmax, 1.0, 2.0);
        let (direct, _) = b.eig_state(&hk3, 0).unwrap();
        let dh = b.handle_of(derived.id).expect("derived partner live in store");
        let eye = b.identity((2 * nmax + 1) as usize).unwrap();
        let g = b.eph_vertex(&direct, &eye, &dh).unwrap();
        let overlap = b.value_of(&g).norm;
        assert!(
            (overlap - 1.0).abs() < 1e-7,
            "egglog-derived partner must match the direct solve up to phase; |overlap|={overlap}"
        );
    }
}
