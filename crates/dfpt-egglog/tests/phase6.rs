//! Phase 6: the electron-phonon vertex g = <psi_{m,k+q}| dV |psi_{n,k}> derived
//! through the dependency graph — ground-state wavefunctions (eig_state, Phase 4)
//! and the DFPT potential response dV = diag(dV_ext + K.drho) (solve_linear_scf,
//! Phase 3). Tested against an analytic value and an independent contraction; the
//! vertex's content-hash provenance links it to its DFPT inputs; and the whole
//! chain is also derived inside egglog.

use dfpt_backend::{Backend, CpuBackend, Handle, ScfOpts};
use dfpt_egglog::{new_dfpt_egraph, EHandle};
use std::sync::{Arc, Mutex};

/// Self-consistent potential response dV = dV_ext + K.drho, with drho from the
/// DFPT (Dyson) solve. For chi0 = a I, K = b I: drho = a v/(1-ab), so
/// dV = v/(1-ab) componentwise.
fn dfpt_dv(b: &mut CpuBackend, chi0: &Handle, kk: &Handle, vext: &Handle) -> Handle {
    let (drho, rep) = b
        .solve_linear_scf(chi0, kk, vext, ScfOpts { tol: 1e-12, ..Default::default() })
        .unwrap();
    assert!(rep.converged(), "DFPT response must converge");
    let kdrho = b.matmul(kk, &drho).unwrap();
    b.axpy((1.0, 0.0), &kdrho, vext).unwrap() // K.drho + dV_ext
}

#[test]
fn vertex_matches_analytic_closed_form() {
    // chi0 = 0.5 I, K = 0.4 I, dV_ext = [2, 1]; 1 - ab = 0.8, so dV = [2.5, 1.25].
    // psi_out = [1,1], psi_in = [1,2] => g = 1*2.5*1 + 1*1.25*2 = 5.0.
    let mut b = CpuBackend::new();
    let chi0 = b.dense("chi0", 2, 2, &[0.5, 0.0, 0.0, 0.5]).unwrap();
    let kk = b.dense("K", 2, 2, &[0.4, 0.0, 0.0, 0.4]).unwrap();
    let vext = b.dense("dVext", 2, 1, &[2.0, 1.0]).unwrap();

    let dv = dfpt_dv(&mut b, &chi0, &kk, &vext);
    let dvop = b.diag(&dv).unwrap();
    let po = b.dense("po", 2, 1, &[1.0, 1.0]).unwrap();
    let pi = b.dense("pi", 2, 1, &[1.0, 2.0]).unwrap();
    let g = b.eph_vertex(&po, &dvop, &pi).unwrap();

    assert!((b.value_of(&g).real - 5.0).abs() < 1e-9, "vertex {} != analytic 5.0", b.value_of(&g).real);
}

#[test]
fn vertex_matches_reference_contraction_and_tracks_provenance() {
    let mut b = CpuBackend::new();

    // Ground-state wavefunctions at k and k+q (eigenstates of two site-basis H).
    let hk = b.dense("Hk", 3, 3, &[0.0, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 1.0, 1.0]).unwrap();
    let (pi, _) = b.eig_state(&hk, 0).unwrap(); // psi_{n,k}
    let hkq = b.dense("Hkq", 3, 3, &[1.0, 0.2, 0.0, 0.2, 0.0, 0.3, 0.0, 0.3, 0.5]).unwrap();
    let (po, _) = b.eig_state(&hkq, 0).unwrap(); // psi_{m,k+q}

    // DFPT potential response.
    let chi0 = b.dense("chi0", 3, 3, &[0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5]).unwrap();
    let kk = b.dense("K", 3, 3, &[0.4, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.4]).unwrap();
    let vext = b.dense("dVext", 3, 1, &[2.0, 1.0, -0.5]).unwrap();
    let dv = dfpt_dv(&mut b, &chi0, &kk, &vext);
    let dvop = b.diag(&dv).unwrap();

    let g = b.eph_vertex(&po, &dvop, &pi).unwrap();

    // Independent reference: the Hadamard contraction <psi_out| (dv .* psi_in)>,
    // a different code path from the diag-matrix product the vertex uses.
    let tmp = b.mul(&dv, &pi).unwrap();
    let ad = b.adjoint(&po).unwrap();
    let g_ref = b.matmul(&ad, &tmp).unwrap();
    let diff = b.axpy((-1.0, 0.0), &g_ref, &g).unwrap();
    assert!(b.value_of(&diff).norm < 1e-9, "vertex != reference contraction");

    // Provenance: identical inputs -> identical vertex (CSE), kernel runs once.
    let g2 = b.eph_vertex(&po, &dvop, &pi).unwrap();
    assert_eq!(g.id(), g2.id(), "same inputs must give the same vertex handle");
    assert_eq!(b.kernel_calls("eph_vertex"), 1, "vertex memoized by content hash");

    // ...and the vertex id transitively depends on its DFPT input: change dV_ext
    // and the whole chain re-hashes to a different vertex.
    let vext2 = b.dense("dVext2", 3, 1, &[1.0, 1.0, 1.0]).unwrap();
    let dv2 = dfpt_dv(&mut b, &chi0, &kk, &vext2);
    let dvop2 = b.diag(&dv2).unwrap();
    let g_other = b.eph_vertex(&po, &dvop2, &pi).unwrap();
    assert_ne!(g.id(), g_other.id(), "vertex provenance must track its DFPT input");
}

#[test]
fn egglog_derives_vertex_through_the_dependency_graph() {
    let backend = Arc::new(Mutex::new(CpuBackend::new()));
    {
        let mut b = backend.lock().unwrap();
        let chi0 = b.dense("chi0", 2, 2, &[0.5, 0.0, 0.0, 0.5]).unwrap();
        let kk = b.dense("K", 2, 2, &[0.4, 0.0, 0.0, 0.4]).unwrap();
        let vext = b.dense("dVext", 2, 1, &[2.0, 1.0]).unwrap();
        let po = b.dense("psi_out", 2, 1, &[1.0, 1.0]).unwrap();
        let pi = b.dense("psi_in", 2, 1, &[1.0, 2.0]).unwrap();
        b.register_named("chi0", &chi0);
        b.register_named("K", &kk);
        b.register_named("dVext", &vext);
        b.register_named("psi_out", &po);
        b.register_named("psi_in", &pi);
    }

    // The e-ph vertex emerges from the full chain: DFPT solve -> potential response
    // -> local operator -> contraction with the ground-state wavefunctions.
    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(
        None,
        r#"
        (function drho () Obj :no-merge)
        (function dv   () Obj :no-merge)
        (function dvop () Obj :no-merge)
        (function g    () Obj :no-merge)
        (set (drho) (dfpt-scf (named "chi0") (named "K") (named "dVext")))
        (set (dv)   (dfpt-add (named "dVext") (dfpt-matmul (named "K") (drho))))
        (set (dvop) (dfpt-diag (dv)))
        (set (g)    (dfpt-eph-vertex (named "psi_out") (dvop) (named "psi_in")))
        "#,
    )
    .unwrap();

    let v = eg.lookup_function("g", &[]).expect("g set");
    let h: EHandle = eg.value_to_base::<EHandle>(v);
    let val = {
        let b = backend.lock().unwrap();
        b.value_of(&b.handle_of(h.id).expect("vertex live in store")).real
    };
    assert!((val - 5.0).abs() < 1e-9, "egglog-derived e-ph vertex should be 5.0, got {val}");
}
