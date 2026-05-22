//! Identity-layer separation + determinism (D1, plan §6).
//! - execution config (mix, max_iter) is excluded from identity;
//! - the same semantic object hashes to the same id across backend instances;
//! - representation context is part of identity (no silent cross-physics reuse);
//! - a quality upgrade recomputes and overwrites without tripping the divergence
//!   guard, landing on the same fixed point.

use dfpt_backend::{Backend, CpuBackend, ScfOpts};

fn matmul_id(b: &mut CpuBackend) -> u64 {
    let a = b.dense("A", 2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let bb = b.dense("B", 2, 2, &[5.0, 6.0, 7.0, 8.0]).unwrap();
    b.matmul(&a, &bb).unwrap().id()
}

#[test]
fn execution_config_excluded_from_identity() {
    // D1 layer 4: mix/max_iter change the iteration *path*, not the fixed point,
    // so they must not enter the result's identity. Same operands + same tol =>
    // same id, served from cache regardless of the differing exec config.
    let mut b = CpuBackend::new();
    let ah = b.dense("a", 1, 1, &[0.5]).unwrap();
    let uh = b.dense("U", 1, 1, &[0.8]).unwrap();
    let vh = b.dense("vext", 1, 1, &[2.0]).unwrap();

    let (x1, _) = b
        .solve_linear_scf(&ah, &uh, &vh, ScfOpts { mix: 1.0, max_iter: 1000, tol: 1e-10 })
        .unwrap();
    let (x2, _) = b
        .solve_linear_scf(&ah, &uh, &vh, ScfOpts { mix: 0.5, max_iter: 50, tol: 1e-10 })
        .unwrap();

    assert_eq!(x1.id(), x2.id(), "mix/max_iter must not change identity");
    assert_eq!(b.kernel_calls("scf_linear"), 1, "differing exec config still hits cache");
}

#[test]
fn determinism_same_id_across_instances() {
    // D1: handle hashing depends only on provenance + representation context, so
    // the same semantic object yields the same id across independent runs.
    let mut b1 = CpuBackend::new();
    let mut b2 = CpuBackend::new();
    assert_eq!(matmul_id(&mut b1), matmul_id(&mut b2), "same object => same id across runs");
}

#[test]
fn repr_context_separates_identity() {
    // D1 layer 2: representation context (pseudopotential, basis, gauge) is part of
    // identity. Different frames must NOT collide — the guard against silently
    // reusing an incompatible physics object.
    let mut paw = CpuBackend::new().with_repr_context(b"pseudo=PAW;basis=PW");
    let mut nc = CpuBackend::new().with_repr_context(b"pseudo=NC;basis=PW");
    let mut paw2 = CpuBackend::new().with_repr_context(b"pseudo=PAW;basis=PW");

    let id_paw = matmul_id(&mut paw);
    let id_nc = matmul_id(&mut nc);
    assert_ne!(id_paw, id_nc, "different repr context => different identity");
    assert_eq!(id_paw, matmul_id(&mut paw2), "same repr context reproduces the id");
}

#[test]
fn quality_upgrade_recomputes_consistently() {
    // D1 layer 3: a coarse solve then a finer one over the same SemanticId is a
    // quality upgrade — it recomputes (not a cache hit) and overwrites the cell.
    // The write-once divergence tripwire must not fire (the refined value agrees
    // with the coarse one), and both land on the analytic fixed point.
    let mut b = CpuBackend::new();
    let ah = b.dense("a", 1, 1, &[0.5]).unwrap();
    let uh = b.dense("U", 1, 1, &[0.8]).unwrap();
    let vh = b.dense("vext", 1, 1, &[2.0]).unwrap();

    let (_coarse, r1) = b
        .solve_linear_scf(&ah, &uh, &vh, ScfOpts { tol: 1e-2, ..Default::default() })
        .unwrap();
    assert!(r1.converged());

    let (fine, r2) = b
        .solve_linear_scf(&ah, &uh, &vh, ScfOpts { tol: 1e-12, ..Default::default() })
        .unwrap();
    assert!(r2.converged());
    assert!(r2.iterations > 0, "finer tol must trigger a real recompute");
    assert_eq!(b.kernel_calls("scf_linear"), 2, "coarse + upgrade = two solves");

    let n_star = 0.5 * 2.0 / (1.0 - 0.5 * 0.8); // a*vext / (1 - a*U)
    assert!((b.value_of(&fine).real - n_star).abs() < 1e-10, "upgrade missed the fixed point");
}
