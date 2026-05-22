use dfpt_backend::{Backend, CpuBackend};

// The weighted irreducible-set sum must equal the explicit full-mesh sum
// (the weight=1 oracle): rep r0 has star size 2, so weight 2 on r0 equals
// summing r0 twice over the full mesh.
#[test]
fn weighted_reduce_matches_full_mesh_oracle() {
    let mut b = CpuBackend::new();
    let r0 = b.dense("r0", 2, 1, &[1.0, 0.0]).unwrap();
    let r1 = b.dense("r1", 2, 1, &[0.0, 1.0]).unwrap();
    let r2 = b.dense("r2", 2, 1, &[1.0, 1.0]).unwrap();

    let weighted = b
        .weighted_reduce(&[(2.0, r0.clone()), (1.0, r1.clone()), (1.0, r2.clone())])
        .unwrap();
    let full_mesh = b
        .weighted_reduce(&[(1.0, r0.clone()), (1.0, r0.clone()), (1.0, r1), (1.0, r2)])
        .unwrap();

    let diff = b.axpy((-1.0, 0.0), &weighted, &full_mesh).unwrap();
    assert!(b.value_of(&diff).norm < 1e-12, "weighted IBZ sum != full-mesh oracle");
}

// g = <psi_out| dV |psi_in>: for psi_out=e0, psi_in=e1, this is dV[0,1].
#[test]
fn eph_vertex_picks_matrix_element() {
    let mut b = CpuBackend::new();
    let po = b.dense("po", 2, 1, &[1.0, 0.0]).unwrap();
    let pi = b.dense("pi", 2, 1, &[0.0, 1.0]).unwrap();
    let dv = b.dense("dV", 2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();

    let g = b.eph_vertex(&po, &dv, &pi).unwrap();
    let v = b.value_of(&g);
    assert_eq!((v.rows, v.cols), (1, 1));
    assert!((v.real - 2.0).abs() < 1e-12, "g should be dV[0,1]=2, got {}", v.real);
}
