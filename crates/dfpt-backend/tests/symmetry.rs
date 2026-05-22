use dfpt_backend::{Backend, CpuBackend};

// S = swap (a real unitary, its own inverse). State partner S·psi, operator
// partner S·O·Sᴴ, and the group-action round-trip Sᴴ·(S·psi) = psi.
const SWAP: [f64; 4] = [0.0, 1.0, 1.0, 0.0];

#[test]
fn unitary_round_trip_recovers_state() {
    let mut b = CpuBackend::new();
    let s = b.dense("S", 2, 2, &SWAP).unwrap();
    let psi = b.dense("psi", 2, 1, &[1.0, 2.0]).unwrap();

    let sp = b.matmul(&s, &psi).unwrap(); // S psi = [2, 1]
    assert!((b.value_of(&sp).real - 2.0).abs() < 1e-12);

    let s_dag = b.adjoint(&s).unwrap();
    let back = b.matmul(&s_dag, &sp).unwrap(); // Sᴴ S psi = psi
    let diff = b.axpy((-1.0, 0.0), &psi, &back).unwrap();
    assert!(b.value_of(&diff).norm < 1e-12, "group action did not round-trip");
}

#[test]
fn operator_partner_is_similarity_transform() {
    let mut b = CpuBackend::new();
    let s = b.dense("S", 2, 2, &SWAP).unwrap();
    let o = b.dense("O", 2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();

    // S O Sᴴ with swap moves O[1,1] into [0,0] and preserves norm (similarity).
    let oc = b.conjugate(&s, &o).unwrap();
    let vc = b.value_of(&oc);
    let vo = b.value_of(&o);
    assert!((vc.real - 4.0).abs() < 1e-12, "(S O Sᴴ)[0,0] should be O[1,1]=4, got {}", vc.real);
    assert!((vc.norm - vo.norm).abs() < 1e-12, "similarity transform must preserve norm");
}
