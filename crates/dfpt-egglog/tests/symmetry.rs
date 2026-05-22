use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::{new_dfpt_egraph, EHandle};
use std::sync::{Arc, Mutex};

// egglog derives a symmetry partner by the group action (D4) and the D9
// round-trip `apply(inverse S)(apply S psi) = psi` collapses numerically.
#[test]
fn egglog_symmetry_partner_and_roundtrip() {
    let backend = Arc::new(Mutex::new(CpuBackend::new()));
    let psi_norm = {
        let mut b = backend.lock().unwrap();
        let s = b.dense("S", 2, 2, &[0.0, 1.0, 1.0, 0.0]).unwrap(); // swap (unitary)
        let psi = b.dense("psi", 2, 1, &[1.0, 2.0]).unwrap();
        b.register_named("S", &s);
        b.register_named("psi", &psi);
        b.value_of(&psi).norm
    };

    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(
        None,
        r#"
        (function partner () Obj :no-merge)
        (function roundtrip () Obj :no-merge)
        (set (partner) (dfpt-apply-sym (named "S") (named "psi")))
        (set (roundtrip) (dfpt-apply-sym (dfpt-adjoint (named "S")) (partner)))
        "#,
    )
    .unwrap();

    let read = |name: &str| {
        let v = eg.lookup_function(name, &[]).expect("set");
        let h: EHandle = eg.value_to_base::<EHandle>(v);
        let b = backend.lock().unwrap();
        b.value_of(&b.handle_of(h.id).unwrap())
    };

    // Unitary preserves norm; partner is the group-action image, not a re-solve.
    assert!((read("partner").norm - psi_norm).abs() < 1e-12);
    // Round-trip recovers psi: first entry back to 1.0.
    assert!((read("roundtrip").real - 1.0).abs() < 1e-12);
}
