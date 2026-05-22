use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::{new_dfpt_egraph, EHandle};
use std::sync::{Arc, Mutex};

#[rustfmt::skip]
const CHI0: [f64; 9] = [
    0.50, 0.10, 0.00,
    0.10, 0.40, 0.05,
    0.00, 0.05, 0.30,
];
const K_DIAG: [f64; 9] = [0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2];
const DVEXT: [f64; 3] = [1.0, 0.5, -0.3];

// An egglog program drives the backend-owned DFPT SCF solve on named leaves; the
// result must match the Dyson closed form computed directly through the backend.
#[test]
fn egglog_drives_dfpt_scf_to_dyson() {
    let backend = Arc::new(Mutex::new(CpuBackend::new()));

    let expected_norm = {
        let mut b = backend.lock().unwrap();
        let chi0 = b.dense("chi0", 3, 3, &CHI0).unwrap();
        let kk = b.dense("K", 3, 3, &K_DIAG).unwrap();
        let dvext = b.dense("dVext", 3, 1, &DVEXT).unwrap();
        // expose the leaves to egglog by name
        b.register_named("chi0", &chi0);
        b.register_named("K", &kk);
        b.register_named("dVext", &dvext);
        // Dyson: (I - chi0 K)^-1 chi0 dVext
        let id3 = b.identity(3).unwrap();
        let chi0k = b.matmul(&chi0, &kk).unwrap();
        let m = b.axpy((-1.0, 0.0), &chi0k, &id3).unwrap();
        let minv = b.inverse(&m).unwrap();
        let tmp = b.matmul(&chi0, &dvext).unwrap();
        let dyson = b.matmul(&minv, &tmp).unwrap();
        b.value_of(&dyson).norm
    };

    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(
        None,
        r#"
        (function result () Obj :no-merge)
        (set (result) (dfpt-scf (named "chi0") (named "K") (named "dVext")))
        "#,
    )
    .unwrap();

    let v = eg.lookup_function("result", &[]).expect("result was set");
    let h: EHandle = eg.value_to_base::<EHandle>(v);

    let got_norm = {
        let b = backend.lock().unwrap();
        let hh = b.handle_of(h.id).expect("handle live in backend store");
        b.value_of(&hh).norm
    };
    assert!(
        (got_norm - expected_norm).abs() < 1e-7,
        "egglog-driven SCF {got_norm} vs Dyson {expected_norm}"
    );
}

// A backend-decided predicate fact (D1b): egglog gates a relation on the
// backend's `converged` decision, never on a raw scalar.
#[test]
fn egglog_gates_on_converged_predicate() {
    let backend = Arc::new(Mutex::new(CpuBackend::new()));
    {
        let mut b = backend.lock().unwrap();
        let chi0 = b.dense("chi0", 3, 3, &CHI0).unwrap();
        let kk = b.dense("K", 3, 3, &K_DIAG).unwrap();
        let dvext = b.dense("dVext", 3, 1, &DVEXT).unwrap();
        b.register_named("chi0", &chi0);
        b.register_named("K", &kk);
        b.register_named("dVext", &dvext);
    }

    let mut eg = new_dfpt_egraph(backend.clone());
    eg.parse_and_run_program(
        None,
        r#"
        (function result () Obj :no-merge)
        (relation solved (Obj))
        (set (result) (dfpt-scf (named "chi0") (named "K") (named "dVext")))
        ; gate the `solved` fact on the backend's convergence decision (D1b)
        (rule ((= r (result)) (dfpt-converged? r)) ((solved r)))
        (run 1)
        (check (solved (result)))
        "#,
    )
    .expect("converged predicate should fire `solved`");
}
