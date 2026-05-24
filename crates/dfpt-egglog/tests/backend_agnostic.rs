//! D-A acceptance: the egglog binding drives a *type-erased* backend. We set up
//! leaves on the concrete CpuBackend, then hand the binding only a `DynBackend`
//! (`Arc<Mutex<dyn Backend + Send>>`). The binding computes through `Backend` trait
//! methods alone — it names no concrete backend, so a GPU/QE backend would slot in
//! the same way (D7).

use dfpt_backend::{Backend, CpuBackend};
use dfpt_egglog::{new_dfpt_egraph, DynBackend, EHandle};
use std::sync::{Arc, Mutex};

#[test]
fn binding_drives_a_dyn_backend() {
    let concrete: Arc<Mutex<CpuBackend>> = Arc::new(Mutex::new(CpuBackend::new()));
    {
        let mut b = concrete.lock().unwrap();
        let a = b.dense("A", 2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let bb = b.dense("B", 2, 2, &[5.0, 6.0, 7.0, 8.0]).unwrap();
        b.register_named("A", &a);
        b.register_named("B", &bb);
    }

    // Hand the binding ONLY the trait object — the concrete type is erased here.
    let erased: DynBackend = concrete.clone();
    let mut eg = new_dfpt_egraph(erased);
    eg.parse_and_run_program(
        None,
        r#"
        (function p () Obj :no-merge)
        (set (p) (dfpt-matmul (named "A") (named "B")))
        "#,
    )
    .unwrap();

    let p = eg.value_to_base::<EHandle>(eg.lookup_function("p", &[]).unwrap());
    // Read back through trait methods (handle_of / value_of are on the trait now).
    let val = {
        let b = concrete.lock().unwrap();
        let h = b.handle_of(p.id).expect("result live in store");
        b.value_of(&h).real
    };
    assert!((val - 19.0).abs() < 1e-9, "(A·B)[0,0] should be 19, got {val}");
}
