use dfpt_backend::{Backend, CpuBackend};

const EPS: f64 = 1e-12;

#[test]
fn scalar_add_value() {
    let mut b = CpuBackend::new();
    let one = b.scalar(1.0, 0.0).unwrap();
    let two = b.scalar(2.0, 0.0).unwrap();
    let three = b.add(&one, &two).unwrap();
    let v = b.value_of(&three);
    assert!(v.present == 1);
    assert!((v.real - 3.0).abs() < EPS, "got {}", v.real);
    assert!(v.imag.abs() < EPS);
}

#[test]
fn cse_same_id_kernel_runs_once() {
    // Phase-1 exit criterion: evaluating the same expression twice yields the
    // same id and invokes the kernel exactly once (D1 memoization).
    let mut b = CpuBackend::new();
    let one = b.scalar(1.0, 0.0).unwrap();
    let two = b.scalar(2.0, 0.0).unwrap();

    let r1 = b.add(&one, &two).unwrap();
    let r2 = b.add(&one, &two).unwrap();

    assert_eq!(r1.id(), r2.id(), "same operands must produce the same id");
    assert_eq!(b.kernel_calls("add"), 1, "add kernel must run once");
    assert!(b.cache_hits() >= 1, "second add must be a cache hit");
}

#[test]
fn scalar_identity_is_value() {
    // The literal scalar's identity is its value (CSE on constants).
    let mut b = CpuBackend::new();
    let a1 = b.scalar(2.5, -1.0).unwrap();
    let a2 = b.scalar(2.5, -1.0).unwrap();
    let a3 = b.scalar(2.5, 1.0).unwrap();
    assert_eq!(a1.id(), a2.id());
    assert_ne!(a1.id(), a3.id(), "different value => different identity");
}

#[test]
fn dense_matmul_and_solve() {
    let mut b = CpuBackend::new();
    // A = [[1,2],[3,4]], x_true = [5,6] => b_rhs = A x_true = [17, 39]
    let a = b.dense("A", 2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let x_true = b.dense("x", 2, 1, &[5.0, 6.0]).unwrap();
    let rhs = b.matmul(&a, &x_true).unwrap();
    let v0 = b.value_of(&rhs);
    assert_eq!((v0.rows, v0.cols), (2, 1));
    assert!((v0.real - 17.0).abs() < 1e-9, "first entry {}", v0.real);

    // Solve A x = rhs and check ||x - x_true|| ~ 0 via axpy(-1).
    let x = b.lu_solve(&a, &rhs).unwrap();
    let diff = b.axpy((-1.0, 0.0), &x_true, &x).unwrap();
    assert!(b.value_of(&diff).norm < 1e-9, "solve mismatch");
}

#[test]
fn lu_solve_rejects_singular_system() {
    // A singular A must be a reported error, never a silent inf/NaN solution.
    let mut b = CpuBackend::new();
    let singular = b.dense("Asing", 2, 2, &[1.0, 1.0, 1.0, 1.0]).unwrap();
    let rhs = b.dense("rhs", 2, 1, &[1.0, 2.0]).unwrap();
    assert!(b.lu_solve(&singular, &rhs).is_err(), "singular solve must error, not return garbage");
}

#[test]
fn inverse_times_self_is_identity() {
    let mut b = CpuBackend::new();
    let a = b.dense("M", 2, 2, &[4.0, 7.0, 2.0, 6.0]).unwrap();
    let inv = b.inverse(&a).unwrap();
    let prod = b.matmul(&a, &inv).unwrap();
    let id = b.identity(2).unwrap();
    let diff = b.axpy((-1.0, 0.0), &id, &prod).unwrap();
    assert!(b.value_of(&diff).norm < 1e-9, "A A^-1 != I");
}

#[test]
fn arena_grows_and_store_retains() {
    let mut b = CpuBackend::new();
    let base = b.arena_size();
    let one = b.scalar(11.0, 0.0).unwrap();
    let two = b.scalar(22.0, 0.0).unwrap();
    let _s = b.add(&one, &two).unwrap();
    assert!(b.arena_size() > base, "tensors should be live in the arena");

    // The store retains guards for caching even after handles drop; re-deriving
    // the same expression is a pure cache hit (kernel runs only once).
    drop((one, two, _s));
    let one = b.scalar(11.0, 0.0).unwrap();
    let two = b.scalar(22.0, 0.0).unwrap();
    let _s = b.add(&one, &two).unwrap();
    assert_eq!(b.kernel_calls("add"), 1, "store retained the cached result");
}

#[test]
fn backend_drop_is_clean() {
    // Exercises the RAII teardown path (ManagedTensor::drop -> dfpt_drop, then
    // ArenaOwner::drop -> dfpt_arena_free). Must not crash / double-free.
    let mut b = CpuBackend::new();
    let a = b.dense("A", 2, 2, &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let _p = b.matmul(&a, &a).unwrap();
    drop(b);
}
