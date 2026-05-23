//! Phase 10 (D7): the numerical boundary is swappable. A single backend-agnostic
//! orchestration routine, written once against the `DenseBackend` trait, runs
//! unchanged on the real Eigen CPU backend and the real cuBLAS GPU backend and
//! produces identical results. This is the property the whole design rests on —
//! "the same rules drive real numerics" — exercised across two genuinely different
//! implementations (host Eigen vs. device cuBLAS).
//!
//! Scope note: this uses a minimal dense contract, matching the plan's stated GPU
//! scope ("core dense kernels, enough to show the GPU path runs and agrees"). A
//! full `Backend`-trait GPU impl (cuFFT, cuSOLVER eigensolvers + certificates,
//! matrix-free Krylov) and a QE reference are the documented extension path; they
//! also need `Handle` decoupled from the CPU arena.

use dfpt_backend::{Backend, CpuBackend, Handle};
use dfpt_cuda::CudaBackend;

/// The common dense-kernel contract both backends satisfy. The handle type is an
/// associated type (CPU `Handle` with arena RAII vs. GPU `u64` device id), so the
/// orchestration never sees backend-specific lifetime details.
trait DenseBackend {
    type H: Clone;
    fn dense(&mut self, label: &str, rows: usize, cols: usize, data: &[f64]) -> Self::H;
    fn matmul(&mut self, a: &Self::H, b: &Self::H) -> Self::H;
    /// `alpha * x + y` (real alpha; both are real-valued here).
    fn axpy(&mut self, alpha: f64, x: &Self::H, y: &Self::H) -> Self::H;
    /// Element (0,0) and the Frobenius norm — the only things that cross back (D1b).
    fn summary(&self, h: &Self::H) -> (f64, f64);
}

impl DenseBackend for CpuBackend {
    type H = Handle;
    fn dense(&mut self, label: &str, rows: usize, cols: usize, data: &[f64]) -> Handle {
        Backend::dense(self, label, rows, cols, data).unwrap()
    }
    fn matmul(&mut self, a: &Handle, b: &Handle) -> Handle {
        Backend::matmul(self, a, b).unwrap()
    }
    fn axpy(&mut self, alpha: f64, x: &Handle, y: &Handle) -> Handle {
        Backend::axpy(self, (alpha, 0.0), x, y).unwrap()
    }
    fn summary(&self, h: &Handle) -> (f64, f64) {
        let s = Backend::value_of(self, h);
        (s.real, s.norm)
    }
}

impl DenseBackend for CudaBackend {
    type H = u64;
    fn dense(&mut self, _label: &str, rows: usize, cols: usize, data: &[f64]) -> u64 {
        // The GPU device arena is content-address-free; the label is a CPU-side
        // identity concern and is irrelevant here.
        CudaBackend::dense(self, rows, cols, data)
    }
    fn matmul(&mut self, a: &u64, b: &u64) -> u64 {
        CudaBackend::matmul(self, *a, *b)
    }
    fn axpy(&mut self, alpha: f64, x: &u64, y: &u64) -> u64 {
        CudaBackend::axpy(self, alpha, *x, *y)
    }
    fn summary(&self, h: &u64) -> (f64, f64) {
        let s = CudaBackend::value_of(self, *h);
        (s.real, s.norm)
    }
}

/// The orchestration: `A * B + C`. Written once, against the trait — no backend
/// specifics. (Stands in for the egglog-driven pipeline; the binding itself is
/// CpuBackend-specific because the GPU backend does not yet cover the full kernel
/// set, but the *numerical boundary* it calls through is exactly this.)
fn dense_pipeline<B: DenseBackend>(b: &mut B) -> (f64, f64) {
    let a = b.dense("A", 2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let bb = b.dense("B", 2, 2, &[5.0, 6.0, 7.0, 8.0]);
    let c = b.dense("C", 2, 2, &[1.0, 1.0, 1.0, 1.0]);
    let ab = b.matmul(&a, &bb); // [[19,22],[43,50]]
    let r = b.axpy(1.0, &ab, &c); // A*B + C = [[20,23],[44,51]]
    b.summary(&r)
}

#[test]
fn same_orchestration_agrees_on_cpu_and_gpu() {
    let (cpu_real, cpu_norm) = dense_pipeline(&mut CpuBackend::new());
    let (gpu_real, gpu_norm) = dense_pipeline(&mut CudaBackend::new());

    // The known answer pins both: (A*B + C)[0,0] = 20, ||.||_F = sqrt(5466).
    let expect_norm = (20.0f64.powi(2) + 23.0f64.powi(2) + 44.0f64.powi(2) + 51.0f64.powi(2)).sqrt();
    assert!((cpu_real - 20.0).abs() < 1e-9, "CPU (0,0) {cpu_real}");
    assert!((cpu_norm - expect_norm).abs() < 1e-9, "CPU norm {cpu_norm}");

    // ...and the two real backends agree to numerical tolerance (D7).
    assert!((cpu_real - gpu_real).abs() < 1e-9, "CPU {cpu_real} vs GPU {gpu_real}");
    assert!((cpu_norm - gpu_norm).abs() < 1e-9, "CPU {cpu_norm} vs GPU {gpu_norm}");
}
