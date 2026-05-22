//! GPU backend (cuBLAS) for the DFPT kernels — a second implementation behind the
//! engine-agnostic numerical boundary (D7). Tensors live in device memory keyed
//! by id; only scalar summaries cross to the host (D1b).
//!
//! Scope: the core dense kernels (upload, matmul, axpy, value_of), enough to show
//! the GPU path runs on real hardware and agrees with the CPU/Eigen reference.
//! The remaining kernels (matrix-free Krylov via cuBLAS, cuFFT, cuSOLVER
//! eigensolvers + certificates) extend the same device-arena + FFI pattern.

use std::os::raw::c_void;

extern "C" {
    fn dfpt_cuda_new() -> *mut c_void;
    fn dfpt_cuda_free(arena: *mut c_void);
    fn dfpt_cuda_dense(arena: *mut c_void, rows: i64, cols: i64, rowmajor: *const f64) -> u64;
    fn dfpt_cuda_matmul(arena: *mut c_void, a: u64, b: u64) -> u64;
    fn dfpt_cuda_axpy(arena: *mut c_void, alpha: f64, x: u64, y: u64) -> u64;
    fn dfpt_cuda_value_of(arena: *mut c_void, id: u64, out_real: *mut f64, out_norm: *mut f64);
}

/// Scalar-only view of a device tensor (mirrors the CPU `ScalarSummary`).
#[derive(Clone, Copy, Debug)]
pub struct GpuSummary {
    pub real: f64,
    pub norm: f64,
}

/// GPU backend over cuBLAS. Owns a device arena freed on drop.
pub struct CudaBackend {
    arena: *mut c_void,
}

// The arena is only touched through synchronous FFI calls.
unsafe impl Send for CudaBackend {}

impl CudaBackend {
    pub fn new() -> Self {
        let arena = unsafe { dfpt_cuda_new() };
        assert!(!arena.is_null(), "CUDA arena/cublas init failed");
        CudaBackend { arena }
    }

    /// Upload a row-major matrix to the device; returns its handle id.
    pub fn dense(&mut self, rows: usize, cols: usize, data: &[f64]) -> u64 {
        assert_eq!(data.len(), rows * cols, "data length must equal rows*cols");
        unsafe { dfpt_cuda_dense(self.arena, rows as i64, cols as i64, data.as_ptr()) }
    }

    /// `A · B` via cuBLAS gemm.
    pub fn matmul(&mut self, a: u64, b: u64) -> u64 {
        unsafe { dfpt_cuda_matmul(self.arena, a, b) }
    }

    /// `alpha·x + y` via cuBLAS axpy.
    pub fn axpy(&mut self, alpha: f64, x: u64, y: u64) -> u64 {
        unsafe { dfpt_cuda_axpy(self.arena, alpha, x, y) }
    }

    /// Element (0,0) and the Frobenius norm (never the full tensor; D1b).
    pub fn value_of(&self, id: u64) -> GpuSummary {
        let (mut real, mut norm) = (0.0, 0.0);
        unsafe { dfpt_cuda_value_of(self.arena, id, &mut real, &mut norm) };
        GpuSummary { real, norm }
    }
}

impl Default for CudaBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe { dfpt_cuda_free(self.arena) }
    }
}
