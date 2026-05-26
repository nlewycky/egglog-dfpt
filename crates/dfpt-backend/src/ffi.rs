//! Raw `extern "C"` declarations for the C++/Eigen kernels (cpp/). The surface is
//! POD-only: opaque arena pointer, u64 ids, scalars, and pointers/lengths for
//! leaf input data. Tensor contents only return via [`ScalarSummary`].

use std::os::raw::{c_int, c_void};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ScalarSummary {
    pub real: f64,
    pub imag: f64,
    pub norm: f64,
    pub rows: i64,
    pub cols: i64,
    pub present: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SpectralReport {
    pub status: c_int,
    /// The eigenvalue of interest (largest for Eliashberg, smallest for stability).
    pub value: f64,
    /// Certified inclusion radius (`|λ_exact − value| ≤ bound`): a tight Kato-Temple
    /// radius when `enclosed`, else the looser Bauer-Fike residual.
    pub bound: f64,
    /// Predicate outcome: converged (Eliashberg) / stable (dyn-stability).
    pub ok: c_int,
    /// `1` if `value` is a **rigorously enclosed isolated** extreme eigenvalue (D-B):
    /// a Kato-Temple two-sided bound proving it is the extreme one. `0` if the top is
    /// (near-)degenerate — then the bound is only conjectural.
    pub enclosed: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SolveReport {
    pub status: c_int,
    pub iterations: i64,
    pub residual: f64,
    /// `‖A x − rhs‖₂` recomputed exactly, or `-1.0` if no certificate was produced.
    pub residual_verified: f64,
    /// Rigorous lower bound on the operator's smallest eigenvalue, or `-1.0`.
    pub lambda_min: f64,
    /// Certified a-posteriori bound `‖x − x*‖₂ ≤ residual_verified / lambda_min`,
    /// or `-1.0` if absent. Valid even for a loosely-converged solve (D5b).
    pub error_bound: f64,
}

// Some declarations mirror the full ABI and are wired up in later steps
// (complex leaves, debug introspection).
#[allow(dead_code)]
extern "C" {
    pub fn dfpt_arena_new() -> *mut c_void;
    pub fn dfpt_arena_free(arena: *mut c_void);
    pub fn dfpt_arena_size(arena: *mut c_void) -> usize;
    pub fn dfpt_exists(arena: *mut c_void, id: u64) -> c_int;
    pub fn dfpt_drop(arena: *mut c_void, id: u64);

    pub fn dfpt_make_scalar(arena: *mut c_void, id: u64, re: f64, im: f64);
    pub fn dfpt_make_dense(
        arena: *mut c_void,
        id: u64,
        rows: i64,
        cols: i64,
        data: *const f64,
        n: usize,
    );
    pub fn dfpt_make_dense_complex(
        arena: *mut c_void,
        id: u64,
        rows: i64,
        cols: i64,
        re: *const f64,
        im: *const f64,
        n: usize,
    );
    pub fn dfpt_value_of(arena: *mut c_void, id: u64) -> ScalarSummary;

    pub fn dfpt_add(arena: *mut c_void, id: u64, a: u64, b: u64) -> c_int;
    pub fn dfpt_mul(arena: *mut c_void, id: u64, a: u64, b: u64) -> c_int;
    pub fn dfpt_matmul(arena: *mut c_void, id: u64, a: u64, b: u64) -> c_int;
    pub fn dfpt_lu_solve(arena: *mut c_void, id: u64, a: u64, b: u64) -> c_int;
    pub fn dfpt_inverse(arena: *mut c_void, id: u64, a: u64) -> c_int;
    pub fn dfpt_axpy(
        arena: *mut c_void,
        id: u64,
        alpha_re: f64,
        alpha_im: f64,
        x: u64,
        y: u64,
    ) -> c_int;
    pub fn dfpt_identity(arena: *mut c_void, id: u64, n: i64) -> c_int;
    pub fn dfpt_fft(arena: *mut c_void, id: u64, x: u64, inverse: c_int) -> c_int;
    pub fn dfpt_fft3(arena: *mut c_void, id: u64, x: u64, n1: i64, n2: i64, n3: i64, inverse: c_int) -> c_int;
    pub fn dfpt_adjoint(arena: *mut c_void, id: u64, a: u64) -> c_int;
    pub fn dfpt_conjugate(arena: *mut c_void, id: u64, s: u64, o: u64) -> c_int;
    pub fn dfpt_apply_symmetry(
        arena: *mut c_void,
        id: u64,
        psi: u64,
        s: c_int,
        tau: f64,
        k: f64,
        tr: c_int,
        g0: c_int,
    ) -> c_int;
    pub fn dfpt_eig_state(arena: *mut c_void, id: u64, h: u64, band: i64) -> SpectralReport;
    pub fn dfpt_diag(arena: *mut c_void, id: u64, x: u64) -> c_int;
    pub fn dfpt_hstack(arena: *mut c_void, id: u64, handles: *const u64, n: usize) -> c_int;
    pub fn dfpt_block_offdiag_norm(
        arena: *mut c_void,
        id: u64,
        a: u64,
        block_sizes: *const i64,
        nblocks: usize,
    ) -> c_int;
    pub fn dfpt_weighted_reduce(
        arena: *mut c_void,
        id: u64,
        weights: *const f64,
        handles: *const u64,
        n: usize,
    ) -> c_int;
    pub fn dfpt_superfluid_weight(arena: *mut c_void, id: u64, delta: u64) -> c_int;
    pub fn dfpt_project_cutoff(arena: *mut c_void, id: u64, src: u64, keep: i64) -> c_int;
    pub fn dfpt_tensor_dims(arena: *mut c_void, id: u64, rows: *mut i64, cols: *mut i64) -> c_int;
    pub fn dfpt_tensor_read(arena: *mut c_void, id: u64, re: *mut f64, im: *mut f64, n: usize) -> c_int;
    pub fn dfpt_eph_vertex(
        arena: *mut c_void,
        id: u64,
        psi_out: u64,
        dv: u64,
        psi_in: u64,
    ) -> c_int;
    pub fn dfpt_allen_dynes(
        arena: *mut c_void,
        id: u64,
        lambda: f64,
        mu_star: f64,
        omega_log: f64,
    ) -> c_int;
    pub fn dfpt_abs2(arena: *mut c_void, id: u64, g: u64) -> c_int;
    pub fn dfpt_allen_dynes_h(
        arena: *mut c_void,
        id: u64,
        lambda_id: u64,
        mu_star: f64,
        omega_log: f64,
    ) -> c_int;
    pub fn dfpt_eliashberg_max_eig(arena: *mut c_void, id: u64, kernel: u64) -> SpectralReport;
    pub fn dfpt_dyn_stability(
        arena: *mut c_void,
        id: u64,
        dyn_matrix: u64,
        tol: f64,
    ) -> SpectralReport;
    pub fn dfpt_scf_linear(
        arena: *mut c_void,
        id: u64,
        a: u64,
        u: u64,
        vext: u64,
        mix: f64,
        tol: f64,
        max_iter: i64,
    ) -> SolveReport;
    pub fn dfpt_sternheimer_solve(
        arena: *mut c_void,
        id: u64,
        h: u64,
        eps: f64,
        b: u64,
        psi_occ: u64,
        lambda_min_lower: f64,
        tol: f64,
        max_iter: i64,
    ) -> SolveReport;
}
