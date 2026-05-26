//! DFPT numerical kernel backend.
//!
//! Implements the heavy linear algebra `plan.md` keeps behind opaque handles:
//! the kernels live in C++/Eigen (cpp/), reached through a small `extern "C"`
//! boundary. This crate is engine-agnostic (D7): it has no egglog dependency.
//! The (out-of-scope) symbolic layer would call the [`Backend`] trait.
//!
//! Identity discipline (D1/D1b): every derived tensor is addressed by a
//! content hash of its provenance (operator + operand ids + representation
//! context), never by its float contents; tensor bytes never cross the FFI
//! except as a [`ScalarSummary`].

mod ffi;
mod persist;
mod planewave;
mod proof;
mod quality;
mod store;
mod types;

pub use ffi::{ScalarSummary, SolveReport, SpectralReport};
pub use proof::{Certificate, ProofNode};
pub use persist::{load_quality_cache, save_quality_cache};
pub use planewave::PlaneWaveBasis;
pub use quality::{QualityCache, ServeOutcome};
pub use store::CpuBackend;
pub use types::{can_serve, Handle, Kind, Level, Quality, Serve};

impl SpectralReport {
    pub fn converged(&self) -> bool {
        self.status == 0
    }
    /// Predicate outcome (Eliashberg converged / dynamically stable).
    pub fn is_ok(&self) -> bool {
        self.ok != 0
    }
    /// The certified eigenvalue-inclusion radius, if produced.
    pub fn inclusion(&self) -> Option<f64> {
        (self.bound >= 0.0).then_some(self.bound)
    }
    /// Whether `value` is a **rigorously enclosed** isolated extreme eigenvalue
    /// (Kato-Temple): the certificate is sound, not just a residual heuristic (D-B).
    pub fn is_enclosed(&self) -> bool {
        self.enclosed != 0
    }
}

/// Which `tc` derivation produced a value, hence the strongest D5b clause class it
/// can carry (Phase 7 regime tagging). Recorded in provenance per `tc` handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcRegime {
    /// Allen-Dynes in its monotone regime (`Tc(λ)` strictly increasing where the
    /// denominator is positive): `Tc < Tc*` soundly implies `λ < λ*` via the
    /// monotone inversion — a **sound** clause (D5b).
    AllenDynesMonotone,
    /// Allen-Dynes where the formula is not valid/monotone (denominator ≤ 0):
    /// only **conjectural** clauses.
    NonMonotone,
    /// A full numerical Eliashberg eigenvalue solve whose extreme eigenvalue is
    /// (near-)degenerate, so it cannot be isolated: **conjectural** (D5b).
    EliashbergNumerical,
    /// A full numerical Eliashberg solve whose extreme eigenvalue is **rigorously
    /// enclosed** (Kato-Temple, the isolated case) — the "✓ if invested in" row of
    /// the D5b table: a per-point Tc verdict through it is **sound** (D-B).
    EliashbergEnclosed,
}

impl TcRegime {
    /// Whether this regime can carry a *sound* (permanently pruning) D5b verdict:
    /// the analytic monotone path, or a rigorously enclosed Eliashberg eigenvalue.
    pub fn is_sound(&self) -> bool {
        matches!(self, TcRegime::AllenDynesMonotone | TcRegime::EliashbergEnclosed)
    }
}

/// Knobs for a self-consistency solve. All are execution config (D1 layer 4):
/// they change the *path*, not the converged answer, and so are excluded from a
/// result's identity. `tol` is the exception — it maps to the approximation
/// level (D1 layer 3) the result is cached under.
#[derive(Clone, Copy, Debug)]
pub struct ScfOpts {
    /// Linear mixing factor in (0, 1]. 1.0 = plain fixed-point iteration.
    pub mix: f64,
    /// Convergence tolerance on the iterate-to-iterate residual.
    pub tol: f64,
    /// Hard cap so the loop always halts (D2).
    pub max_iter: i64,
}

impl Default for ScfOpts {
    fn default() -> Self {
        ScfOpts { mix: 1.0, tol: 1e-10, max_iter: 1000 }
    }
}

impl SolveReport {
    pub fn converged(&self) -> bool {
        self.status == 0
    }

    /// A synthetic report for a result served from cache (no fresh solve, no
    /// fresh certificate).
    pub(crate) fn cache_hit() -> Self {
        SolveReport {
            status: 0,
            iterations: 0,
            residual: 0.0,
            residual_verified: -1.0,
            lambda_min: -1.0,
            error_bound: -1.0,
        }
    }

    /// The certified a-posteriori error bound `‖x − x*‖₂`, if the kernel produced
    /// one (D5b). `None` means no certificate is available — the result must be
    /// treated as conjectural, not sound.
    pub fn error_bound(&self) -> Option<f64> {
        (self.error_bound >= 0.0).then_some(self.error_bound)
    }
}

/// Errors returned by kernels and the backend.
#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    #[error("kernel `{op}` failed with status {status} ({})", status_name(*status))]
    Kernel { op: &'static str, status: i32 },
    #[error("handle for `{0}` is absent from the arena")]
    Missing(&'static str),
}

fn status_name(s: i32) -> &'static str {
    match s {
        0 => "OK",
        1 => "MISSING_OPERAND",
        2 => "DIM_MISMATCH",
        3 => "SINGULAR",
        4 => "NOT_CONVERGED",
        5 => "BAD_SHAPE",
        _ => "UNKNOWN",
    }
}

pub type Result<T> = std::result::Result<T, BackendError>;

/// The numerical boundary (D7/D8). Coarse entry points own their iteration loops
/// (D2); per-step kernels are leaves of those loops or used directly in tests.
pub trait Backend {
    // ---- leaves ----
    /// A literal scalar; its identity is its value (like `(const v)`).
    fn scalar(&mut self, re: f64, im: f64) -> Result<Handle>;
    /// A named leaf tensor (e.g. `chi0`); identity is the *label*, not the data
    /// (D1b: contents never define identity). Row-major real input.
    fn dense(&mut self, label: &str, rows: usize, cols: usize, data: &[f64]) -> Result<Handle>;
    /// A named complex leaf tensor; identity is the label (D1b). Row-major `re`/`im`
    /// of length `rows*cols`. Distinct leaves need distinct labels.
    fn dense_complex(
        &mut self,
        label: &str,
        rows: usize,
        cols: usize,
        re: &[f64],
        im: &[f64],
    ) -> Result<Handle>;
    /// `n x n` identity matrix.
    fn identity(&mut self, n: usize) -> Result<Handle>;

    // ---- per-step kernels ----
    fn add(&mut self, a: &Handle, b: &Handle) -> Result<Handle>;
    fn mul(&mut self, a: &Handle, b: &Handle) -> Result<Handle>;
    fn matmul(&mut self, a: &Handle, b: &Handle) -> Result<Handle>;
    fn lu_solve(&mut self, a: &Handle, b: &Handle) -> Result<Handle>;
    fn inverse(&mut self, a: &Handle) -> Result<Handle>;
    fn axpy(&mut self, alpha: (f64, f64), x: &Handle, y: &Handle) -> Result<Handle>;
    /// Forward FFT of a column vector (the matrix-free plane-wave H-apply path).
    fn fft(&mut self, x: &Handle) -> Result<Handle>;
    /// Inverse FFT (1/n normalized) of a column vector.
    fn ifft(&mut self, x: &Handle) -> Result<Handle>;
    /// 3D FFT (D-C C2) of a flattened row-major `(n1,n2,n3)` column vector — the dense
    /// plane-wave FFT box. `inverse` carries the full `1/(n1·n2·n3)` normalization.
    /// The real-space grid a wavefunction is scattered onto (via
    /// [`PlaneWaveBasis::fft_map`](crate::PlaneWaveBasis::fft_map)) to apply a local
    /// potential for a real 3D system.
    fn fft3(&mut self, x: &Handle, dims: [usize; 3], inverse: bool) -> Result<Handle>;
    /// Apply a **local** (real-space-diagonal) potential to a wavefunction via the FFT
    /// dual-space path (D-C C1): `ψ(G) → ifft → ψ(r), then V(r)·ψ(r), then fft → (Vψ)(G)`.
    /// `psi` is the wavefunction in the plane-wave (G) basis; `v_real` is the potential
    /// sampled on the real-space grid (a real column vector). This is the matrix-free
    /// `O(N log N)` action of the convolution operator `V_{G,G'} = Ṽ(G−G')` — the way a
    /// plane-wave code applies a local potential without forming the dense operator.
    /// Default-composed from `ifft`/`diag`/`matmul`/`fft`, so every backend inherits it.
    fn apply_local_potential(&mut self, psi: &Handle, v_real: &Handle) -> Result<Handle> {
        let psi_r = self.ifft(psi)?;
        let v_diag = self.diag(v_real)?;
        let w_r = self.matmul(&v_diag, &psi_r)?;
        self.fft(&w_r)
    }
    /// Conjugate transpose `aᴴ` (the inverse of a unitary symmetry op, D4/D9).
    fn adjoint(&mut self, a: &Handle) -> Result<Handle>;
    /// Operator symmetry partner `S·O·Sᴴ` (the group action on an operator, D4).
    fn conjugate(&mut self, s: &Handle, o: &Handle) -> Result<Handle>;
    /// Plane-wave Seitz action `{S|τ}` on a Bloch state (D4): the symmetry partner
    /// derived by the group action, never by re-solving. The state is a coefficient
    /// vector ordered by reciprocal index `m = -Nmax..+Nmax`. `s` is the 1D point op
    /// (`+1` identity / `-1` mirror), `tau` the fractional translation, `k` the
    /// crystal momentum, `tr` time reversal, `g0` a BZ-boundary Umklapp shift. The
    /// G-dependent phase `e^{-iG'·τ}` is the nonsymmorphic signature (`tau = 0`
    /// drops it). All arguments are exact / symbolic-origin — never tensor data (D1b).
    fn apply_symmetry(
        &mut self,
        psi: &Handle,
        s: i32,
        tau: f64,
        k: f64,
        tr: bool,
        g0: i32,
    ) -> Result<Handle>;
    /// Gauge-fixed `band`-th eigenstate of a Hermitian operator (ascending order),
    /// with a deterministic global phase (D4/D8) so partners reconstructed via
    /// different symmetry paths agree. Returns the eigenvector handle and a
    /// [`SpectralReport`] (`value` = eigenvalue, `bound` = residual). `band` is an
    /// exact discrete operand → part of identity.
    fn eig_state(&mut self, h: &Handle, band: usize) -> Result<(Handle, SpectralReport)>;
    /// Weighted sum `Σ_i wᵢ·termᵢ` over the irreducible set (Phase 5). Weight-
    /// generic: all weights 1 over the full mesh is the naive-sum oracle.
    fn weighted_reduce(&mut self, terms: &[(f64, Handle)]) -> Result<Handle>;
    /// Cutoff-projection morphism (D-E): project a plane-wave field onto its first
    /// `keep` coefficients (zero the higher-|G| ones), producing a NEW handle. Lets a
    /// high-cutoff result serve a lower-cutoff demand. `keep` is an exact discrete
    /// operand → part of identity.
    fn project_cutoff(&mut self, src: &Handle, keep: usize) -> Result<Handle>;
    /// Diagonal matrix from a column vector: the local potential operator
    /// `ΔV = diag(Δv)` from a DFPT response (Phase 6).
    fn diag(&mut self, x: &Handle) -> Result<Handle>;
    /// Horizontally stack column vectors into a matrix (Phase 4b symmetrization:
    /// assemble per-perturbation response columns into the full response).
    fn hstack(&mut self, cols: &[Handle]) -> Result<Handle>;
    /// Frobenius norm of the entries of `a` outside the given diagonal-block
    /// partition, as a scalar handle (Phase 4b): `≈0` witnesses that a
    /// symmetry-adapted basis block-diagonalizes the operator (Schur). A test /
    /// explanation observable (D1b), never a rule premise.
    fn block_offdiag_norm(&mut self, a: &Handle, block_sizes: &[usize]) -> Result<Handle>;
    /// Electron-phonon vertex `g = ⟨ψ_out| ΔV |ψ_in⟩` (Phase 6), a scalar handle.
    fn eph_vertex(&mut self, psi_out: &Handle, dv: &Handle, psi_in: &Handle) -> Result<Handle>;
    /// Superfluid stiffness `D_s = (1/N) Σ Re(conj(Δ_j)·Δ_{j+1})` of a pair-field ring
    /// (D-G): the phase-coherence observable. `> 0` (uniform phase) is a rigid
    /// condensate (Meissner if charged); `≈ 0` (incoherent phases) is a preformed-pair
    /// / pseudogap state — pairing without phase order, **not** a superconductor.
    fn superfluid_weight(&mut self, delta: &Handle) -> Result<Handle>;

    // ---- Tc / Eliashberg (Phase 7) ----
    /// Allen-Dynes `Tc(λ, μ*, ω_log)` as a scalar handle. Analytic and monotone
    /// in λ in the weak/intermediate regime — the sound-clause path (D5b).
    fn allen_dynes(&mut self, lambda: f64, mu_star: f64, omega_log: f64) -> Result<Handle>;
    /// Allen-Dynes moments of a tabulated Eliashberg spectral function α²F(ω) — the
    /// bridge from a (QE) phonon/el-ph calculation to `allen_dynes`. Returns
    /// `(λ, ω_log, ω̄₂)` where
    ///   `λ      = 2 ∫ α²F(ω)/ω dω`               (the coupling constant),
    ///   `ω_log  = exp[(2/λ) ∫ (α²F/ω) ln ω dω]`  (logarithmic average, Allen-Dynes),
    ///   `ω̄₂     = [(2/λ) ∫ α²F·ω dω]^½`          (second-moment average).
    /// `omega`/`a2f` sample α²F on an ascending frequency grid (units carried through
    /// to `ω_log`/`ω̄₂`); `α²F(0)=0` and any `ω≤0` sample contributes nothing to the
    /// `1/ω` integrals. Trapezoidal quadrature. A pure host-side reduction over the
    /// samples (no tensor op), so it is a default method shared by every backend.
    fn eliashberg_moments(&self, omega: &[f64], a2f: &[f64]) -> (f64, f64, f64) {
        assert_eq!(omega.len(), a2f.len(), "omega and a2f must have equal length");
        let (mut i0, mut ilog, mut i2) = (0.0, 0.0, 0.0);
        for i in 0..omega.len().saturating_sub(1) {
            let (w0, w1) = (omega[i], omega[i + 1]);
            let dw = w1 - w0;
            let g0 = if w0 > 0.0 { a2f[i] / w0 } else { 0.0 };
            let g1 = if w1 > 0.0 { a2f[i + 1] / w1 } else { 0.0 };
            let l0 = if w0 > 0.0 { g0 * w0.ln() } else { 0.0 };
            let l1 = if w1 > 0.0 { g1 * w1.ln() } else { 0.0 };
            i0 += 0.5 * dw * (g0 + g1);
            ilog += 0.5 * dw * (l0 + l1);
            i2 += 0.5 * dw * (a2f[i] * w0 + a2f[i + 1] * w1);
        }
        let lambda = 2.0 * i0;
        let omega_log = if i0 > 0.0 { (ilog / i0).exp() } else { 0.0 };
        let omega_2 = if i0 > 0.0 { (i2 / i0).sqrt() } else { 0.0 };
        (lambda, omega_log, omega_2)
    }
    /// `|g|²` of a scalar e-ph vertex (Phase 6 output) as a scalar handle.
    fn abs2(&mut self, g: &Handle) -> Result<Handle>;
    /// Electron-phonon coupling `λ = Σ_i wᵢ |gᵢ|²` from the e-ph vertices and their
    /// phonon-frequency weights `wᵢ = 2/ω_i` (Phase 7). A scalar handle; the float
    /// stays in the backend (D1b).
    fn lambda_eph(&mut self, terms: &[(f64, Handle)]) -> Result<Handle>;
    /// Certified Farkas-style upper bound on the coupling: `λ ≤ Σ_i wᵢ(|gᵢ|² + δᵢ)`,
    /// where each `δᵢ ≥ 0` is a per-mode enclosure on `|gᵢ|²` (in a full pipeline,
    /// propagated from that mode's Sternheimer error bound, B1). A nonneg-sum
    /// certificate: when this bound is `< λ*`, `λ < λ*` holds **soundly**; if the
    /// error band straddles `λ*` the verdict is only conjectural (D-B/B3, D5b).
    fn lambda_eph_bound(&mut self, terms: &[(f64, Handle, f64)]) -> Result<Handle>;
    /// Allen-Dynes `Tc` taking `λ` as a **handle** (the backend-computed coupling),
    /// keeping it opaque to egglog (D1b). Records the [`TcRegime`] of the result so
    /// D5b knows the clause class it can support (Phase 7).
    fn allen_dynes_h(&mut self, lambda: &Handle, mu_star: f64, omega_log: f64) -> Result<Handle>;
    /// Largest eigenvalue of a Hermitian Eliashberg kernel + a residual-based
    /// eigenvalue-**inclusion** certificate (D5b). Returns the eigenvector handle
    /// and the [`SpectralReport`] (`value` = eigenvalue, `bound` = inclusion radius).
    fn eliashberg_max_eig(&mut self, kernel: &Handle) -> Result<(Handle, SpectralReport)>;
    /// Dynamical stability: smallest eigenvalue + soft-mode eigenvector witness.
    /// `report.is_ok()` ⇔ no soft mode (stable); the witness is the instability
    /// certificate (D5b `dyn-stable`).
    fn dyn_stability(&mut self, dyn_matrix: &Handle, tol: f64) -> Result<(Handle, SpectralReport)>;

    // ---- coarse entry points that own their loop (D2) ----
    /// Solve the linear self-consistency `x = response·(v_ext + kernel·x)` to
    /// convergence. The backend owns the loop; the returned [`SolveReport`] says
    /// whether it converged — never treat a non-converged handle as a fixed
    /// point (D2). Identity ignores `mix`/`max_iter` (execution config); `tol`
    /// sets the cached approximation level (D1).
    fn solve_linear_scf(
        &mut self,
        response: &Handle,
        kernel: &Handle,
        v_ext: &Handle,
        opts: ScfOpts,
    ) -> Result<(Handle, SolveReport)>;

    /// Matrix-free Sternheimer solve `(H - eps)·x = -P_c·b`, with `P_c` the
    /// projector onto the conduction subspace complementary to the occupied
    /// states `psi_occ` (n×m, orthonormal columns). The deflated operator is
    /// only ever *applied*, never formed (the real "linear solving kernel").
    /// `eps` (the perturbed state's eigenvalue) is a semantic operand; `tol`
    /// sets the level. `gap_lower`, if `Some`, is a rigorous lower bound on the
    /// operator's smallest eigenvalue (the spectral gap) and yields a certified
    /// a-posteriori error bound (D5b) without forming the operator; `None` omits
    /// the certificate. It does not affect the solution or its identity.
    fn solve_sternheimer(
        &mut self,
        h: &Handle,
        eps: f64,
        b: &Handle,
        psi_occ: &Handle,
        gap_lower: Option<f64>,
        opts: ScfOpts,
    ) -> Result<(Handle, SolveReport)>;

    // ---- introspection ----
    fn value_of(&self, h: &Handle) -> ScalarSummary;

    // ---- handle lookup, named leaves, and predicate facts (D8/D1b) ----
    // On the trait (not inherent) so the symbolic binding can drive *any* backend
    // (CPU, GPU, …) through `dyn Backend`, never naming a concrete type.
    /// Reconstruct a typed [`Handle`] from a stored id (the binding carries only ids).
    fn handle_of(&self, id: u64) -> Option<Handle>;
    /// Look up a named leaf (e.g. `chi0`) registered as an input.
    fn named(&self, label: &str) -> Option<Handle>;
    /// The solve report behind a result id (convergence / certificate facts, D1b).
    fn report_of(&self, id: u64) -> Option<SolveReport>;
    /// The spectral report behind a result id (eigenvalue inclusion / stability).
    fn spectral_report_of(&self, id: u64) -> Option<SpectralReport>;
    /// The `tc` regime tag behind a result id (the D5b clause class, Phase 7).
    fn tc_regime_of(&self, id: u64) -> Option<TcRegime>;
    /// Backend-owned threshold compare (D1b): is the scalar at `id` above `thresh`?
    fn scalar_above(&self, id: u64, thresh: f64) -> Option<bool>;
    /// Backend-owned pairing-instability test (D1b): is the pairing eigenvalue at
    /// `id` `≥ thresh` (the mechanism-agnostic superconductivity criterion)?
    fn pairing_eig_above(&self, id: u64, thresh: f64) -> Option<bool>;

    /// Number of times the kernel `op` actually ran (cache misses) on this backend.
    fn kernel_calls(&self, op: &str) -> usize;
    /// Number of content-hash cache hits (skipped kernels) on this backend.
    fn cache_hits(&self) -> usize;
    /// Live tensor count in this backend's arena.
    fn arena_size(&self) -> usize;
}
