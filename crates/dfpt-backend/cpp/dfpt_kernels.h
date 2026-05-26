// extern "C" ABI for the DFPT numerical kernel backend.
//
// Tensor *contents* never cross this boundary except as a ScalarSummary from
// dfpt_value_of (D1b). Inputs are leaf data injected at construction; every
// derived tensor is addressed by the u64 id the Rust store computes from
// provenance (D1). Kernels receive an opaque Arena*, the result id to store
// under, and operand ids; they return a status code (0 = OK).
#pragma once
#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

// Status codes returned by kernels.
enum DfptStatus {
  DFPT_OK = 0,
  DFPT_MISSING_OPERAND = 1,
  DFPT_DIM_MISMATCH = 2,
  DFPT_SINGULAR = 3,
  DFPT_NOT_CONVERGED = 4,
  DFPT_BAD_SHAPE = 5,
};

// Outcome of a backend-owned iteration loop (D2), with an optional a-posteriori
// certificate (D5b). Convergence is decided here, by numerics, never by the
// symbolic layer. The certificate fields make a solve *proof-producing*: a
// rigorous bound on the solution error, valid even for a loosely-converged solve.
typedef struct SolveReport {
  int status;             // DfptStatus
  long long iterations;   // iterations actually run (0 if served from cache)
  double residual;        // solver's own residual estimate
  double residual_verified; // ||A x - rhs||_2 recomputed exactly, or -1 if absent
  double lambda_min;      // rigorous lower bound on smallest eigenvalue used, or -1
  double error_bound;     // certified ||x - x*||_2 <= residual_verified / lambda_min, or -1
} SolveReport;

// Result of a spectral kernel with an a-posteriori certificate (D5b).
// eliashberg: value = largest eigenvalue; bound = certified inclusion radius
//   (|λ_exact − value| ≤ bound) — a tight Kato-Temple radius ρ²/gap when the max is
//   isolated (enclosed=1), else the looser Bauer-Fike residual ρ (enclosed=0);
//   ok = converged. dyn-stability: value = smallest eigenvalue, ok = (value ≥ −tol),
//   stored eigenvector is the soft-mode witness when unstable.
typedef struct SpectralReport {
  int status;     // DfptStatus
  double value;   // the eigenvalue of interest
  double bound;   // certified inclusion radius |λ_exact − value| ≤ bound
  int ok;         // predicate outcome (converged / stable)
  int enclosed;   // 1 if value is a RIGOROUSLY isolated/enclosed eigenvalue (D-B):
                  // a Kato-Temple two-sided enclosure proving it is the extreme one.
                  // 0 if the extreme eigenvalue is (near-)degenerate -> conjectural.
} SpectralReport;

// Scalar-only view of a stored tensor (never the full contents).
typedef struct ScalarSummary {
  double real;   // real part of entry (0,0)
  double imag;   // imag part of entry (0,0)
  double norm;   // Frobenius norm of the whole tensor
  long long rows;
  long long cols;
  int present;   // 1 if the id exists, 0 otherwise
} ScalarSummary;

// ---- arena lifecycle ----
void* dfpt_arena_new(void);
void dfpt_arena_free(void* arena);
size_t dfpt_arena_size(void* arena);
int dfpt_exists(void* arena, uint64_t id);
void dfpt_drop(void* arena, uint64_t id);

// ---- leaf construction ----
void dfpt_make_scalar(void* arena, uint64_t id, double re, double im);
// Row-major real input of length n == rows*cols; stored as complex (imag = 0).
void dfpt_make_dense(void* arena, uint64_t id, long long rows, long long cols,
                     const double* data, size_t n);
// Row-major complex input: re[k], im[k] for k in [0, rows*cols).
void dfpt_make_dense_complex(void* arena, uint64_t id, long long rows, long long cols,
                             const double* re, const double* im, size_t n);
ScalarSummary dfpt_value_of(void* arena, uint64_t id);

// ---- elementwise / scalar kernels (step 1) ----
int dfpt_add(void* arena, uint64_t id, uint64_t a, uint64_t b);   // elementwise a + b
int dfpt_mul(void* arena, uint64_t id, uint64_t a, uint64_t b);   // elementwise (Hadamard) a .* b

// ---- dense linear algebra (step 2) ----
int dfpt_matmul(void* arena, uint64_t id, uint64_t a, uint64_t b);    // matrix product a * b
int dfpt_lu_solve(void* arena, uint64_t id, uint64_t a, uint64_t b);  // solve a x = b
int dfpt_inverse(void* arena, uint64_t id, uint64_t a);               // a^{-1}
int dfpt_axpy(void* arena, uint64_t id, double alpha_re, double alpha_im,
              uint64_t x, uint64_t y);                                // alpha*x + y
int dfpt_identity(void* arena, uint64_t id, long long n);             // n x n identity

// ---- backend-owned SCF loop (step 3 / step 4; D2) ----
// Linear self-consistency  x = A (vext + U x)  by mixed fixed-point iteration:
//   x_{k+1} = mix * A (vext + U x_k) + (1-mix) x_k
// Shapes: A, U are n x n; vext is n x 1. The loop (mixing, residual test,
// max_iter cap) lives here; convergence is decided here. Stores x under `id`.
// Covers the ground-state scalar toy (n=1) and the DFPT Dyson toy (A=chi0, U=K).
SolveReport dfpt_scf_linear(void* arena, uint64_t id, uint64_t A, uint64_t U,
                            uint64_t vext, double mix, double tol,
                            long long max_iter);

// ---- Tc / Eliashberg (step 9) ----
// Allen-Dynes Tc (analytic, monotone in lambda in the weak/intermediate regime).
int dfpt_allen_dynes(void* arena, uint64_t id, double lambda, double mu_star,
                     double omega_log);
// |g|^2 of a scalar e-ph vertex (Phase 7 lambda-eph building block).
int dfpt_abs2(void* arena, uint64_t id, uint64_t g);
// Allen-Dynes Tc taking lambda from a handle (keeps the coupling opaque to the
// symbolic layer, D1b).
int dfpt_allen_dynes_h(void* arena, uint64_t id, uint64_t lambda_id,
                       double mu_star, double omega_log);
// Largest eigenvalue of a Hermitian Eliashberg kernel + inclusion certificate;
// stores the eigenvector under `id`.
SpectralReport dfpt_eliashberg_max_eig(void* arena, uint64_t id, uint64_t kernel);
// Dynamical stability: smallest eigenvalue of the (Hermitian) dynamical matrix;
// stores the soft-mode eigenvector witness under `id`. ok = stable.
SpectralReport dfpt_dyn_stability(void* arena, uint64_t id, uint64_t dyn_matrix,
                                  double tol);

// ---- D-G order-parameter response: superfluid stiffness / Meissner ----
// D_s = (1/N) Σ Re(conj(Δ_j) Δ_{j+1}) over a ring: phase coherence of the pair
// field. >0 (uniform phase) = rigid condensate (Meissner if charged); ~0
// (incoherent phases) = preformed pairs / pseudogap (no Meissner). The
// discriminator the bare pairing instability (λ_max ≥ 1) misses.
int dfpt_superfluid_weight(void* arena, uint64_t id, uint64_t delta);

// ---- cutoff-projection morphism (D-E) ----
// Project a plane-wave field onto the first `keep` coefficients (zero the rest):
// the operator that lets a high-cutoff result serve a low-cutoff demand.
int dfpt_project_cutoff(void* arena, uint64_t id, uint64_t src, long long keep);

// ---- tensor read-out for disk persistence (D-E E3) ----
int dfpt_tensor_dims(void* arena, uint64_t id, long long* rows, long long* cols);
int dfpt_tensor_read(void* arena, uint64_t id, double* re, double* im, size_t n);

// ---- weighted reduction (step 7) + e-ph vertex (step 8) ----
int dfpt_weighted_reduce(void* arena, uint64_t id, const double* weights,
                         const uint64_t* handles, size_t n);
int dfpt_eph_vertex(void* arena, uint64_t id, uint64_t psi_out, uint64_t dv,
                    uint64_t psi_in);

// ---- symmetry / morphisms (step 6, D4/D9) ----
int dfpt_adjoint(void* arena, uint64_t id, uint64_t a);             // a^H (= inverse for unitary)
int dfpt_conjugate(void* arena, uint64_t id, uint64_t s, uint64_t o); // s o s^H (operator partner)

// ---- Phase 4 state-level symmetry (D4/D8) ----
// Plane-wave Seitz action {S|tau} on a Bloch state stored as a coefficient vector
// ordered by reciprocal index m = -Nmax..+Nmax (N = 2*Nmax+1 rows):
//   c'(G') = e^{-i(k'+G').tau} c(G),  G' = s G + g0,  k' = s k,  (a = 1, G = 2*pi*m)
// tr applies time-reversal conjugation. The G-dependent fractional-translation
// phase is the nonsymmorphic signature; passing tau = 0 reproduces the bug.
int dfpt_apply_symmetry(void* arena, uint64_t id, uint64_t psi, int s, double tau,
                        double k, int tr, int g0);
// Gauge-fixed band-th eigenvector of Hermitian H (ascending), dominant component
// rotated real-positive so partners agree across symmetry paths. value =
// eigenvalue, bound = residual.
SpectralReport dfpt_eig_state(void* arena, uint64_t id, uint64_t h, long long band);

// ---- Phase 4b operator-level symmetry reduction (D4) ----
// Build an n x n diagonal matrix from an n x 1 vector: the local potential
// operator dV = diag(dv) bridging a DFPT response vector to the operator the
// electron-phonon vertex contracts (Phase 6).
int dfpt_diag(void* arena, uint64_t id, uint64_t x);
// Horizontally stack n column vectors (each r x 1) into an r x n matrix: the
// symmetrization assembling per-perturbation response columns into the full
// response.
int dfpt_hstack(void* arena, uint64_t id, const uint64_t* handles, size_t n);
// Frobenius norm of the entries of square A lying OUTSIDE the diagonal blocks of
// the given partition (block_sizes must sum to dim A); stored as a 1x1 scalar.
// ~0 witnesses that the (symmetry-adapted) basis block-diagonalizes A.
int dfpt_block_offdiag_norm(void* arena, uint64_t id, uint64_t A,
                            const long long* block_sizes, size_t nblocks);

// ---- FFT (step 5) ----
// In-place over a column vector (n x 1). inverse=0 forward, inverse!=0 inverse
// (1/n normalized). Stores the transform under `id`.
int dfpt_fft(void* arena, uint64_t id, uint64_t x, int inverse);
int dfpt_fft3(void* arena, uint64_t id, uint64_t x, long long n1, long long n2,
              long long n3, int inverse);

// ---- matrix-free Sternheimer solve (step 4) ----
// Solve (H - eps) x = -P_c b in the conduction subspace defined by the occupied
// states psi (n x m, orthonormal columns); H is n x n Hermitian, b is n x 1.
// Stores x under `id`. Fully matrix-free: the deflated operator A is only ever
// applied (CG + verified residual), never formed. `lambda_min_lower` is a
// rigorous lower bound on A's smallest eigenvalue (the spectral gap); if > 0 it
// yields a certified error bound (D5b), else the certificate is omitted.
SolveReport dfpt_sternheimer_solve(void* arena, uint64_t id, uint64_t H,
                                   double eps, uint64_t b, uint64_t psi_occ,
                                   double lambda_min_lower, double tol,
                                   long long max_iter);

#ifdef __cplusplus
}  // extern "C"
#endif
