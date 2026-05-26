// Symmetry as a group action (D4). For the finite-dimensional toy a symmetry
// operation is a unitary S:
//   - state partner:     psi' = S psi          (reuse dfpt_matmul)
//   - operator partner:  O'   = S O S^H        (dfpt_conjugate)
//   - inverse (unitary): S^-1 = S^H            (dfpt_adjoint)
// Composition is S2 S1 (reuse dfpt_matmul), so the D9 algebra
// apply(inverse S)(apply S x) = x holds because S^H S = I. Partners are derived
// by applying S, never by re-solving and never by asserting raw equality.
// (The real plane-wave apply_symmetry — G-permutation + per-G phase e^{-i(k'+G')·tau}
// + time-reversal conjugation — slots in behind these same entry points; D4/D8.)
#include "arena.h"
#include "dfpt_kernels.h"

#include <cmath>
#include <Eigen/Eigenvalues>

using namespace dfpt;

extern "C" {

int dfpt_adjoint(void* arena, uint64_t id, uint64_t a) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat* ma = ar->get(a);
  if (!ma) return DFPT_MISSING_OPERAND;
  ar->put(id, ma->adjoint());
  return DFPT_OK;
}

int dfpt_conjugate(void* arena, uint64_t id, uint64_t s, uint64_t o) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat *ms = ar->get(s), *mo = ar->get(o);
  if (!ms || !mo) return DFPT_MISSING_OPERAND;
  if (ms->rows() != ms->cols() || mo->rows() != mo->cols() || ms->cols() != mo->rows())
    return DFPT_DIM_MISMATCH;
  ar->put(id, (*ms) * (*mo) * ms->adjoint());
  return DFPT_OK;
}

// Plane-wave action of a Seitz operator {S|tau} on a Bloch state (D4). The
// coefficient vector is ordered by reciprocal index m = -Nmax..+Nmax, so row i
// holds c(G_m) with m = i - Nmax (N = 2*Nmax+1 rows). The rotated state at
// k' = s*k has
//     c'(G') = e^{-i (k' + G') . tau} c(G),   G' = S G  (here G = 2*pi*m, a = 1),
// with an optional time-reversal conjugation (tr) and a BZ-boundary Umklapp shift
// g0. The fractional-translation phase e^{-i G'.tau} is G-dependent — a *relative*
// phase across plane-wave components, not a removable global phase. Dropping it
// (passing tau = 0) leaves the state normalized but corrupts every phase-sensitive
// observable: exactly the nonsymmorphic bug the Phase-4 test guards against.
int dfpt_apply_symmetry(void* arena, uint64_t id, uint64_t psi, int s, double tau,
                        double k, int tr, int g0) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat* c = ar->get(psi);
  if (!c) return DFPT_MISSING_OPERAND;
  if (c->cols() != 1) return DFPT_BAD_SHAPE;
  if (s != 1 && s != -1) return DFPT_BAD_SHAPE;  // 1D point op: identity or mirror

  const Eigen::Index n = c->rows();
  const long long nmax = (n - 1) / 2;
  if (2 * nmax + 1 != n) return DFPT_BAD_SHAPE;  // need an odd, symmetric grid

  const double kp = s * k;              // k' = S k
  const double two_pi = 2.0 * M_PI;
  Mat out = Mat::Zero(n, 1);
  for (Eigen::Index i = 0; i < n; ++i) {
    const long long m = static_cast<long long>(i) - nmax;
    const long long mprime = s * m + g0;             // G' = S G (+ Umklapp)
    const long long iprime = mprime + nmax;
    if (iprime < 0 || iprime >= n) return DFPT_BAD_SHAPE;  // rotated G left the grid
    const double arg = -(kp + two_pi * mprime) * tau;       // -(k' + G') . tau
    const Cd phase(std::cos(arg), std::sin(arg));
    Cd val = (*c)(i, 0);
    if (tr) val = std::conj(val);                    // time reversal: c -> conj(c)
    out(iprime, 0) = phase * val;
  }
  ar->put(id, std::move(out));
  return DFPT_OK;
}

// Gauge-fixed eigenpair of a Hermitian operator H. Returns the `band`-th
// eigenvector (ascending eigenvalue order), with a deterministic global phase so
// symmetry partners reconstructed via different paths agree (D4/D8): the
// largest-magnitude component (lowest index on a tie) is rotated to be
// real-positive. report.value = eigenvalue, report.bound = ||H v - lambda v||.
SpectralReport dfpt_eig_state(void* arena, uint64_t id, uint64_t h, long long band) {
  SpectralReport rep{DFPT_NOT_CONVERGED, 0.0, -1.0, 0, 0};
  Arena* ar = static_cast<Arena*>(arena);
  Mat* H = ar->get(h);
  if (!H) {
    rep.status = DFPT_MISSING_OPERAND;
    return rep;
  }
  if (H->rows() != H->cols()) {
    rep.status = DFPT_BAD_SHAPE;
    return rep;
  }
  const Eigen::Index n = H->rows();
  if (band < 0 || band >= n) {
    rep.status = DFPT_BAD_SHAPE;
    return rep;
  }
  Eigen::SelfAdjointEigenSolver<Mat> es(*H);
  if (es.info() != Eigen::Success) return rep;

  const double lambda = es.eigenvalues()(band);
  Eigen::VectorXcd v = es.eigenvectors().col(band);

  // Deterministic gauge: make the dominant component real-positive.
  Eigen::Index jmax = 0;
  double best = -1.0;
  for (Eigen::Index i = 0; i < n; ++i) {
    const double a = std::abs(v(i));
    if (a > best + 1e-15) {  // strict, lowest-index tie-break
      best = a;
      jmax = i;
    }
  }
  const Cd pivot = v(jmax);
  if (std::abs(pivot) > 0.0) v *= std::conj(pivot) / std::abs(pivot);

  rep.value = lambda;
  rep.bound = ((*H) * v - lambda * v).norm();
  rep.status = DFPT_OK;
  rep.ok = 1;
  Mat vm = v;
  ar->put(id, std::move(vm));
  return rep;
}

}  // extern "C"
