// Tc layer (Phase 7). Two paths with different certificate rigor (D5b):
//  - Allen-Dynes: analytic, monotone in lambda in the weak/intermediate regime
//    -> supports a *sound* clause via monotone inversion (done Rust-side).
//  - Eliashberg / dynamical matrix: numerical eigenproblem -> a residual-based
//    eigenvalue *inclusion* certificate (Bauer-Fike for Hermitian operators).
#include "arena.h"
#include "dfpt_kernels.h"

#include <cmath>
#include <limits>
#include <Eigen/Eigenvalues>

using namespace dfpt;

extern "C" {

int dfpt_allen_dynes(void* arena, uint64_t id, double lambda, double mu_star,
                     double omega_log) {
  // Tc = (omega_log / 1.2) exp( -1.04 (1+lambda) / (lambda - mu*(1 + 0.62 lambda)) )
  double denom = lambda - mu_star * (1.0 + 0.62 * lambda);
  double tc = (denom > 0.0)
                  ? (omega_log / 1.2) * std::exp(-1.04 * (1.0 + lambda) / denom)
                  : 0.0;  // below the superconducting threshold
  Mat m(1, 1);
  m(0, 0) = Cd(tc, 0.0);
  static_cast<Arena*>(arena)->put(id, std::move(m));
  return DFPT_OK;
}

// |g|^2 of a scalar e-ph vertex (the building block of lambda-eph, Phase 7).
int dfpt_abs2(void* arena, uint64_t id, uint64_t g) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat* m = ar->get(g);
  if (!m) return DFPT_MISSING_OPERAND;
  if (m->size() < 1) return DFPT_BAD_SHAPE;
  Mat r(1, 1);
  r(0, 0) = Cd(std::norm((*m)(0, 0)), 0.0);  // std::norm = |.|^2
  ar->put(id, std::move(r));
  return DFPT_OK;
}

// Allen-Dynes Tc reading lambda from a HANDLE rather than an egglog float, so the
// backend-computed coupling never crosses into egglog's value layer (D1b). Same
// formula as dfpt_allen_dynes.
int dfpt_allen_dynes_h(void* arena, uint64_t id, uint64_t lambda_id,
                       double mu_star, double omega_log) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat* lm = ar->get(lambda_id);
  if (!lm) return DFPT_MISSING_OPERAND;
  double lambda = (*lm)(0, 0).real();
  double denom = lambda - mu_star * (1.0 + 0.62 * lambda);
  double tc = (denom > 0.0)
                  ? (omega_log / 1.2) * std::exp(-1.04 * (1.0 + lambda) / denom)
                  : 0.0;
  Mat r(1, 1);
  r(0, 0) = Cd(tc, 0.0);
  ar->put(id, std::move(r));
  return DFPT_OK;
}

SpectralReport dfpt_eliashberg_max_eig(void* arena, uint64_t id, uint64_t kernel) {
  SpectralReport rep{DFPT_NOT_CONVERGED, 0.0, -1.0, 0, 0};
  Arena* ar = static_cast<Arena*>(arena);
  Mat* k = ar->get(kernel);
  if (!k) {
    rep.status = DFPT_MISSING_OPERAND;
    return rep;
  }
  if (k->rows() != k->cols()) {
    rep.status = DFPT_BAD_SHAPE;
    return rep;
  }
  Eigen::SelfAdjointEigenSolver<Mat> es(*k);
  if (es.info() != Eigen::Success) return rep;

  const Eigen::Index n = k->rows();
  Eigen::VectorXcd v = es.eigenvectors().col(n - 1);  // normalized
  // Use the RAYLEIGH QUOTIENT mu = v^H K v as the value: it is the optimal estimate
  // for this v (error O(eps^2)), which is what makes the Kato-Temple bound rho^2/gap
  // rigorous — an arbitrary eigenvalue estimate (error O(eps)) would violate it.
  const double mu = (v.adjoint() * (*k) * v)(0, 0).real();
  const double rho = ((*k) * v - mu * v).norm();  // residual (Bauer-Fike radius)

  // Rigorous eigenvalue ENCLOSURE (D-B). The bare residual only bounds the distance
  // to *some* eigenvalue. To certify mu is the *largest* and tighten the bound, use
  // Kato-Temple with the gap to the next eigenvalue: if the residual is smaller than
  // that gap, the extreme eigenvalue is isolated and |lambda_max - mu| <= rho^2/gap.
  // A degenerate / near-degenerate top (gap <= rho) cannot be isolated -> only a
  // conjectural residual bound (enclosed = 0).
  const double gap = (n >= 2) ? (mu - es.eigenvalues()(n - 2))
                              : std::numeric_limits<double>::infinity();
  rep.value = mu;
  if (rho < gap) {
    rep.bound = (gap == std::numeric_limits<double>::infinity()) ? rho : (rho * rho) / gap;
    rep.enclosed = 1;  // rigorously the isolated largest eigenvalue
  } else {
    rep.bound = rho;   // (near-)degenerate top: residual only, conjectural
    rep.enclosed = 0;
  }
  rep.status = DFPT_OK;
  rep.ok = 1;
  Mat vm = v;
  ar->put(id, std::move(vm));
  return rep;
}

SpectralReport dfpt_dyn_stability(void* arena, uint64_t id, uint64_t dyn_matrix,
                                  double tol) {
  SpectralReport rep{DFPT_NOT_CONVERGED, 0.0, -1.0, 0, 0};
  Arena* ar = static_cast<Arena*>(arena);
  Mat* d = ar->get(dyn_matrix);
  if (!d) {
    rep.status = DFPT_MISSING_OPERAND;
    return rep;
  }
  if (d->rows() != d->cols()) {
    rep.status = DFPT_BAD_SHAPE;
    return rep;
  }
  Eigen::SelfAdjointEigenSolver<Mat> es(*d);
  if (es.info() != Eigen::Success) return rep;

  double mn = es.eigenvalues()(0);  // smallest
  Eigen::VectorXcd v = es.eigenvectors().col(0);  // soft-mode witness
  rep.value = mn;
  rep.bound = ((*d) * v - mn * v).norm();
  rep.status = DFPT_OK;
  rep.ok = (mn >= -tol) ? 1 : 0;  // stable iff no soft (negative) mode
  Mat vm = v;
  ar->put(id, std::move(vm));
  return rep;
}

}  // extern "C"
