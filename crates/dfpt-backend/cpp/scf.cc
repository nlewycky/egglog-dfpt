// Backend-owned self-consistency loops (D2). egglog launches one of these once
// and records the result; it never advances iterates. Convergence is decided
// here by numerics, with a hard max_iter cap so the loop always halts.
#include "arena.h"
#include "dfpt_kernels.h"

#include <cmath>

using namespace dfpt;

extern "C" {

SolveReport dfpt_scf_linear(void* arena, uint64_t id, uint64_t A, uint64_t U,
                            uint64_t vext, double mix, double tol,
                            long long max_iter) {
  SolveReport rep{DFPT_NOT_CONVERGED, 0, 0.0, -1.0, -1.0, -1.0};
  Arena* ar = static_cast<Arena*>(arena);
  Mat *mA = ar->get(A), *mU = ar->get(U), *mv = ar->get(vext);
  if (!mA || !mU || !mv) {
    rep.status = DFPT_MISSING_OPERAND;
    return rep;
  }
  if (mA->rows() != mA->cols() || mU->rows() != mU->cols() ||
      mA->rows() != mU->rows() || mv->rows() != mA->rows() || mv->cols() != 1) {
    rep.status = DFPT_DIM_MISMATCH;
    return rep;
  }

  const Eigen::Index n = mv->rows();
  Mat x = Mat::Zero(n, 1);          // initial guess
  for (long long it = 1; it <= max_iter; ++it) {
    Mat v = (*mv) + (*mU) * x;      // effective field  vext + U x
    Mat fx = (*mA) * v;             // response apply   A (vext + U x)
    Mat x_new = mix * fx + (1.0 - mix) * x;
    double resid = (x_new - x).norm();
    x = std::move(x_new);
    rep.iterations = it;
    rep.residual = resid;
    if (resid < tol) {
      rep.status = DFPT_OK;
      break;
    }
    if (!std::isfinite(resid) || resid > 1e15) {  // diverged: bail early
      rep.status = DFPT_NOT_CONVERGED;
      break;
    }
  }
  // Store the iterate regardless; the caller gates on rep.status (never treat a
  // non-converged result as a fixed point, D2).
  ar->put(id, std::move(x));
  return rep;
}

}  // extern "C"
