// Weighted reductions over the irreducible set (Phase 5) and the electron-phonon
// vertex contraction (Phase 6).
#include "arena.h"
#include "dfpt_kernels.h"

using namespace dfpt;

extern "C" {

// sum_i weights[i] * tensor(handles[i]); all terms share a shape. The weight-
// generic reduce: weights all 1 over the full mesh is the naive sum (the oracle).
int dfpt_weighted_reduce(void* arena, uint64_t id, const double* weights,
                         const uint64_t* handles, size_t n) {
  if (n == 0) return DFPT_BAD_SHAPE;
  Arena* ar = static_cast<Arena*>(arena);
  Mat* first = ar->get(handles[0]);
  if (!first) return DFPT_MISSING_OPERAND;
  Mat acc = weights[0] * (*first);
  for (size_t i = 1; i < n; ++i) {
    Mat* m = ar->get(handles[i]);
    if (!m) return DFPT_MISSING_OPERAND;
    if (m->rows() != acc.rows() || m->cols() != acc.cols()) return DFPT_DIM_MISMATCH;
    acc += weights[i] * (*m);
  }
  ar->put(id, std::move(acc));
  return DFPT_OK;
}

// Electron-phonon matrix element g = <psi_out| dV |psi_in> = psi_outᴴ dV psi_in,
// a 1x1 scalar. psi_*: n x 1, dV: n x n.
int dfpt_eph_vertex(void* arena, uint64_t id, uint64_t psi_out, uint64_t dv,
                    uint64_t psi_in) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat *po = ar->get(psi_out), *mv = ar->get(dv), *pi = ar->get(psi_in);
  if (!po || !mv || !pi) return DFPT_MISSING_OPERAND;
  if (po->cols() != 1 || pi->cols() != 1 || mv->rows() != mv->cols()) return DFPT_BAD_SHAPE;
  if (po->rows() != mv->rows() || mv->cols() != pi->rows()) return DFPT_DIM_MISMATCH;
  Cd g = (po->adjoint() * (*mv) * (*pi))(0, 0);
  Mat r(1, 1);
  r(0, 0) = g;
  ar->put(id, std::move(r));
  return DFPT_OK;
}

}  // extern "C"
