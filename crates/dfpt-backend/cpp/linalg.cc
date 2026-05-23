#include "arena.h"
#include "dfpt_kernels.h"

using namespace dfpt;

namespace {
inline Arena* as_arena(void* p) { return static_cast<Arena*>(p); }
}  // namespace

extern "C" {

int dfpt_add(void* arena, uint64_t id, uint64_t a, uint64_t b) {
  Arena* ar = as_arena(arena);
  Mat *ma = ar->get(a), *mb = ar->get(b);
  if (!ma || !mb) return DFPT_MISSING_OPERAND;
  if (ma->rows() != mb->rows() || ma->cols() != mb->cols()) return DFPT_DIM_MISMATCH;
  ar->put(id, *ma + *mb);
  return DFPT_OK;
}

int dfpt_mul(void* arena, uint64_t id, uint64_t a, uint64_t b) {
  Arena* ar = as_arena(arena);
  Mat *ma = ar->get(a), *mb = ar->get(b);
  if (!ma || !mb) return DFPT_MISSING_OPERAND;
  if (ma->rows() != mb->rows() || ma->cols() != mb->cols()) return DFPT_DIM_MISMATCH;
  ar->put(id, ma->cwiseProduct(*mb));
  return DFPT_OK;
}

int dfpt_matmul(void* arena, uint64_t id, uint64_t a, uint64_t b) {
  Arena* ar = as_arena(arena);
  Mat *ma = ar->get(a), *mb = ar->get(b);
  if (!ma || !mb) return DFPT_MISSING_OPERAND;
  if (ma->cols() != mb->rows()) return DFPT_DIM_MISMATCH;
  ar->put(id, (*ma) * (*mb));
  return DFPT_OK;
}

int dfpt_lu_solve(void* arena, uint64_t id, uint64_t a, uint64_t b) {
  Arena* ar = as_arena(arena);
  Mat *ma = ar->get(a), *mb = ar->get(b);
  if (!ma || !mb) return DFPT_MISSING_OPERAND;
  if (ma->rows() != ma->cols()) return DFPT_BAD_SHAPE;
  if (ma->rows() != mb->rows()) return DFPT_DIM_MISMATCH;
  // PartialPivLU assumes an invertible matrix and silently returns inf/NaN on a
  // singular system; use the rank-revealing FullPivLU and reject singular inputs
  // (mirrors dfpt_inverse) so a degenerate solve is an error, not silent garbage.
  Eigen::FullPivLU<Mat> lu(*ma);
  if (!lu.isInvertible()) return DFPT_SINGULAR;
  ar->put(id, lu.solve(*mb));
  return DFPT_OK;
}

int dfpt_inverse(void* arena, uint64_t id, uint64_t a) {
  Arena* ar = as_arena(arena);
  Mat* ma = ar->get(a);
  if (!ma) return DFPT_MISSING_OPERAND;
  if (ma->rows() != ma->cols()) return DFPT_BAD_SHAPE;
  Eigen::FullPivLU<Mat> lu(*ma);
  if (!lu.isInvertible()) return DFPT_SINGULAR;
  ar->put(id, lu.inverse());
  return DFPT_OK;
}

int dfpt_axpy(void* arena, uint64_t id, double alpha_re, double alpha_im,
              uint64_t x, uint64_t y) {
  Arena* ar = as_arena(arena);
  Mat *mx = ar->get(x), *my = ar->get(y);
  if (!mx || !my) return DFPT_MISSING_OPERAND;
  if (mx->rows() != my->rows() || mx->cols() != my->cols()) return DFPT_DIM_MISMATCH;
  ar->put(id, Cd(alpha_re, alpha_im) * (*mx) + (*my));
  return DFPT_OK;
}

int dfpt_identity(void* arena, uint64_t id, long long n) {
  if (n <= 0) return DFPT_BAD_SHAPE;
  as_arena(arena)->put(id, Mat::Identity(n, n));
  return DFPT_OK;
}

}  // extern "C"
