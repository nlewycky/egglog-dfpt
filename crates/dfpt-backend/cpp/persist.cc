// D-E E3: read a tensor's full complex data out of the arena so it can be persisted
// to disk and re-injected in a later session (cross-run cache reuse / learning).
// Row-major to match dfpt_make_dense_complex, so a read/write round-trip is exact.
#include "arena.h"
#include "dfpt_kernels.h"

using namespace dfpt;

extern "C" {

int dfpt_tensor_dims(void* arena, uint64_t id, long long* rows, long long* cols) {
  Mat* m = static_cast<Arena*>(arena)->get(id);
  if (!m) return DFPT_MISSING_OPERAND;
  *rows = m->rows();
  *cols = m->cols();
  return DFPT_OK;
}

// Fill `re`/`im` (length n = rows*cols, row-major) with the tensor's coefficients.
int dfpt_tensor_read(void* arena, uint64_t id, double* re, double* im, size_t n) {
  Mat* m = static_cast<Arena*>(arena)->get(id);
  if (!m) return DFPT_MISSING_OPERAND;
  if (static_cast<size_t>(m->rows() * m->cols()) > n) return DFPT_BAD_SHAPE;
  size_t k = 0;
  for (long long i = 0; i < m->rows(); ++i)
    for (long long j = 0; j < m->cols(); ++j) {
      Cd v = (*m)(i, j);
      re[k] = v.real();
      im[k] = v.imag();
      ++k;
    }
  return DFPT_OK;
}

}  // extern "C"
