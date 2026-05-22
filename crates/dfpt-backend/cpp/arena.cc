#include "arena.h"
#include "dfpt_kernels.h"

using namespace dfpt;

namespace {
inline Arena* as_arena(void* p) { return static_cast<Arena*>(p); }
}  // namespace

extern "C" {

void* dfpt_arena_new(void) { return new Arena(); }

void dfpt_arena_free(void* arena) { delete as_arena(arena); }

size_t dfpt_arena_size(void* arena) { return as_arena(arena)->count(); }

int dfpt_exists(void* arena, uint64_t id) {
  return as_arena(arena)->get(id) != nullptr ? 1 : 0;
}

void dfpt_drop(void* arena, uint64_t id) { as_arena(arena)->evict(id); }

void dfpt_make_scalar(void* arena, uint64_t id, double re, double im) {
  Mat m(1, 1);
  m(0, 0) = Cd(re, im);
  as_arena(arena)->put(id, std::move(m));
}

void dfpt_make_dense(void* arena, uint64_t id, long long rows, long long cols,
                     const double* data, size_t n) {
  Mat m(rows, cols);
  size_t k = 0;
  for (long long i = 0; i < rows; ++i)
    for (long long j = 0; j < cols; ++j)
      m(i, j) = (k < n) ? Cd(data[k++], 0.0) : Cd(0.0, 0.0);
  as_arena(arena)->put(id, std::move(m));
}

void dfpt_make_dense_complex(void* arena, uint64_t id, long long rows, long long cols,
                             const double* re, const double* im, size_t n) {
  Mat m(rows, cols);
  size_t k = 0;
  for (long long i = 0; i < rows; ++i)
    for (long long j = 0; j < cols; ++j) {
      m(i, j) = (k < n) ? Cd(re[k], im[k]) : Cd(0.0, 0.0);
      ++k;
    }
  as_arena(arena)->put(id, std::move(m));
}

ScalarSummary dfpt_value_of(void* arena, uint64_t id) {
  ScalarSummary s{0.0, 0.0, 0.0, 0, 0, 0};
  Mat* m = as_arena(arena)->get(id);
  if (!m) return s;
  s.present = 1;
  s.rows = m->rows();
  s.cols = m->cols();
  s.norm = m->norm();
  if (m->size() > 0) {
    s.real = (*m)(0, 0).real();
    s.imag = (*m)(0, 0).imag();
  }
  return s;
}

}  // extern "C"
