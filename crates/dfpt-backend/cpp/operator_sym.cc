// Operator-level symmetry reduction (Phase 4b, D4). Two backend ops support the
// irrep / orbit reduction of the Sternheimer operator:
//   - hstack: assemble the per-perturbation response columns into the full
//     response matrix. The *symmetrization* that rebuilds the full response from
//     the irreducible set is "apply the group op to the representative solution,
//     then hstack the columns" — orchestrated outside, tensor work here.
//   - block_offdiag_norm: the Frobenius norm of the entries OUTSIDE a given block
//     partition, a backend-computed scalar witnessing that a symmetry-adapted
//     change of basis block-diagonalizes the operator (Schur). Used as a test
//     observable (D1b: a scalar, never a rule premise).
#include "arena.h"
#include "dfpt_kernels.h"

#include <cmath>
#include <vector>

using namespace dfpt;

extern "C" {

int dfpt_hstack(void* arena, uint64_t id, const uint64_t* handles, size_t n) {
  if (n == 0) return DFPT_BAD_SHAPE;
  Arena* ar = static_cast<Arena*>(arena);
  Mat* c0 = ar->get(handles[0]);
  if (!c0) return DFPT_MISSING_OPERAND;
  if (c0->cols() != 1) return DFPT_BAD_SHAPE;  // column vectors only
  const Eigen::Index r = c0->rows();
  Mat out(r, static_cast<Eigen::Index>(n));
  for (size_t j = 0; j < n; ++j) {
    Mat* cj = ar->get(handles[j]);
    if (!cj) return DFPT_MISSING_OPERAND;
    if (cj->rows() != r || cj->cols() != 1) return DFPT_DIM_MISMATCH;
    out.col(static_cast<Eigen::Index>(j)) = cj->col(0);
  }
  ar->put(id, std::move(out));
  return DFPT_OK;
}

int dfpt_diag(void* arena, uint64_t id, uint64_t x) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat* v = ar->get(x);
  if (!v) return DFPT_MISSING_OPERAND;
  if (v->cols() != 1) return DFPT_BAD_SHAPE;  // column vector -> diagonal matrix
  const Eigen::Index n = v->rows();
  Mat m = Mat::Zero(n, n);
  for (Eigen::Index i = 0; i < n; ++i) m(i, i) = (*v)(i, 0);
  ar->put(id, std::move(m));
  return DFPT_OK;
}

int dfpt_block_offdiag_norm(void* arena, uint64_t id, uint64_t A,
                            const long long* block_sizes, size_t nblocks) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat* a = ar->get(A);
  if (!a) return DFPT_MISSING_OPERAND;
  if (a->rows() != a->cols()) return DFPT_BAD_SHAPE;
  const Eigen::Index n = a->rows();

  // Map each index to its block; the partition must cover exactly n.
  std::vector<long long> blk(static_cast<size_t>(n));
  long long off = 0;
  for (size_t k = 0; k < nblocks; ++k) {
    for (long long t = 0; t < block_sizes[k]; ++t) {
      if (off >= n) return DFPT_BAD_SHAPE;
      blk[static_cast<size_t>(off++)] = static_cast<long long>(k);
    }
  }
  if (off != n) return DFPT_BAD_SHAPE;

  double s = 0.0;
  for (Eigen::Index i = 0; i < n; ++i)
    for (Eigen::Index j = 0; j < n; ++j)
      if (blk[static_cast<size_t>(i)] != blk[static_cast<size_t>(j)])
        s += std::norm((*a)(i, j));  // std::norm = squared magnitude

  Mat m(1, 1);
  m(0, 0) = Cd(std::sqrt(s), 0.0);
  ar->put(id, std::move(m));
  return DFPT_OK;
}

}  // extern "C"
