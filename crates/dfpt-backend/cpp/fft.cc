// FFT kernel (Phase 5 / plan §1). Uses Eigen's unsupported FFT module (kissfft
// backend by default; define EIGEN_FFTW_DEFAULT + link fftw3 to swap in FFTW).
// Operates on a column vector (n x 1). The real backend applies the kinetic
// operator in G-space via this, so H is applied matrix-free (never formed).
#include "arena.h"
#include "dfpt_kernels.h"

#include <vector>
#include <unsupported/Eigen/FFT>

using namespace dfpt;

extern "C" {

int dfpt_fft(void* arena, uint64_t id, uint64_t x, int inverse) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat* mx = ar->get(x);
  if (!mx) return DFPT_MISSING_OPERAND;
  if (mx->cols() != 1) return DFPT_BAD_SHAPE;  // vector transform only

  const Eigen::Index n = mx->rows();
  Eigen::FFT<double> fft;
  std::vector<Cd> in(static_cast<size_t>(n)), out;
  for (Eigen::Index i = 0; i < n; ++i) in[static_cast<size_t>(i)] = (*mx)(i, 0);

  if (inverse) {
    fft.inv(out, in);  // includes the 1/n normalization
  } else {
    fft.fwd(out, in);
  }

  Mat r(n, 1);
  for (Eigen::Index i = 0; i < n; ++i) r(i, 0) = out[static_cast<size_t>(i)];
  ar->put(id, std::move(r));
  return DFPT_OK;
}

}  // extern "C"
