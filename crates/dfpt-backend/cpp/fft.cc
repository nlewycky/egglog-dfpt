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

// 3D FFT (D-C C2) of a flattened row-major (n1,n2,n3) column vector — separable, as
// 1D FFTs along each axis. Inverse carries the full 1/(n1·n2·n3) normalization (each
// Eigen `inv` contributes 1/nᵢ), so fft3_fwd ∘ fft3_inv is the identity. This is the
// dense FFT box a plane-wave wavefunction is scattered onto (via the `nl` index map)
// to apply a local potential in real space.
int dfpt_fft3(void* arena, uint64_t id, uint64_t x, long long n1, long long n2,
              long long n3, int inverse) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat* mx = ar->get(x);
  if (!mx) return DFPT_MISSING_OPERAND;
  const long long n = n1 * n2 * n3;
  if (mx->cols() != 1 || mx->rows() != n) return DFPT_BAD_SHAPE;

  std::vector<Cd> buf(static_cast<size_t>(n));
  for (long long i = 0; i < n; ++i) buf[static_cast<size_t>(i)] = (*mx)(i, 0);

  Eigen::FFT<double> fft;
  auto fftline = [&](long long count, long long stride, long long base) {
    std::vector<Cd> line(static_cast<size_t>(count)), out;
    for (long long j = 0; j < count; ++j) line[static_cast<size_t>(j)] = buf[static_cast<size_t>(base + j * stride)];
    if (inverse) fft.inv(out, line); else fft.fwd(out, line);
    for (long long j = 0; j < count; ++j) buf[static_cast<size_t>(base + j * stride)] = out[static_cast<size_t>(j)];
  };
  // axis 3 (innermost, stride 1)
  for (long long i1 = 0; i1 < n1; ++i1)
    for (long long i2 = 0; i2 < n2; ++i2) fftline(n3, 1, (i1 * n2 + i2) * n3);
  // axis 2 (stride n3)
  for (long long i1 = 0; i1 < n1; ++i1)
    for (long long i3 = 0; i3 < n3; ++i3) fftline(n2, n3, i1 * n2 * n3 + i3);
  // axis 1 (stride n2·n3)
  for (long long i2 = 0; i2 < n2; ++i2)
    for (long long i3 = 0; i3 < n3; ++i3) fftline(n1, n2 * n3, i2 * n3 + i3);

  Mat r(n, 1);
  for (long long i = 0; i < n; ++i) r(i, 0) = buf[static_cast<size_t>(i)];
  ar->put(id, std::move(r));
  return DFPT_OK;
}

}  // extern "C"
