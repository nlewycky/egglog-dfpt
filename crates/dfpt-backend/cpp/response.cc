// D-G: order-parameter RESPONSE observables (beyond the mean-field pairing test).
//
// Superfluid stiffness (helicity at zero twist) of the pair field on a ring:
//   D_s = (1/N) Σ_j Re( conj(Δ_j) Δ_{j+1} ).
// It measures PHASE COHERENCE: |Δ|² for a uniform phase (a rigid condensate -> a
// Meissner response when charged), but ~0 for incoherent / winding phases
// (preformed pairs / a pseudogap: local pairing Δ≠0 yet no phase order, so NOT a
// superconductor). This is exactly the discriminator the bare pairing instability
// (λ_max ≥ 1) cannot see.
#include "arena.h"
#include "dfpt_kernels.h"

using namespace dfpt;

extern "C" {

int dfpt_superfluid_weight(void* arena, uint64_t id, uint64_t delta) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat* d = ar->get(delta);
  if (!d) return DFPT_MISSING_OPERAND;
  if (d->cols() != 1 || d->rows() < 1) return DFPT_BAD_SHAPE;
  const Eigen::Index n = d->rows();
  double ds = 0.0;
  for (Eigen::Index j = 0; j < n; ++j) {
    const Cd a = (*d)(j, 0);
    const Cd b = (*d)((j + 1) % n, 0);  // periodic ring
    ds += (std::conj(a) * b).real();
  }
  Mat m(1, 1);
  m(0, 0) = Cd(ds / static_cast<double>(n), 0.0);
  ar->put(id, std::move(m));
  return DFPT_OK;
}

}  // extern "C"
