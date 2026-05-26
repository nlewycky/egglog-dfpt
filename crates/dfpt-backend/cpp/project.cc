// D-E: the cutoff-projection morphism. A plane-wave field (density, potential,
// response) computed at a high energy cutoff can serve a lower-cutoff demand by
// PROJECTING onto the smaller basis: keep the low-|G| coefficients, zero the rest.
// This is the operator `P_{C'}` in `P_{C'}·Δρ_C` — idempotent (P² = P) and a real
// backend op producing a NEW handle, not a cache alias.
#include "arena.h"
#include "dfpt_kernels.h"

using namespace dfpt;

extern "C" {

// Project `src` onto the first `keep` plane waves (lowest |G|): copy the field and
// zero every coefficient at index >= keep. Toy convention: coefficients are ordered
// by ascending kinetic energy, and a cutoff-C field is nonzero only in [0, C); so a
// projection to C' < C exactly reproduces a fresh cutoff-C' field whenever the
// retained low-G coefficients are cutoff-independent (the toy's working assumption).
int dfpt_project_cutoff(void* arena, uint64_t id, uint64_t src, long long keep) {
  Arena* ar = static_cast<Arena*>(arena);
  Mat* m = ar->get(src);
  if (!m) return DFPT_MISSING_OPERAND;
  if (keep < 0) return DFPT_BAD_SHAPE;
  Mat out = *m;
  for (long long i = keep; i < out.rows(); ++i)
    for (long long j = 0; j < out.cols(); ++j)
      out(i, j) = Cd(0.0, 0.0);
  ar->put(id, std::move(out));
  return DFPT_OK;
}

}  // extern "C"
