# DFPT-in-egglog — Deepening Plan

> P0→P10 established the thesis end-to-end against analytic answers (72 tests,
> all green). This plan covers the **depth** work: turning the validated skeleton
> into something that does real physics, with sound certificates, on real
> hardware, under a real search. Ordered by leverage and dependency, not by the
> original phase numbering. The D1–D9 invariants from `plan.md` remain
> load-bearing; deepening must not weaken them, and each workstream keeps the
> analytic-oracle + call-count testing discipline.

## 0. What the depth is built on (honest inventory)

- **Real CPU numerics**: `CpuBackend` is Eigen/C++ throughout — there was never a
  mock backend, so "egglog drives real numerics" already holds on CPU.
- **GPU**: `dfpt-cuda` is real cuBLAS but covers only the dense subset (`dense`,
  `matmul`, `axpy`, `value_of`), real-valued, and does **not** implement the
  `Backend` trait.
- **Backend boundary**: `Handle` is now a backend-agnostic POD `{kind,id}` and the
  egglog binding drives `dyn Backend` (D-A1→A3 done) — a second backend slots in
  behind the trait without touching any rule. (The GPU kernel port, A4, remains.)
- **Identity/cache**: content-addressed store with a **scalar** `Level` and `>=`
  reuse (`store.rs::level_from_tol`) — tolerance only, no multi-dimensional quality.
- **Provenance/proofs**: provenance DAG retained per id; `proof_object` + rendering.
- **Tc**: regime-tagged (`TcRegime`). The Eliashberg path is now sound when its
  extreme eigenvalue is rigorously enclosed (Kato–Temple, D-B/B2), conjectural when
  (near-)degenerate. Allen-Dynes monotone path is sound by inversion.
- **Theory solver**: D5b `explain` interface over an **additive-λ toy** model.
- **CDCL(T) search**: an outer search (`cdcl.rs`) drives the theory solver —
  propagation prunes subtrees, conflicts learn nogoods, CEGAR refines conjectural
  clauses (D-F done). The screen does far fewer solves than brute force.
- **Toys everywhere**: 1D glide chain, site-basis Hermitian matrices, abelian C4
  for the operator reduction, additive λ. No real pseudopotentials, no QE.
- **Open seams** (designed, not built): D9 morphism algebra, D1-layer-3 quality
  relation, the CDCL outer loop, enclosure-producing numerics.

---

## D-A. Backend portability completion (D7) — *unblocker, low risk*

**Why.** D7 is *demonstrated* (Phase 10's `DenseBackend` agreement) but not
*completed*. `Handle.guard: Arc<ManagedTensor>` (`types.rs`) ties every handle to
the CPU `ArenaOwner`, so `GpuBackend` cannot produce `Handle`s, and the egglog
binding is hardcoded (`BackendRef = Arc<Mutex<CpuBackend>>`, `dfpt-egglog/src/lib.rs`).

**Build.**
- **A1 — decouple `Handle` from the arena.** ✅ DONE. `Handle` is now POD
  `{ kind, id }` (`Copy`); the RAII guard moved into the store's `Entry`. Removes
  the CPU-arena coupling that blocked every other backend.
- **A2 — promote introspection onto the trait.** ✅ DONE. `handle_of`, `named`,
  `report_of`, `spectral_report_of`, `tc_regime_of`, `scalar_above`,
  `pairing_eig_above` are now `Backend` trait methods (the binding calls only trait
  methods). `register_named`, `allen_dynes_lambda_star`, `proof_object` stay
  inherent (used on the concrete backend during setup, not by the binding).
- **A3 — backend-agnostic binding.** ✅ DONE. `register_primitives`/
  `new_dfpt_egraph` take `DynBackend = Arc<Mutex<dyn Backend + Send>>` (a *trait
  object*, not a generic — the `add_primitive!` macro emits a local struct that
  can't capture an enclosing fn's generic parameter). Callers' `Arc<Mutex<CpuBackend>>`
  coerces in; the binding names no concrete backend. Guarded by
  `tests/backend_agnostic.rs` and every existing egglog test (which now drive the
  dyn path). 83 tests green.
- **A4 — port the remaining GPU kernels** behind the trait: **complex** device
  storage (`cuDoubleComplex` — the system is `MatrixXcd`, GPU is real-only today),
  cuSOLVER `Zheevd` for `eig_state`/`eliashberg_max_eig`/`dyn_stability`, cuFFT for
  `fft`/`ifft`, matrix-free CG (cuBLAS) for `solve_sternheimer`, device
  elementwise/reductions for `add`/`mul`/`diag`/`abs2`/`weighted_reduce`.

**Test.** The full egglog suite (pipeline, symmetry, phase4–9), parameterized over
backend, runs on CPU and GPU with identical results; a `dyn Backend` swap touches
no rule. GPU non-determinism (atomic reductions) must not change handle ids (it
can't — ids hash provenance, D1b) but may perturb `value_of`; assert the
equivalence-class structure is byte-identical on real GPU (the D1b property test).

**Risk/seq.** A1→A2→A3 are cheap and unblock everything; A4 is incremental per
kernel. GPU FP64 is the throughput path, CPU the accuracy reference.

---

## D-B. Proof-producing numerics (D5b) — *the ambitious core* ✅ DONE (toy-scale)

**Why.** `plan.md` §7 names this "THE hard problem." Today the Sternheimer error
bound needs a **caller-supplied** `gap_lower` (`store.rs::solve_sternheimer`), and
the Eliashberg path is **unconditionally** `EliashbergNumerical`/conjectural. To
make D5b lemmas sound at the floating-point bottom, the kernels must produce
rigorous a-posteriori enclosures.

**Build.**
- **B1 — self-certifying Sternheimer.** ✅ DONE. With no caller `gap_lower`,
  `solve_sternheimer` derives `lambda_min` itself — it forms the deflated operator
  `A = P_c(H−ε)P_c + P_v` and takes its smallest eigenvalue — so the a-posteriori
  bound `‖x−x*‖ ≤ ‖r‖/λ_min` is produced without trusting a caller. (Forming `A` is
  an O(n³) *certificate* cost separate from the matrix-free solve; the matrix-free
  verified-Lanczos lower bound for large systems is the remaining step.) Test:
  `gap_lower = None` self-certifies and the bound dominates the true error.
- **B2 — rigorous Eliashberg inclusion.** ✅ DONE. `eliashberg_max_eig` now uses the
  **Rayleigh quotient** `μ = vᴴKv` (error O(ε²), the value that makes the bound
  rigorous) and a **Kato–Temple** enclosure `ρ²/gap` using the gap to the next
  eigenvalue. An **isolated** max (gap > residual) is rigorously enclosed →
  `TcRegime::EliashbergEnclosed` (`is_sound() == true`); a **(near-)degenerate** max
  cannot be isolated → `EliashbergNumerical` (conjectural). So the sound/conjectural
  split is now *structural* (isolated vs degenerate), exactly the D5b "✓ if invested
  in" row. Wired into `SpectralReport.enclosed`, the Phase-7 regime tag, and the
  per-point verdict the Phase-8b cert reads. (Note: an enclosed eigenvalue makes a
  *per-point* Tc verdict sound; a *region* clause over the non-monotone λ→Tc map
  stays conjectural — a separate, honest limitation.)
- **B3 — end-to-end Farkas bound.** ✅ DONE. `lambda_eph_bound` computes a certified
  upper bound `λ ≤ Σ wᵢ(|gᵢ|² + δᵢ)` where each `δᵢ ≥ 0` is a per-mode enclosure on
  `|gᵢ|²` (propagated from that mode's B1 Sternheimer error bound in a full pipeline).
  The nonneg-sum certificate is sound: `bound < λ* ⇒ λ < λ*` permanently; a `λ*` inside
  the error band `[λ, bound]` is only conjectural (needs tighter enclosures or a real
  solve). Test: the bound rigorously dominates the true λ and gates soundly.

**Test.** The Phase-8b certificate-class-integrity test *flips*: an
Eliashberg-derived lemma becomes **sound** exactly when the enclosure is invested
in, conjectural otherwise. Property tests: the computed value is always inside the
returned interval under randomized inputs.

**Risk/seq.** Rigorous numerics is research-grade (verified eigensolvers / interval
arithmetic). Highest novelty, highest risk. Independent of D-A. Unblocks sound
clauses in D-F.

---

## D-C. Real physics & QE validation — *the credibility milestone*

**Why.** Every test uses analytic toys. Phase-10's real exit ("a small real
molecule/crystal phonon matches a QE reference") is unmet.

**Build.**
- **C1 — a real (small) plane-wave system**: a genuine local potential, real k/q
  meshes, occupied-state count, kinetic operator applied matrix-free via the FFT
  path (needs D-A4's cuFFT for realistic sizes).
- **C2 — align symmetry conventions with QE exactly**: the Seitz
  fractional-translation phase, the `igk`/FFT-grid index map, time-reversal, and
  the gauge used to symmetrize the induced potential. `plan.md` §7 flags a
  wavefunction-vs-perturbation convention mismatch as a *silent* wrong-answer bug;
  the Phase-4 nonsymmorphic phase test is the guard, extended to QE's `rotate_wfc`.
- **C3 — a QE FFI or a frozen QE reference dataset** for a small phonon at a
  q-point.

**Test.** Phonon frequency / dynamical-matrix eigenvalue vs QE within tolerance;
the e-ph vertex against a QE `elph` reference; handle-id determinism across the
QE path.

**Risk/seq.** QE convention alignment is the classic silent-bug source. Depends on
D-A (GPU FFT) for realistic sizes.

---

## D-D. Symmetry & morphism algebra depth (D4 operator-level, D9)

**Why.** The operator reduction used **abelian C4** (1×1 blocks); D9's symbolic
morphism algebra was **never built** (partners are derived by direct
`apply_symmetry` calls, not by saturating `apply (compose g2 g1) x`); the
projective factor system **ω** is unhandled.

**Build.**
- **D1 — the egglog morphism datatype + rewrites**: `(datatype Morphism)`,
  `(rewrite (apply id x) x)`, `(rewrite (apply g2 (apply g1 x)) (apply (compose g2 g1) x))`,
  with `compose`/`inverse` on the **central extension carrying ω** (nonsymmorphic /
  double groups). §7 unit test: compose two glides, check against direct
  double-application *including phase* — the naive ω-dropping rewrite must fail it.
- **D2 — genuine 2D-irrep operator reduction**: a C4v/D3 toy with character table /
  projection operators `P_Γ = (d_Γ/|G|) Σ_g χ*_Γ(g) U_g`; multi-dimensional blocks
  (block dim 2 < full), irrep classification of the 3·N_at perturbations,
  symmetrization rebuilding the full dynamical matrix.
- **D3 — degenerate `D(S)` + time-reversal threaded through Phase-5/6** (not just
  the isolated Phase-4 tests).

**Test.** ω round-trip (two glides); irreducible-perturbation count = little-group
irrep count < 3·N_at; symmetrized response == brute force; `apply S⁻¹ (apply S x)`
collapses **symbolically** — assert the backend `apply_symmetry` is *not* called
when the chain cancels (the D9 payoff).

**Risk/seq.** Real group theory; the ω central extension is the subtle correctness
trap. Orthogonal to D-A/D-B.

---

## D-E. Quality relation & cache realism (D1 layer 3, D6)

**Why.** The store models quality as a **scalar** `Level` with `>=` reuse
(`store.rs::level_from_tol`) — tolerance only. D1 layer 3 wants the append-only
`cached-result(SemanticId, Quality, TensorHandle)` relation with a **directed,
per-knob** `CanServe` (tolerance serves directly; cutoff via a **projection
morphism** `P₆₀·Δρ₈₀`; k-mesh via accuracy intent), and the **phantom-quality
guard** (never join multi-dimensional quality).

**Build.**
- **E1 — multi-dimensional `Quality { cutoff, kmesh, tol }`**; the append-only
  relation; `CanServe(requested, available)` directed per-knob; the cutoff
  projection morphism (a real backend op producing a *new* handle, not a lookup).
- **E2 — the egglog `cached-result`/`demand`/`solve-requested` relations** from §5;
  the phantom-quality guard test (§6: incomparable rows A=(80,4×4×4),
  B=(60,8×8×8); a demand for their join must **not** reuse and must raise exactly
  one solve).
- **E3 — on-disk provenance + cache persistence** (provenance already exists) with
  an eviction policy that preserves expensive base solves (§7 risk).

**Test.** The §6 identity-layer / phantom-quality / CanServe-correctness tests;
cross-session reuse (persist → reload → re-derive → cache hit).

**Risk/seq.** The phantom-quality merge is a soundness trap (§7); on-disk format is
engineering, not research. Independent; can proceed standalone.

---

## D-F. Close the CDCL(T) loop (the outer search + CEGAR)

**Why.** Phase 8b built the theory solver's *explain* interface; the outer CDCL
search that *consumes* the lemmas (decision trail, propagation, conflict-driven
backjumping, clause DB, CEGAR refinement of conjectural clauses) is not built. The
plan calls it "off-the-shelf," but a working screening demo needs it.

**Build.**
- **F1 — CDCL(T) driver.** ✅ DONE (`cdcl.rs`). DFS over feature decisions calling
  `DfptTheory::propagate` (sound surrogate prune before any solve) and
  `explain_conflict` (minimal core → persistent **nogood**); learned clauses prune
  symmetric subtrees; conflict-directed backjumping returns the core's deepest level.
- **F2 — CEGAR refinement.** ✅ DONE. SOUND clauses prune permanently; `cegar_refine`
  re-verifies each CONJECTURAL clause with the authoritative solve (probing the
  strongest completion — rigorous for the monotone-additive λ) and drops it on a
  counterexample. Test: a conjectural over-prune is detected and refined; no sound
  clause ever excludes a real solution.
- **F3 — end-to-end screen.** ✅ DONE (`examples/cdcl_screen.rs`, `tests/cdcl.rs`).
  On an 81-candidate space the search does **15 authoritative solves vs 81** brute
  force (22 subtrees pruned by theory propagation), finds exactly the brute-force
  solution set, and CEGAR recovers a conjecturally over-pruned region. 86 tests green.
  (Backjumps don't fire on the monotone-additive toy — propagation already prunes at
  the shallowest refuting level — but the mechanism is in place for non-monotone Ts.)
- **F4 — salience-ranked narration & extraction** *(a focusing heuristic, deferred
  behind correctness)*. Today the proof object's `because_chain` narrates **every**
  operand branch — complete and correct, but verbose; and `explain_conflict` builds
  a minimal core over the *complete* derivation. On a large search you want to focus:
  a single "because X dominates" chain for humans, and the **most economical**
  refuting derivation for the lemma (D5b: "cost = distinct frontier variables
  touched"). That needs a salience metric — for a `weighted_reduce` node the largest
  `weight × |term|` is well-defined; for a general operator it needs a sensitivity
  the system does not track. **This is a performance / attention optimization with a
  correctness cost**: it trades completeness for brevity and speed, so it lands only
  *after* the complete path is correct, and a salient choice must **never** drop a
  branch that changes a lemma's truth (sound lemmas stay defined over the complete
  core; salience only reorders/prunes the *narration* and the *search*, not the
  certificate). Revisit when verbosity or extraction cost is a *measured* problem on
  a real-scale sweep — not before.

**Test.** Search completeness vs brute force; no sound clause ever over-prunes; a
conjectural over-prune is detected and refined; clause-learning reduces solve count
vs naive enumeration (the payoff). For F4: a salience-focused chain/derivation must
agree with the complete one on every *sound* lemma's validity region.

**Risk/seq.** Low (off-the-shelf CDCL); the value is the integration demo. Depends
on D-B for *sound* Eliashberg clauses (without it, anything through Eliashberg is
conjectural — still works, just more refinement).

---

## D-G. Quantitative order-parameter / response detection (beyond mean-field)

**Why.** The `examples/` now carry a **mechanism-blind superconductivity detector**
(`universal_detector.rs`, plus `lead_superconductivity`, `superconductivity_mechanisms`,
`uge2`): superconductivity is found by the *universal* signatures — the Cooper/
Thouless instability `λ_max(K) ≥ 1` (the glue is an opaque kernel, D7/D8) and the
**Meissner** test (a *charged* condensate, which separates a superconductor from a
neutral superfluid; zero resistance alone does not). The gap eigenvector gives the
symmetry (s/d/p/s±/triplet) for free. But this is **mean-field / instability-level**:
`λ_max ≥ 1` plus a charge flag asserted as metadata. It cannot see phase coherence.

**Build.**
- **G1 — superfluid stiffness / Meissner as a computed observable.** Compute the
  superfluid weight `D_s` (static transverse current-current response) / London
  penetration depth `λ_L` from the condensate, rather than asserting `Charged` as a
  fact. A backend kernel + a `dfpt-meissner?`/`dfpt-stiff?` predicate (the comparison
  in the backend, D1b). `D_s > 0` is the rigorous Meissner signature.
- **G2 — phase coherence vs pairing.** Distinguish a true (phase-coherent) condensate
  from mere pairing without coherence — the regimes the bare instability criterion
  gets wrong: 2D **BKT** (stiffness, not a mean-field `T_c`), the **pseudogap** /
  preformed pairs (pairing amplitude without phase order), and the **BEC–BCS
  crossover**. The discriminator is `D_s > 0` (coherence), not `Δ ≠ 0` (pairing).
- **G3 — fold the detector into the search.** Gate `Superconducting` on
  `condensate ∧ stiffness > 0` (computed) instead of `condensate ∧ Charged` (asserted),
  so the CDCL(T) search (D-F) prunes on a genuine response, not a metadata flag.

**Test.** A neutral condensate (³He / neutron matter) is a superfluid (`D_s` for the
*gauge* field = 0) while a charged one with the same gap is a superconductor; a 2D
toy with a pairing amplitude but zero stiffness is *not* flagged superconducting
(catches the BKT/pseudogap failure of the bare instability test); the existing
14-mechanism sweep still all read superconducting via the computed stiffness.

**Risk/seq.** Moderate: the response-function computation is real physics (a
current-current correlator), but tractable for the toys. Independent of the others;
makes the detector robust where the mean-field criterion is known to fail.

---

## Sequencing & priority

1. **Unblock first**: D-A1→A3 (decouple `Handle`, generic binding) — cheap,
   high-leverage; unblocks GPU parity and any real-size work.
2. **Cheapest end-to-end win**: D-F over the existing toy theory — a working
   screening demo that exercises the whole stack.
3. **Highest novelty (parallel research track)**: D-B (proof-producing numerics).
4. **Highest realism**: D-C (QE), once D-A4 gives realistic sizes.
5. **Independent depth, pick by interest**: D-D (morphisms/irreps), D-E (quality/cache),
   D-G (quantitative Meissner/stiffness detection — makes the universal detector robust).

**Recommended first slice:** D-A1→A3 + D-F → a working end-to-end screening demo on
the real CPU backend; then D-B and D-C for soundness and realism.

## Deliberately deferred

- A second *symbolic* engine — D7 is about the *numerical* boundary; per D7 we
  commit to egglog.
- Reverse-edge provenance index (D6) — only if symbolic re-derivation is a
  *measured* bottleneck.
- Distributed / MPI tensors — until a single-GPU real system is validated.
- **Salience-ranked explanation / search focusing (D-F4)** — a focusing heuristic
  that trades a little completeness for brevity and speed. Correctness first: the
  current `because_chain` narrates every branch and lemmas are minimal over the
  complete core. Rank-and-prune only when verbosity or extraction cost is a
  *measured* problem on a large hard sweep, and never let salience drop a branch
  that changes a lemma's truth. (Noted now so the tradeoff isn't forgotten at scale.)
