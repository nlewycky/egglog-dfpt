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

## D-C. Real physics & QE validation — *the credibility milestone* — IN PROGRESS

**Why.** Every test uses analytic toys. Phase-10's real exit ("a small real
molecule/crystal phonon matches a QE reference") is unmet. (QE is built at `~/q-e`:
`pw.x`, `ph.x`, `alpha2f.x`. Chosen to validate on CPU first — the science de-risk —
before the GPU port A4, which is blocked locally by CUDA 12.4 < Blackwell sm_120.)

**Build.**
- **C1 — a real (small) plane-wave system**: ✅ DONE (`backend/src/planewave.rs`,
  `tests/planewave_operator.rs`). `PlaneWaveBasis` builds the real 3D G-vector basis
  under the QE Rydberg cutoff (`|k+G|² ≤ ecut`, bohr⁻¹/Ry) + the kinetic diagonal +
  the 2,3,5-smooth FFT box (QE's `allowed`). The **kinetic operator** is `diag(|k+G|²)`
  and the **local potential** is applied matrix-free via the FFT dual-space path
  (`apply_local_potential`, a default trait method composing ifft/diag/matmul/fft):
  `ψ(G)→ψ(r)→V(r)·ψ(r)→(Vψ)(G)`. Validated that the FFT path equals the *independently
  built* analytic convolution operator `V_{G,G'}=Ṽ(G−G')` for a cosine potential, that
  a constant V acts as `V0·I`, the kinetic ladder is exact, `H=T+V` is Hermitian, and
  the cosine potential lowers the ground state below the bare kinetic minimum (the
  nearly-free-electron gap). (Matrix-free FFT at realistic 3D sizes still wants A4's
  cuFFT + the sparse-G↔dense-grid `igk` map — a C2 item.)
- **C2 — align symmetry conventions with QE exactly**: ✅ DONE. (i) PW-basis
  cutoff conventions pinned vs a real `pw.x` Si-FCC run (`tests/planewave_qe.rs`): exact
  G-counts **169** (wfc@Γ) / **1459** (density, 4×), free-electron ladder, `2,3,5`-smooth
  FFT rule — catching the factor-of-½ / missing-4× bugs. (ii) The **`igk`/FFT-grid index
  map** (`PlaneWaveBasis::fft_map` + a 3D FFT kernel `fft3`, `tests/fft_grid_map.rs`):
  the QE `nl` scatter from the sparse G-basis to the dense FFT box, validated
  **injective** at adequate dims and **aliasing** when the box is too small (the silent
  wrong-answer bug, and why the density grid must hold the full sphere); scatter→ifft3→
  fft3→gather round-trips; a real V(r) gives a Hermitian operator — generalizing the
  matrix-free local potential to real 3D systems. (iii) Seitz phase + time-reversal:
  validated in 1D (`tests/seitz.rs`, Phase-4 + D3). (iv) The **`rotate_wfc` Seitz gauge
  on the 3D G-grid** (`PlaneWaveBasis::seitz_matrix`, `tests/rotate_wfc.rs`): the G→SG
  permutation (integer point op on Miller indices) + the fractional-translation phase
  `e^{-i2π(k+SG)·τ}` (crystallographic convention). Validated: the operator is unitary
  and commutes with the kinetic T; a glide `{Mx|(0,0,½)}`-symmetric potential
  `V=sin(2πx)sin(2πz)` gives `[U_glide, H]=0` only **with** the phase — the plain mirror
  (`τ=0`) does NOT commute, so the nonsymmorphic-phase guard now holds in 3D with a
  genuine G-permutation (the silent wrong-answer bug §7 flags). *(Bit-for-bit against a
  QE wavefunction dump would additionally pin QE's exact storage/igk ordering — a
  separate binary-I/O step; the physics convention is validated here.)*
- **C3 — a QE FFI or a frozen QE reference dataset**: 🔶 STARTED. Frozen `pw.x` Si SCF
  reference captured (`references/qe_si_scf.in`, −15.614 Ry, grid numbers above). The
  **superconductivity pipeline is built + validated**: `eliashberg_moments` (default
  trait method) turns a tabulated α²F(ω) into `(λ, ω_log, ω̄₂)` — `λ=2∫α²F/ω`,
  `ω_log=exp[(2/λ)∫(α²F/ω)lnω]` — bridging a (QE) el-ph spectrum to `allen_dynes`.
  Validated analytically (constant box: `λ=2C·ln(ω2/ω1)`, `ω_log=√(ω1ω2)`; narrow peak
  ⇒ Einstein) and on **lead**: a physically-shaped two-peak Pb α²F gives λ=1.583,
  ω_log=59.7 K, **Tc=7.15 K** (experiment 7.2 K) — *deriving* the (λ, ω_log) that
  `materials.rs` hard-codes (1.55, 61.26 K) rather than asserting them
  (`tests/a2f_pipeline.rs`). REMAINING: source α²F from a **converged QE el-ph run**
  (a `ph.x` `electron_phonon` + `matdyn la2F` chain for Pb — runs on this box for the
  SCF; the converged el-ph double-delta is a cloud-scale compute) to replace the
  literature-shaped α²F with a QE-derived one.

**Test.** Phonon frequency / dynamical-matrix eigenvalue vs QE within tolerance;
the e-ph vertex against a QE `elph` reference; handle-id determinism across the
QE path.

**Risk/seq.** QE convention alignment is the classic silent-bug source. Depends on
D-A (GPU FFT) for realistic sizes.

---

## D-D. Symmetry & morphism algebra depth (D4 operator-level, D9) — ✅ DONE

**D9 morphism algebra: ✅ DONE** (`tests/morphism.rs`, `examples/morphism_algebra.rs`).
**D2 2D-irrep operator reduction: ✅ DONE** (`backend/tests/irrep.rs`,
`examples/irrep_reduction.rs`). **D3 Phase-5/6 threading: ✅ DONE** (`backend/tests/seitz.rs`).

**Why.** The operator reduction used **abelian C4** (1×1 blocks); D9's symbolic
morphism algebra was **never built** (partners are derived by direct
`apply_symmetry` calls, not by saturating `apply (compose g2 g1) x`); the
projective factor system **ω** is unhandled.

**Build.**
- **D1 — the egglog morphism datatype + rewrites**: ✅ DONE. `(datatype Morphism
  (Op String) (Compose …) (Inverse …))` — **no `Id`** — with **associative `Compose`**
  (`birewrite`), `Inverse∘Inverse`, inverse-distribution, and the action by *unfolding*
  `apply (Compose g2 g1) x → apply g2 (apply g1 x)` plus structural cancellation
  `apply (Inverse g) (apply g x) → x`. Payoffs verified: a symmetry **round-trip
  collapses symbolically to bare `x`** `apply S⁻¹ (apply S x) → x` (zero backend
  applies); `Compose` is **associative** so `(A·B)·C` and `A·(B·C)` coincide (and a
  cost-based extraction can still pick the single composed apply). The **ω trap** is a
  test: the correct central extension has `glide² = T` (a lattice translation that
  *displaces*), so `glide²` acts as `apply T x ≠ x`; the naive "glide is an involution"
  rewrite drops ω and wrongly makes glide² return to the start. *(Gotcha, bisected with
  the egglog CLI: associativity is **not** the divergence source — dropping it made the
  e-graph 150× larger, i.e. it canonicalizes parenthesizations. The real culprit is
  collapsing an applied chain to bare `x` **while a fusion rule is active**: that makes
  `x ≡ apply(M,x)` and fusion prepends `M` without bound — independent of whether the
  collapse comes from `Id` or from cancellation. Fix: **unfold** instead of fuse, so no
  self-application cycle forms; see the termination note in `tests/morphism.rs`.)*
- **D2 — genuine 2D-irrep operator reduction**: ✅ DONE (`backend/tests/irrep.rs`,
  `examples/irrep_reduction.rs`). C3v (≅ S3) on 3 sites, permutation rep = **A1 ⊕ E**
  (E genuinely 2D). Character-table projectors `P_Γ = (d_Γ/|G|) Σ_g χ_Γ(g) U_g` built
  with existing kernels (dense `U_g` + `weighted_reduce`) — verified complete
  (Σ P_Γ = I, P_A2 = 0), idempotent, orthogonal, traces = dims (1, 2, 0). A G-invariant
  `D = (a−b)I + bJ` has `P_E D P_E = (a−b) P_E` (Schur: the E pair is **one 2D block**,
  not two accidental bands — eigenvalues 3, 3, 6). Reduction: `D⁻¹` reassembled from the
  per-irrep eigenvalues `λ_Γ = tr(P_Γ D)/tr(P_Γ)` + projectors (**2 irreps present <
  dim 3**) equals brute-force `inverse(D)`. *(Toy uses 3 scalar site amplitudes; the
  3·N_at displacement case is the same #irreps-< -dim principle.)*
- **D3 — degenerate `D(S)` + time-reversal threaded through Phase-5/6**: ✅ DONE
  (`backend/tests/seitz.rs`). (i) The e-ph weight from a degenerate multiplet is the
  basis-invariant **trace** `Σ_{a,b} |<ψ_a|dV|ψ_b>|²` (= ‖P dV P‖²_F), invariant under
  the gauge `D(S)` rotation of the doublet — while the band-DIAGONAL sum is NOT, so
  band-by-band e-ph on a multiplet is unphysical (the Phase-4 degeneracy fact carried
  into the Phase-6 vertex). (ii) **TR folds the Phase-5 weighted reduction**: the TR
  image `Θψ_k` (`apply_symmetry`) supplies the −k contribution with no second solve;
  for a genuinely TR-even `dV` the intraband vertex is TR-even (`|g_{-k}| = |g_k|`), so
  the weighted IBZ sum (rep k, weight 2) equals the full `{k,−k}` sum — halving solves.
  *(Surfaced a real precondition: TR-folding is exact only for a `dV` even under G→−G.)*

**Test.** ✅ ω round-trip / factor-system (`morphism.rs`); `apply S⁻¹ (apply S x)`
collapses **symbolically** (the D9 payoff). ✅ D2: projector algebra, the degenerate E
block as one rep space, irreducible count (2) < dim (3), symmetrized `D⁻¹` == brute
force. ✅ D3: degenerate-multiplet e-ph trace is `D(S)`-invariant (band-diagonal is
not); TR-folded weighted reduction == full `{k,−k}` sum.

**Risk/seq.** Real group theory; the ω central extension is the subtle correctness
trap. Orthogonal to D-A/D-B.

---

## D-E. Quality relation & cache realism (D1 layer 3, D6) — ✅ DONE (E1+E2+E3)

**Why.** The store models quality as a **scalar** `Level` with `>=` reuse
(`store.rs::level_from_tol`) — tolerance only. D1 layer 3 wants the append-only
`cached-result(SemanticId, Quality, TensorHandle)` relation with a **directed,
per-knob** `CanServe` (tolerance serves directly; cutoff via a **projection
morphism** `P₆₀·Δρ₈₀`; k-mesh via accuracy intent), and the **phantom-quality
guard** (never join multi-dimensional quality).

**Build.**
- **E1 — multi-dimensional `Quality { cutoff, kmesh, tol_level }`**: ✅ DONE
  (`backend/src/types.rs`, `quality.rs`). A **product `PartialOrd`** (not total —
  incomparable qualities return `None`); `can_serve(requested, available) -> Serve
  { No, Direct, Project }` directed per-knob (tol tighter-serves-looser direct, k-mesh
  finer-serves-coarser direct, cutoff higher-serves-lower via projection); the cutoff
  **projection morphism** `dfpt_project_cutoff` (a real C++ op zeroing high-|G|
  coefficients, producing a NEW handle — verified to reproduce a fresh low-cutoff
  solve). An append-only `QualityCache { SemanticId -> [(Quality, Handle)] }` with
  `demand()` returning `Reused | Projected | Solved`.
- **E2 — egglog quality relations + CanServe rules**: ✅ DONE
  (`egglog/tests/quality.rs`, `examples/quality_cache.rs`). `cached`/`demand`/`Served`/
  `ServedDirect`/`ServedProject` relations; the directed per-knob order as egglog rules
  over i64 quality components; the host loop solves only on a `Served` miss.
  Phantom-quality guard test (§6): incomparable A=(80,4), B=(60,8); the meet (60,4) is
  served (directly by B, by projection from A) while the **join (80,8) is NOT served**
  (neither row is finer-or-equal on every knob) — exactly one fresh solve, no phantom
  merge. The guard is not extra code: it falls out of the partial order.
- **E3 — on-disk persistence + cross-run learning**: ✅ DONE (`backend/src/persist.rs`,
  `egglog/src/learn_persist.rs`). (a) **Cache persistence**: tensor-read FFI
  (`dfpt_tensor_dims`/`dfpt_tensor_read`, row-major) + `CpuBackend::inject` (put a
  tensor under its original content id, bypass the kernel) + a hand-rolled binary
  format saving `(SemanticId, Quality, kind, content_id, dims, data)`. A cold reload
  re-derives the same physics as a cache hit (no kernel call), and the projection
  morphism reuse extends across sessions. (b) **Eviction**:
  `CpuBackend::evict_recomputable()` drops cheap pure derived ops (operands + not an
  expensive solve) while preserving input leaves and the costly base solves
  (`scf_linear`/`sternheimer`/`eliashberg_max_eig`/`eig_state`). (c) **Cross-run
  learning** (the substrate for genuinely hard problems): persist only the **SOUND**
  CDCL nogoods; reload + `inject_nogood` into a fresh search → same solutions, and
  fewer propagations (measured 57→35) because the banked sound deductions prune from
  the start. Conjectural clauses are deliberately NOT persisted (must be re-validated
  by CEGAR — never let an unverified guess permanently prune a real solution).

**Test.** ✅ §6 phantom-quality / CanServe-correctness, partial-order incomparability,
projection==fresh-solve (backend + egglog); cross-session reuse (persist → reload →
re-derive → cache hit, incl. projection); eviction preserves solves / recomputes cheap
ops; sound-nogood persistence prunes a fresh search without changing the answer;
conjectural clauses are not persisted.

**Risk/seq.** The phantom-quality merge is a soundness trap (§7) — handled by making
`can_serve` return `No` on incomparable qualities (no merge path exists). The on-disk
format is hand-rolled little-endian (no serde dep). Independent; standalone.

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

## D-G. Quantitative order-parameter / response detection (beyond mean-field) ✅ DONE (toy-scale)

**Why.** The `examples/` now carry a **mechanism-blind superconductivity detector**
(`universal_detector.rs`, plus `lead_superconductivity`, `superconductivity_mechanisms`,
`uge2`): superconductivity is found by the *universal* signatures — the Cooper/
Thouless instability `λ_max(K) ≥ 1` (the glue is an opaque kernel, D7/D8) and the
**Meissner** test (a *charged* condensate, which separates a superconductor from a
neutral superfluid; zero resistance alone does not). The gap eigenvector gives the
symmetry (s/d/p/s±/triplet) for free. But this is **mean-field / instability-level**:
`λ_max ≥ 1` plus a charge flag asserted as metadata. It cannot see phase coherence.

**Build.**
- **G1 — superfluid stiffness as a computed observable.** ✅ DONE. `superfluid_weight`
  computes `D_s = (1/N) Σ Re(conj(Δ_j)·Δ_{j+1})` over the pair-field ring — phase
  coherence — as a real backend kernel (`response.cc`), with a `dfpt-stiff?` predicate
  (compare in the backend, D1b). `D_s > 0` is the rigorous Meissner signature (once
  charged). (A full transverse current-current Kubo response is the large-system
  upgrade; this helicity-at-zero-twist form is the tractable, faithful observable.)
- **G2 — phase coherence vs pairing.** ✅ DONE. Uniform phase → `D_s = |Δ|²` (rigid
  condensate); incoherent/winding phase → `D_s ≈ 0` (preformed pairs / **pseudogap**:
  pairing present, no phase order). Test `stiffness.rs`: the two fields have identical
  `|Δ_j|` yet opposite `D_s` — stiffness, not amplitude, is the discriminator.
- **G3 — fold into the detector.** ✅ DONE (`examples/meissner_detector.rs`): gates the
  verdict on `condensate (λ_max≥1) ∧ stiff (D_s>0, computed) ∧ charged`. The pseudogap
  (same λ_max=1.5 as BCS, but `D_s=0`) is correctly **rejected** — the case the bare
  instability test gets wrong; a neutral coherent condensate reads as a superfluid.

**Test.** ✅ A neutral coherent condensate is a superfluid (no gauge Meissner) while a
charged one with the same gap is a superconductor; a pseudogap (pairing amplitude,
zero stiffness) is **not** flagged superconducting — catching the failure of the bare
instability test. (2D BKT / BEC–BCS crossover are the same `D_s`-vs-`Δ` discriminator
at finite T — a natural extension once a temperature axis exists.)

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
