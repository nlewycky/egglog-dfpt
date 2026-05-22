# DFPT-in-egglog — Implementation Plan

> A proof-producing materials compiler. egglog owns the symbolic dependency
> graph, scheduling, equivalence reasoning, incremental recomputation, and
> explanation generation. All heavy linear algebra (FFT / BLAS / Krylov /
> diagonalization / Sternheimer solves) lives in an external numerical backend
> behind opaque handles. egglog never sees tensor contents.
>
> End-to-end pipeline: **DFT → DFPT → electron-phonon coupling → Eliashberg/Tc
> → CEGAR explanation clauses**, with incremental reuse across parameter changes.
>
> **What this actually is.** The contribution is not "DFPT in egglog" but a
> **content-addressed, proof-producing scientific-computing runtime** — quality-
> separated identity (D1), value-isolated symbolic reasoning (D1b), typed object
> transforms as morphisms (D9), and proof-producing derivations (D5) over
> content-addressed numerics. egglog is the *current* symbolic engine; the
> abstraction would survive replacing it with another Datalog/e-graph engine. That
> said, per D7 we commit to mainline egglog concretely and deliberately do **not**
> build a symbolic-engine portability layer — engine-independence is a property of
> the design, not a feature we implement.
>
> Raw exploratory notes that seeded this plan: `notes/raw-conversation.md`.

---

## 0. Decisions that frame everything

- **Engine:** mainline **egglog** Rust crate, throughout. The engine-agnostic
  boundary that matters is the *numerical* `Backend` trait (mock → CPU → GPU/QE),
  not the symbolic engine — keep physics/kernel code free of egglog specifics so
  the backend is portable and testable. (No second symbolic engine is planned;
  incrementality comes from the content-addressed cache, D6, not from a different
  e-graph.)
- **Backend end-goal:** real CPU→GPU/QE kernels. Therefore the handle / FFI
  boundary is designed seriously **now**, even though every early phase uses a
  pure-Rust mock backend with analytic answers.
- **Scope:** the full pipeline is planned here, but built strictly bottom-up.
  Each phase is independently shippable and testable.

---

## 1. Ownership boundary

| egglog owns (symbolic) | Backend owns (numeric) |
|---|---|
| Dependency / derivation graph | Tensor storage (host/GPU) |
| Solve *scheduling* + iteration *trace* (D2) | FFT plans, BLAS, Krylov, preconditioners |
| Structural memoization (congruence) | The **iteration loop** — mixing, convergence, restart (D2) |
| Group-action equivalences (symmetry, D4) | The actual Sternheimer / KS solves |
| Proof object — provenance + certificates (D5) → theory-lemma extraction (D5b) | Content-addressed result cache (the incrementality engine, D6) |
| Re-derivation in a fresh context (D6) | Numerical reproducibility; **certificate / enclosure production** (D5b) |

The interface between them is a small set of **pure external functions** that map
handle(s) → handle.

---

## 2. Core design decisions (resolve the hard parts up front)

The seed conversation glosses over several genuine mismatches between an e-graph
and an iterative numerical solver. The unifying failure mode to guard against is
**semantic leakage between layers** — identity absorbing things that aren't
identity, equality absorbing float noise, monotone logic pretending to drive a
non-monotone solver. Getting these boundaries right is what separates this plan
from "write QE rules in Lisp."

> **Framing principle (generates D1 and D1b).** egglog reasons *only* over exact
> symbolic structure. Every float — input configuration, output tensor, or derived
> scalar — is opaque to it and crosses the boundary in exactly one of two forms:
> as **identity** (a content-addressed handle) or as a backend-evaluated
> **predicate fact**. Never as a value egglog compares, orders, or merges on.

Most of D1–D9 are corollaries: what goes into identity (D1), what must stay out of
equality (D1b), who owns the non-monotone loop (D2), and how symmetry/quality enter
as facts rather than value comparisons (D4, D1 layer 3).

> **Control architecture: this is SMT(T) / CDCL(T).** An outer search over discrete
> material features (composition, site occupancy, prototype, discretized lattice) is
> the **CDCL layer**; the DFPT/Eliashberg pipeline is the **theory `T`**; thresholded
> property predicates (`Tc≥40`, `λ≥λ*`, `dyn-stable`) are the **theory atoms**. CEGAR
> clause learning is then ordinary CDCL conflict analysis, and D5b is the theory
> solver's `explain` interface — not a bespoke explanation-mining problem.

### D1 — Identity is the semantic object; four layers, only one is the hash key
A handle is `(kind_tag, u64 id)`. The `id` hashes the **mathematical object** —
not allocation order, not the tensor's float contents (D1b), not execution
configuration, and (a correction over an earlier draft) **not the approximation
level**. Every field a kernel takes falls into exactly one of four layers, decided
per node by one litmus test:

> *If I change this and re-run, is a correct implementation **required** to return
> a different answer — and a result computed at the old value **unusable** for the
> new one?* Both yes → identity. Different answer but old result is **upgradeable**
> into the new → approximation. Same answer → execution config.

1. **Semantic operands — in the hash.** The function symbol and its mathematical
   inputs: system/Hamiltonian, perturbation, k/q indices, band, spin.
2. **Representation context — in the hash.** The mathematical *frame* the object
   lives in: basis kind (plane-wave vs Gaussian…), pseudopotential set, gauge /
   phase conventions, and the symmetry-reduction frame applied upstream. These are
   not execution config — they change the physics — and omitting them causes the
   worst bug class: *silent reuse of incompatible physics objects*. (This is the
   typed-object layer of D8.)
3. **Approximation level — NOT identity; a multi-valued *relation*, never a merge
   lattice.** Representation *resolution*: k-mesh density, plane-wave cutoff, solver
   tolerance — knobs whose results *systematically converge toward a limit*. Two
   id-like things must stay distinct: the **SemanticId** (layers 1–2, what egglog
   e-nodes key on — excludes quality, so CSE still gives one e-node per object) and
   the **TensorHandle** (a concrete tensor at a *specific* achieved quality, many
   per SemanticId). Relate them with an **append-only relation**
   `cached-result(SemanticId, Quality, TensorHandle)`; a demand for quality `q` is
   served when `CanServe(q, actual)` holds, else it triggers a fresh solve. This
   makes coarse-screen → fine-verify and incremental tightening (the heart of CEGAR)
   cheap with **zero cache fragmentation** — folding resolution into identity would
   fragment, which is the change versus the earlier "accuracy is semantic by
   default."
   - *`CanServe` is directed and per-knob — not a generic domination lattice.* An
     `ecut=80` result does not *contain* an `ecut=60` result: they live in
     **different Hilbert spaces** (a larger vs smaller plane-wave basis). Reuse
     therefore splits by knob type:
     - **Tolerance** (same space, monotone): a tighter result serves a looser
       request *directly* — true domination.
     - **Cutoff** (nested spaces): serving requires an explicit **projection
       morphism** `P₆₀·Δρ₈₀` (D9), producing a *new* handle, not an identity lookup.
     - **k-mesh / smearing** (different sampling): no exact projection recovers the
       coarse integral; reuse is valid only under **accuracy intent** (see below).
   - *Accuracy intent, not exact-config reproduction.* `CanServe` answers "is this at
     least as converged as you need?", not "is this the bit-exact result at config
     q?" (`P₆₀·Δρ₈₀` ≠ a genuine self-consistent `ecut=60` solve). For CEGAR
     screening that is exactly what we want; if a consumer truly needs a specific
     config reproduced, that config is **identity**, not a quality request.
   - *Do NOT model quality as an egglog `:merge` lattice.* On any e-class merge the
     engine computes the **join** of the two quality tags; for incomparable
     multi-dimensional qualities `(80,4×4×4) ⊔ (60,8×8×8) = (80,8×8×8)` — a
     **phantom level no stored tensor backs**. The moment a downstream rule trusts
     it, soundness is gone. (A *scalar*, total-order quality is accidentally safe —
     join = `max` = a real achieved value — but use the relation uniformly anyway.)
     A join is legal to *schedule* a real solve (compute `⊔`, then actually run it
     and append a real row), never to *claim* a result exists.
   - *Soundness obligation:* `CanServe` must be sound — "available can answer
     requested" holds only where convergence is **monotone / systematic** (and, for
     cutoff, where the projection is valid). For a knob that is not (some regimes of
     mesh choice), fall back to treating its level as identity (distinct objects).
     Per-node call, like D5b's generalization.
4. **Execution config — excluded entirely (evaluation layer).** device/GPU id, MPI
   ranks, thread count, tile/block size, kernel variant, FFT library & plan,
   preconditioner choice, Krylov restart length, **SCF mixing parameter**, matrix
   ordering, memory layout, the `max-iter` safety cap, scheduling. Modulo float
   noise (D1b) none of these move the converged answer — mixing changes the *path*,
   not the fixed point — so none belong to identity *or* the lattice. Excluding
   them is exactly what lets the cache be reused across machines and runs (§6).

Consequences (all desirable, all free):
- CSE and memoization fall out automatically; a tighter result transparently
  serves looser requests (layer 3).
- Determinism: same semantic object → same id across runs/machines, *because*
  representation resolution and execution config are excluded.
- Incrementality (D6): changing hardware, solver internals, mixing, or *tightening
  tolerance* does not spuriously change identity.

**Discipline this imposes:** every external function must be *pure* in its
semantic operands + representation context, and *monotone* in its approximation
level. See **D1b** for what happens when purity is violated.

### D1b — Value isolation: neither tensor contents NOR backend scalars touch equality
The dual of D1, and it protects **soundness**, not just performance. Concretely:
you may compute `delta-rho(m,p,17)` twice via different rule firings; the two
results share symbolic provenance but, on real hardware, may carry *different
float contents*. It is tempting to "dedupe by value" or "merge numerically-close
results." Do not. Two failures follow immediately:

- Float *approximately-equal* is **not transitive** (`a≈b`, `b≈c`, yet `a≉c`) and
  not order-independent. Congruence closure requires equality to be a real
  equivalence relation; feeding any float comparison into a `union` corrupts the
  e-classes and makes results depend on evaluation order.
- Real GPU kernels are non-deterministic (atomic reductions, block scheduling),
  so identical provenance can yield different bits run-to-run. If those bits could
  drive equality, the whole graph becomes non-reproducible.

**Invariant (enforced, not incidental):** the union-find is driven *only* by
**exact symbolic facts** — structural identity, symmetry-group relations (D4),
exact integer/rational comparisons. Never by tensor contents, and never by any
**backend-returned scalar** (norm, energy, eigenvalue, residual, λ, Tc, overlap…),
even one already reduced to a number.

**The leak this closes (the subtle one).** Forbidding raw tensor reads is not
enough. A scalar like `norm(x)` is a *projection of tensor contents into a number*;
the moment it is an egglog value the hazards return through the back door —
`(rule ((= (norm x) (norm y))) ((union x y)))` merges objects on a coincidental,
non-transitive, GPU-noisy float match, and even with no `union`, congruence already
collapses `(norm x)` and `(norm y)` into one value-node when the bits coincide. So:

> **Rule:** an egglog rule may not depend on any backend-returned scalar unless the
> backend has wrapped it as a relational **predicate fact**. Mechanically: every
> backend numeric result is an *opaque `Scalar` handle* (D8), never an egglog
> `f64`; **all float comparison happens in the backend**; egglog matches only the
> resulting facts. `value_of` (§3/D5) is for tests and explanations, never a rule
> premise.

**What is still allowed.** (a) *Exact, symbolic-origin* values — iteration indices,
discrete quality levels (D1 layer 3), counts, symmetry-op ids — are chosen exactly,
not computed from tensors, so rules may match and order them. (b) A numeric-derived
predicate fact may **gate control flow** (set a relation, launch a solve, enable a
downstream phase) but may **never** be a premise of a `union`: the backend emits
`converged` (from `residual < tol`) and `tc-above(m, 40)` (from a threshold) as
*facts* that egglog gates on; equality between distinct objects comes only from
exact symbolic facts (the D4 group action), never from `(norms-equal x y)`.

Two enforcement mechanisms:
1. **Write-once per `(SemanticId, Quality)` cell; append across quality.** The
   store is keyed by `(SemanticId, Quality)` (D1 layer 3). Within a cell it is
   first-writer-wins (idempotent): a re-derivation returns the cached tensor and
   discards any freshly computed one, making "computed twice" benign and giving
   `value_of` / explanations (D5) a single well-defined value. Across qualities you
   **append** a new `cached-result` row — never *join* (a join would fabricate a
   phantom level, D1 layer 3). Higher-quality rows simply coexist and dominate at
   query time; nothing is replaced or merged.
2. **Debug divergence assertion.** In debug/test builds, when a recompute yields a
   tensor differing from the cached one beyond a tiny epsilon, assert/log — that
   signals an impure external function or a provenance-hash collision, both bugs.

### D2 — egglog represents the iteration; the backend drives it
egglog terminates at a *structural*, monotone fixed point. An SCF loop is
*non-monotone* — it can oscillate, depends on mixing, and converges only under a
contraction condition. Letting egglog's saturation *be* the iteration driver
(firing an "advance" rule per step) is a category error: it dresses a non-monotone
numerical process as monotone logic that can "lie about convergence." So split the
roles sharply:

- **The backend owns the loop.** A single coarse-grained call —
  `solve_response_to_convergence(m, p, level)` — runs the entire SCF iteration
  internally: mixing, residual test, divergence/restart handling, the `max-iter`
  cap. Convergence is decided *there*, by numerics, never by saturation.
- **egglog schedules and records.** One rule fires once when the inputs exist,
  launching that solve; the backend returns the converged handle plus, optionally,
  the **iteration trace** (per-iterate nodes + a `converged` annotation) emitted
  *as data* into the e-graph. egglog sees a monotone, append-only trace and gates
  downstream work on the `converged` fact — it never decides to take another step.

Iteration-indexed nodes (D3) still exist, but as a *record* of what the backend
did (useful for provenance, "why did it not converge" explanations, and
incrementality), not as a logical engine that advances the solver. Retire the
phrase "egglog computes the fixed point" entirely.

**Coarse to egglog, fine inside the backend.** The coarse interface is right for the
symbolic layer, but it need not throw away reusable solver state. The expensive
sub-structure of a solve (Krylov subspace, preconditioner, previous-iterate density)
can be **recycled** when a *tighter* request for the *same* system arrives — e.g.
tightening Sternheimer tolerance should warm-start, not restart. Expose this as an
optional `warm_start_from: Option<Handle>` hint on the coarse call and a
backend-internal recycling cache keyed by system identity. Crucially this stays
**inside the backend** — it is QoS, invisible to egglog (fine ops like
`sternheimer_step` are *never* egglog rules; that would re-break this decision). A
Phase-10 advanced-backend feature, not needed by the mock.

### D3 — Immutability vs. mutation
You never overwrite Δρ. Iteration-indexed terms (`delta-rho m p i`) make every
iterate a distinct, immutable e-node. Reserve egglog `:merge` lattices **only**
for genuinely monotone, **scalar (total-order)** quantities (e.g. best lower bound
on Tc), where the join is just `max` and lands on a real value. Never use a merge
lattice for **multi-dimensional** quality (cutoff × k-mesh × tolerance): its join
fabricates a phantom level no tensor backs — model that as the append-only relation
of D1 layer 3 instead. "Latest iterate" is *not* a valid merge lattice (not
associative / idempotent) — do not model it that way either.

### D4 — Symmetry is a *group action*, not raw equality
Structural congruence gives memoization for free, but it will *not* discover that
symmetry-related quantities (k-points, q-points, degenerate bands) are related —
that must be **taught**. The subtlety that makes this correct: symmetry-related
objects are **equal only up to the group action**, not equal. `rho(k1) = rho(k2)`
is true only for scalar invariants (eigenvalues, total density, total energy). For
anything k/gauge-resolved — wavefunctions, k-resolved densities, operators — the
relation is

> `O(k2) = U_S · O(k1) · U_S⁻¹`  (and `ψ(k2) = U_S ψ(k1)` up to a phase).

So a symmetry partner is **derived by applying the group action** — the D9 morphism
`(apply S O(k1))`, a cheap backend op producing a new handle — *not* by recomputing
the expensive solve and *not* by asserting `O(k1) = O(k2)`. Asserting raw equality would collapse distinct phases
and gauges into one e-class, silently corrupting wavefunction phase consistency
and the Phase-6 electron-phonon matrix elements. Genuine equalities are reserved
for true invariants.

**Concrete realization on the plane-wave grid (why this is not a black box).** For a
Bloch state ψ_{nk}(r) = Σ_G c_{nk}(G) e^{i(k+G)·r} and a Seitz operator `{S|τ}`:
`apply_symmetry` (i) maps k′=Sk (folding any BZ-boundary Umklapp G₀), (ii) permutes
coefficients by G′=SG — an exact permutation since |Sk+SG|=|k+G| preserves the
cutoff sphere — and (iii) multiplies each by the phase `e^{-i(k′+G′)·τ}`. The
fractional-translation piece `e^{-iG′·τ}` is **G-dependent — a relative phase across
plane-wave components, not a removable global phase**. Dropping it leaves the state
normalized and still an eigenstate (so norm/eigenvalue checks pass) yet corrupts
every phase-sensitive downstream quantity. Time-reversal ops additionally conjugate
and send G→−G. **Degenerate manifolds** transform by a representation matrix `D(S)`
on the whole subspace, never band-by-band. Because `apply_symmetry` is well-defined
only in a **fixed gauge** (per-band overall phase + intra-degenerate-manifold basis),
that gauge convention is part of the representation context (D1 layer 2 / D8): only
then do partners reconstructed via different symmetry paths agree, making the derived
handle deterministic. (τ is rational in crystal coords, G integer, so `e^{-2πiG·τ}`
is exact — no float-noise concern.)

**Two distinct exploitations of the same group.** The above is symmetry as a
*group action* on states — it shrinks the **k-axis** (solve the irreducible wedge,
reconstruct the star). DFPT needs a second, often larger, saving: symmetry as a
*projection onto irreps* at the **operator/perturbation level**.
- **Irreducible perturbations.** Of the `3·N_at` atomic-displacement perturbations
  at a q-point, the **little group of q** relates most of them. Solve Sternheimer
  only for a minimal symmetry-adapted set spanning the irreps, then **symmetrize**
  the irreducible block solutions to reconstruct the full dynamical matrix /
  response. This cuts the *number* of expensive solves.
- **Block-diagonalized operators.** A perturbation of definite irrep `Γ` has a
  response confined to a compatible symmetry sector, so the Sternheimer operator
  `block-diag(H_Γ)` decomposes (Schur) and each solve is a smaller decoupled
  system. This cuts the *size* of each solve.
Together these reduce cost on the `perturbation-count × system-size` axes, which
typically dominates the k-axis saving from state reconstruction — so the operator
reduction is not optional polish. It is built from group-theory data (character
table / projection operators `P_Γ = (d_Γ/|G|) Σ_g χ*_Γ(g) U_g`), an irrep
classification of perturbations, and the symmetrization that rebuilds the full set.
The projection/symmetrization are backend ops on handles (consistent with D1b); the
*choice* of irreducible set and the bookkeeping are symbolic (egglog).

This is the one place equality saturation earns its keep over a plain memo table:
it propagates the group-action relation. Both exploitations get Phase 4 and
*feed* the weighted reductions in Phase 5, which sum over the irreducible k-set
*and* the irreducible perturbations rather than the full mesh × full `3·N_at`.
(Applying `S` or `P_Γ` is a backend op → content-addressed, no float-equality,
consistent with D1b.)

### D5 — The derivation is a *proof object*; "human-readable" is just a rendering
Do not depend on egglog's internal proof machinery — the proof object is already
there. A derived quantity *is* its derivation: the term/provenance DAG rooted at
`(tc m)`, with each node carrying its value (from the store) and the certificates
along it (witnesses, bounds, monotone inversions — D5b's certificate gradient). That
DAG is a **machine-grade proof object**, not a human artifact: it is exactly what
D5b's `explain_conflict` consumes to build a lemma, and what makes a lemma *sound*.
It is used two ways — **learned as a clause** for CDCL (D5b) or **rendered** as a
chain for a person ("Tc<40 because λ=0.43 because mode 17 contributes little"). The
human chain is a `format()` of the proof object, *not* a separately-computed
artifact. One proof object, two renderings — don't mistake the pretty-print for a
second system.

### D5b — The theory solver's `explain` interface (this *is* CDCL(T))
The machine artifact is a **theory lemma**, not an explanation tree: a minimal subset
of frontier-vocabulary literals whose conjunction `T` refutes — e.g.
`composition=X ∧ structure=Y ⇒ Tc<40`. The DFPT/Eliashberg theory solver implements
the standard SMT interface:

```rust
trait TheorySolver {
    fn propagate(&self, a: &Assignment) -> Vec<TheoryLiteral>;     // T-implied atoms (pruning)
    fn explain_propagation(&self, lit: TheoryLiteral) -> Clause;   // why lit was forced
    fn explain_conflict(&self, a: &Assignment) -> Clause;          // minimal T-inconsistent core
}
```

The surrounding bookkeeping — resolving lemmas against the decision trail, the UIP
cut, backjumping, clause-DB minimization — is *ordinary CDCL* and falls out for free.
What does **not** fall out, and is the real content of `explain_*`, is the theory
justification. Construct it with three operations (now read as proof-compression of a
Farkas-style certificate):

1. **Project onto a frontier vocabulary `V`.** The search/decision variables
   (composition, structure, lattice; perhaps coarse descriptors) — *not* derived
   intermediates like a specific Δρ handle (a clause over those is non-actionable or
   collapses to the bare target negation). Eliminate intermediates by projection.
2. **Minimize to a sufficient core.** QuickXplain-style divide-and-conquer
   (≈`O(k·log(n/k))` checks) → a *minimal* core; checks run against analytic /
   surrogate / bound models, not full kernel re-runs. **Exploit alternative
   derivations without materializing them:** the e-graph compactly holds *all*
   derivations of `(not Target)`; a premise in *every* derivation is necessary (in
   every cut), the intersection seeds the core, and extraction with **cost = distinct
   frontier variables touched** picks the most economical derivation. Never enumerate
   the (exponential) tree set.
3. **Generalize to a region.** Weaken literals to the widest thresholds/intervals
   that still refute — bounded by the **certificate class** of each predicate (below).

**The certificate gradient (structural, per predicate — not narrative).** A
predicate's `explain` is sound exactly to the rigor of the bound behind it. The
solver advertises, per predicate, whether sound propagation / sound conflict
explanation is available:

| Theory predicate | Certificate | Sound? |
|---|---|---|
| `dyn-stable` (no soft mode) | soft-mode eigenvector witness | ✓ |
| `λ < λ*` | nonneg-sum bound `Σ b_qν < λ*` (Farkas-style) | ✓ |
| `Tc < Tc*` (Allen-Dynes regime) | analytic monotone inversion `Tc<40 ⟹ λ<λ*` | ✓ |
| `Tc < Tc*` (anisotropic Eliashberg) | residual / eigenvalue enclosure | ✓ *if invested in* |
| ML / descriptor prediction | none | ✗ |

This makes the sound/conjectural split *structural*: sound predicates yield lemmas
that **permanently** prune their region; predicates with no certificate yield only
**conjectural** clauses (deprioritize, refine on counterexample). The gradient runs
top→bottom of the pipeline: rich certificates at the analytic top, additive
certificates in the middle (λ as a nonneg sum), numerical certificates at the bottom
*only if* the kernels are made enclosure-producing — otherwise conjectural.

**Surrogates are theory *propagation*, not explanation generators.** A *sound*
surrogate bound (`upper_bound(λ) < λ*`) lets `T` propagate `¬(Tc≥40)` and prune a
branch *before any DFPT solve* — that is inference. An *unsound* surrogate
(`predicted λ ≈ 0.3`) may only steer **branching** — a heuristic, never a prune. This
is exactly the SAT/SMT inference-vs-heuristic line. The full DFPT solve is the
authoritative **conflict check**; surrogates are the fast propagation it confirms.

**Soundness obligation.** A lemma must never *permanently* prune a candidate that
would succeed. Sound lemmas carry their validity region; conjectural clauses are
**refinable conjectures** — a success inside a deprioritized region is the
counterexample that refines (shrinks) the clause (the abstraction-refinement half of
CEGAR). Never label a conjectural clause sound — over-claiming is the failure mode.
Expose a size↔confidence knob (more general ⇒ prunes more ⇒ higher over-prune risk).

### D6 — Incrementality = content-addressed cache + fresh context
E-graphs are monotonic; you cannot delete. On a parameter change you spin up a
**fresh egglog context** and re-run the rules; unchanged sub-derivations hash to
identical handles (D1) and hit the backend cache (which lives in the backend,
independent of any e-graph instance), so only affected kernels recompute. Re-running
the symbolic layer is cheap relative to the kernels, so this is the whole story —
no scenario-overlay machinery is needed. (A symmetry-*breaking* change, which
falsifies taught equalities that a monotonic e-graph can't retract, is just another
fresh context sharing the same cache.)

*Note on a derivation DAG.* The provenance already stored per cache entry
(`operator, [arg_handles], repr_context` — §3) **is** the forward derivation DAG;
nothing extra is needed for correctness. A *reverse-edge* index (find all dependents
of a changed handle directly, in `O(affected)` instead of re-deriving `O(total)`)
would speed very large sweeps — but that is the same "avoid re-running the symbolic
layer" optimization as the colored e-graphs we cut, and re-derivation is cheap, so
build it only if symbolic re-derivation is ever a *measured* bottleneck (a Phase-9
option, not a baseline).

### D7 — Engine-agnostic *backend* boundary
Every numeric call goes through one `Backend` trait and a thin registration shim,
so kernel code carries no egglog specifics. This is about **backend portability**
(mock → CPU → GPU/QE) and testability — *not* about swapping the symbolic engine.
The egglog rule layer is the symbolic engine, full stop.

### D8 — Handle kinds are a typed physics-object layer, not raw integers
The `Backend` boundary speaks in **typed objects** (`Density`, `Potential`,
`Wavefunction`, `LinearSystem`, `SolveResult`, …), not bare `i64`s. Each type
carries the semantics the rest of the plan leans on: its **representation context**
(D1 layer 2) and **how symmetry acts on it** (D4 — scalar invariant vs.
gauge-resolved transform). This typed layer is the stable contract that lets the
backend be swapped (mock → CPU → GPU/QE) and gives the explanation system (D5) a
stable vocabulary.

Types the symmetry machinery (D4) pins down concretely:
- **`SymOp` = full Seitz operator** `{S, τ, time_reversal, G₀}` — the point-group
  rotation *and* the fractional translation (+ TR flag, + any BZ-boundary Umklapp
  shift). Not just `S`; dropping `τ` is the nonsymmorphic-phase bug.
- **`Wavefunction`** carries its `k`, the `G`-grid/cutoff, and a **fixed gauge
  convention** (per-band phase + intra-degenerate-manifold basis) — all
  representation context. `apply_symmetry` requires matching grids and a pinned
  gauge to be deterministic; degenerate manifolds are represented as a unit so
  `D(S)` acts on the whole subspace.
- **`Irrep` / `LittleGroup`** for operator-level reduction (D4): the little group of
  `q`, its character table / projection operators `P_Γ`, an irrep label on each
  `Perturbation`, and a `block-diag(operator) = ⊕ H_Γ` decomposition on
  `LinearSystem`/`SolveResult`. The minimal **irreducible-perturbation set** and the
  symmetrization that rebuilds the full set are expressed over these.
This is the useful kernel of "add a physics IR" — keep it **minimal**: define only
the kinds the current phases need. Resist building a speculative multi-method IR
(GW, full Eliashberg, …) for reuse that does not exist yet; let the type set grow
as real consumers arrive.

### D9 — Object transforms are typed morphisms with a symbolic algebra
Symmetry actions (D4), irrep projections (D4 operator-level), and approximation
projections (`P₆₀`, D1 layer 3) are all **morphisms** `Obj → Obj`. Model them as a
first-class datatype so egglog saturates their algebra *symbolically*, leaving only
the actual tensor transform to the backend:

```lisp
(datatype Morphism)
(function apply (Morphism Obj) Obj)
(rewrite (apply id x) x)
(rewrite (apply g2 (apply g1 x)) (apply (compose g2 g1) x))
```

This collapses chains for free — `apply S⁻¹ (apply S x) → x`, redundant
`apply_symmetry` calls deduped before any backend work. **Caveat (the unsound trap):
composition is generally *projective*.** For nonsymmorphic groups at BZ boundaries
and for double groups / spin-orbit, `apply(S2)∘apply(S1) = ω(S2,S1)·apply(S2∘S1)`
with a nontrivial factor system `ω`. The naive `compose` rewrite silently **drops
`ω`** — the same phase-bug family as D4. So `compose`/`inverse` must be defined on
the central extension that carries `ω` (an exact, symbolic-origin phase — D1b-clean,
not a backend float), or the rewrites are unsound exactly where nonsymmorphic phases
matter. Invertible morphisms (symmetry) carry an `inverse`; projections (cutoff,
irrep) are non-invertible and only compose.

---

## 3. Handle / ABI design (built for real kernels)

```
Kinds:  Density | Potential | Wavefunction | LinearSystem | SolveResult | Scalar | ...   (typed object layer, D8)
Handle: (kind: u8, id: u64)
        # id = blake3(operator_symbol ++ semantic_operands ++ representation_context)   (D1 layers 1–2)
        # approximation level  = quality tag on the stored result, NOT in id            (D1 layer 3)
        # execution config     = excluded entirely                                      (D1 layer 4)
```

- **Store:** per-kind arena in the backend, keyed by `(SemanticId, Quality)` —
  **write-once per cell, append across qualities, never join** (D1b; the egglog
  `cached-result` relation mirrors this index). `id` above is the SemanticId; a cell
  holds one `TensorHandle`. Each record carries
  `(operator_symbol, [semantic_arg_handles], representation_context)` (its
  provenance), the achieved **approximation level**, and the payload (a tensor
  handle, GPU pointer, or scalar). Provenance is stored independently of egglog so
  the explanation walk (D5) and on-disk cross-session caching work without the
  e-graph.
- **`Backend` trait** (illustrative; pure, deterministic, total — errors return
  an explicit error handle, never panic):
  ```rust
  trait Backend {
      // COARSE entry points egglog actually calls — each owns its full loop (D2)
      fn solve_ground_state(&self, m: Mat, lvl: Level) -> Wavefn;            // SCF loop inside
      fn solve_response_to_convergence(&self, m: Mat, p: Pert, lvl: Level)   // DFPT SCF loop inside
          -> Response;                                                      // converged handle + trace
      // symmetry acts by group action (D4) — cheap vs. re-solving
      fn apply_symmetry(&self, s: SymOp, h: H) -> H;                         // O ↦ U_S O U_S⁻¹
      // introspection for tests + explanations
      fn value_of(&self, h: H) -> ScalarSummary;
      // ... per-step kernels (combine_potentials, build_sternheimer, solve_system,
      //     build_response_{density,potential}, residual, mixing) are LOOP INTERNALS,
      //     invoked by the backend, not by egglog rules.
  }
  ```
- **Implementations behind the same trait:** `MockBackend` (analytic toy models,
  used by all tests) → `CpuBackend` (small real systems) → `GpuBackend` / QE FFI
  (final phase). Swapping backends never touches egglog rules.
- **External-function registration shim:** one module wires each `Backend` method
  into an egglog primitive, memoized by `(fn, arg-ids)`.

> egglog code in this document is **syntax-illustrative**; exact forms are
> pinned against the crate version in Phase 0.

---

## 4. Phased roadmap

Each phase: **Goal → Build → Test (with a known answer) → Exit criteria.** Phases
are ordered so each depends only on earlier ones.

### Phase 0 — Scaffolding & the backend trait
- **Build:** Rust workspace; depend on the egglog crate; define the `Backend`
  trait, the typed object kinds (D8), `Handle`, and the content-addressed store
  *with its representation-context field and approximation-level tag* (D1); the
  `MockBackend` skeleton; the external-function registration shim; pin egglog
  syntax with one hello-world program.
- **Test:** crate builds; a registered no-op external function round-trips a
  handle through egglog and back.
- **Exit:** one egglog program calls one Rust external function and reads the
  result.

### Phase 1 — Handle plumbing on a trivial pipeline
- **Build:** scalar arithmetic external functions (`add`, `mul`); content-address
  the results.
- **Test:** `(add (const 1) (const 2))` → backend → handle whose `value_of` is 3;
  evaluating `(add (const 1) (const 2))` twice produces the **same** handle id
  (CSE / D1) — assert the backend kernel was invoked once.
- **Exit:** memoization-by-content-hash demonstrated and measured.

### Phase 2 — Ground-state SCF (backend-owned loop, egglog-recorded trace)
- **Toy model:** scalar self-consistency `n = f(v)`, `v = v_ext + U·n`, with
  `f(v) = a·v`. Closed form `n* = a·v_ext / (1 − aU)`; converges for `|aU| < 1`.
- **Build:** `rho`, `v_hxc`, `v_eff`; the backend `solve_ground_state` runs the
  whole SCF loop (mixing, residual test, `max-iter`) and decides convergence; a
  single egglog rule fires once when inputs exist to launch it, and the backend
  emits the iteration trace + `converged` annotation back as data (D2/D3).
- **Test:** result matches `n*` within tolerance; the launch rule fires **once**,
  not per iterate (proves egglog is not driving the loop); the backend halts —
  converges, or diverges-safely at `max-iter` when `|aU| > 1`.
- **Exit:** a backend-decided fixed point, egglog holding only the trace.

### Phase 3 — Single-perturbation DFPT / Sternheimer loop
- **Toy model:** finite-dimensional DFPT. Independent-particle response matrix
  `χ0`, kernel `K`. Self-consistency `Δρ = χ0(ΔV_ext + K·Δρ)` has the **Dyson
  closed form** `Δρ = (I − χ0 K)⁻¹ χ0 ΔV_ext`; SCF iterate
  `Δρ_{i+1} = χ0(ΔV_ext + K·Δρ_i)` converges when `ρ(χ0 K) < 1`. This is
  literally DFPT for a toy "molecule."
- **Build:** `Perturbation` and the response objects; the backend
  `solve_response_to_convergence` runs the Δρ → ΔV → Sternheimer → Δψ → Δρ loop
  internally (D2); one egglog rule launches it and records the returned trace.
- **Test:** result matches the Dyson closed form within tolerance; the launch rule
  fires once; handle-cache hits on repeated sub-solves across perturbations.
- **Exit:** a full DFPT linear-response loop converges to an analytic answer.

### Phase 4 — Symmetry: state reconstruction + operator-level irrep reduction
- **Build (state-level / k-axis):** the `SymOp` Seitz operators `{S, τ, TR, G₀}`
  and their action on k/q; orbit/star computation → an irreducible representative
  set, each with a weight (star size); a **gauge-fixing step** that pins each
  representative's per-band phase and intra-degenerate-manifold basis (D4/D8) so
  partners are deterministic. Symmetry partners are **derived by the group action**
  (D4): `O(k2) = apply_symmetry(S, O(k1))` — coefficient permutation G′=SG + per-G
  phase `e^{-i(k′+G′)·τ}` + (if TR) conjugation — *not* by re-solving and *not* by
  asserting raw equality. Genuine `=` only for scalar invariants. Keyed off the
  *symbolic* symmetry predicate, never tensor comparison (D1b).
- **Build (operator-level / perturbation-count × system-size):** the **little group
  of q**, its character table / projection operators `P_Γ` (D8); an irrep
  classification of the `3·N_at` displacement perturbations → the minimal
  **irreducible-perturbation set**; the `block-diag(operator) = ⊕ H_Γ`
  decomposition; and the **symmetrization** that rebuilds the full dynamical
  matrix / response from the irreducible block solutions.
- **Test (state):** use a **nonsymmorphic** toy (τ ≠ 0 — e.g. a glide on a
  2-atom-basis chain) so the `e^{-iG·τ}` phase is exercised; a symmorphic test would
  pass even with the phase dropped. Assert: irreducible set + weights match a
  reference; the expensive solve runs **once per representative** (kernel count =
  irreducible-set size); reconstructed partners are normalized and eigenstates of
  H_{Sk} at the same eigenvalue (necessary but *not* sufficient); and a
  **phase-sensitive observable** (a Berry phase around a k-loop, or an e-ph-like
  overlap `⟨ψ_{m,k+q}|e^{iq·r}|ψ_{nk}⟩`) matches the full-mesh reference — the check
  that actually catches a dropped/incorrect fractional-translation phase. Add a
  degenerate-manifold case to exercise the `D(S)` subspace transform.
- **Test (operator):** on a high-symmetry toy, assert the irreducible-perturbation
  count is **< `3·N_at`** (and matches the little-group irrep count), the per-block
  solve dimension is smaller than the full system, and the **symmetrized full
  response equals the brute-force all-`3·N_at` result** within tolerance.
- **Exit:** gauge-fixed group-action partners (k-axis) *and* an irreducible-
  perturbation / block-diagonal operator reduction (perturbation × size axes), both
  validated against brute force.

### Phase 5 — Weighted reductions over the irreducible set
- **Build:** aggregation rules that reconstruct full quantities as weighted sums
  over the Phase-4 representatives — over the **irreducible k-set** (e.g. the
  density response, `Σ_rep weight(rep) · contribution(rep)`) *and* over the
  **irreducible perturbations** (the dynamical matrix / full response, via the
  symmetrization of the block solutions). The reduction is **weight-generic**: with
  all weights = 1 over the full mesh × full `3·N_at` it is the naive sum, which
  serves as the test oracle.
- **Test:** the weighted irreducible-set sum equals an explicit small full-mesh
  sum (oracle); per-representative sub-solves are memoized; total kernel calls
  scale with |irreducible set|, not |full mesh|.
- **Incrementality seam (design now, exploited in Phase 9):** the reduce is a
  backend `weighted_reduce` over the *multiset* of representative contribution
  handles + weights, under a **stable symbolic identity** (e.g.
  `delta-rho-total(m,p,i)`) that persists across parameter changes. Consequences:
  (a) *leaf reuse is automatic* — a change touching one representative re-runs only
  that solve, the rest hit cache, and the reduce is a cheap combinator over cached
  leaves; (b) the sum handle still changes on any term change, but since `+` is a
  group the backend may delta-maintain `new = old − old_term + new_term` in O(Δ)
  rather than O(N) (min/max have no inverse → recompute or tournament-tree),
  recomputing fresh periodically to bound float drift — the delta result is
  value-equal but provenance-distinct from a fresh sum, which is fine under D1b;
  (c) a symmetry-*breaking* change alters the representative set/weights and
  falsifies the taught equalities (D4), which a monotonic e-graph cannot retract
  (D6) → it is handled by a fresh egglog context, with parameter-independent solves
  reused through the shared content-addressed cache (the regime-specific equalities
  + weights live only in that run), not by an in-place update. Symmetry-preserving
  changes stay fully incremental.
- **Exit:** reductions that consume symmetry — correct against the full-mesh
  oracle, cheaper by the symmetry factor, and incremental-ready.

### Phase 6 — Electron-phonon coupling layer
- **Build:** `ElectronPhononVertex(k,q,n,m)` derived from ground-state
  wavefunctions and DFPT potential responses; backend computes the matrix
  elements.
- **Test:** toy vertices match a reference contraction; provenance links each
  vertex to its DFPT inputs.
- **Exit:** e-ph matrix elements derived through the dependency graph.

### Phase 7 — Eliashberg / Tc + target predicates
- **Build:** `lambda-eph`, `tc`, and a `TargetSatisfied` relation gated on
  `(> (tc m) threshold)`. Two `tc` paths with different tractability — tag each in
  provenance so D5b knows the clause class it can support: the **Allen-Dynes
  formula** (analytic, monotone in `λ` only in the weak/intermediate-coupling
  regime → can carry *sound* clauses there) versus a **full anisotropic Eliashberg
  solve** (a backend numerical eigenvalue/integral problem, non-monotone → only
  *conjectural* clauses, D5b).
- **Test:** for a toy coupling in the monotone regime, `tc` matches the Allen-Dynes
  formula and `TargetSatisfied` flips at the threshold boundary; the Eliashberg
  path is exercised against a numerical reference and its provenance is tagged
  non-monotone.
- **Exit:** a target property decided from first-principles-shaped inputs, with
  each `tc` value carrying the regime tag its clauses depend on.

### Phase 8a — Proof object + its rendering
- **Build:** the **proof object** for a root term (e.g. `(not (TargetSatisfied m))`)
  — the provenance DAG with each node's `value_of` and the certificates attached
  along it (D5). This is the machine substrate Phase 8b consumes. The human-readable
  chain is a thin `format()` *view* of the same object, not separate logic.
- **Test:** the proof object is well-formed (every node links to real provenance, no
  fabricated leaves); a golden test asserts its rendering matches the expected
  "Tc < 40 because λ = … because mode 17 contributes little" chain.
- **Exit:** a proof object D5b can consume, plus a rendering for a person.

### Phase 8b — Theory-solver `explain` interface (CDCL(T))
- **Build:** the `TheorySolver` interface of D5b — `explain_conflict` (the
  three-stage lemma constructor: frontier projection → QuickXplain core, exploiting
  alternative derivations → certificate-bounded generalization), `explain_propagation`,
  and `propagate` (sound-surrogate bounds that prune branches before a full solve).
  Every theory predicate carries its **certificate class** (the D5b table), and the
  solver advertises per-predicate whether sound propagation / conflict explanation is
  available. The outer CDCL search consumes the lemmas; clause-DB bookkeeping is
  off-the-shelf.
- **Test:**
  - *minimality* — removing any literal from a learned lemma makes `(not Target)`
    no longer derivable;
  - *soundness* — candidates satisfying a **sound** lemma all genuinely fail within
    its region (no false permanent prune);
  - *certificate-class integrity* — a lemma whose derivation passes through the
    anisotropic Eliashberg solve is **never** labeled sound unless a residual
    enclosure backs it; the `λ < λ*` lemma is checked against its nonneg-sum bound;
    `dyn-stable` against its soft-mode witness;
  - *propagation vs heuristic* — a sound surrogate bound prunes (asserted: the DFPT
    solve is *not* called on the pruned branch); an unsound surrogate only reorders
    branching and never prunes;
  - *recovers the known threshold* — for a toy in the monotone regime, the lemma
    reproduces `λ*` from inverting Allen-Dynes.
- **Exit:** a theory solver that emits minimal, certificate-classed lemmas and sound
  propagations — CEGAR clause learning is then ordinary CDCL.

### Phase 9 — Incremental parameter sweeps
- **Build:** a parameter-change driver that re-runs the pipeline in a fresh egglog
  context; incrementality is entirely the content-addressed cache (D6) — unchanged
  subgraphs hash identically and hit cache.
- **Test:**
  - *symmetry-preserving change* — perturb a parameter that keeps the symmetry
    (e.g. an isotropic lattice scale): assert only the dependent leaf kernels
    re-run, aggregates reuse/delta-maintain (Phase-5 seam), unaffected solves are
    cache hits;
  - *symmetry-breaking change* — perturb a parameter that splits an orbit: assert
    the fresh context recomputes only the newly-distinct representatives, base
    (parameter-independent) solves are still reused via the shared cache, and no
    stale Phase-4 equality leaks in.
- **Exit:** sweeps cost ≈ the size of the affected subgraph, not the whole graph,
  for both symmetry-preserving and symmetry-breaking changes.

### Phase 10 — Real backend integration
- **Build:** `CpuBackend` for small real systems behind the existing trait, then
  `GpuBackend` / QE FFI (FFT plans, distributed tensors, Krylov, preconditioners).
- **Test:** a small real molecule/crystal phonon matches a QE reference within
  tolerance; orchestration layer unchanged from Phase 3–8.
- **Exit:** the same egglog rules drive real numerics.

---

## 5. Illustrative egglog skeleton (reflecting D2 + D4)

```lisp
;; The backend owns the SCF loop (D2). egglog fires ONE rule to launch the solve
;; when inputs exist; the backend returns the converged result and emits an
;; iteration trace back as data. egglog never advances iterates itself.

(function response (Material Perturbation) Response)     ; converged result handle
(relation perturbation-ready (Material Perturbation))
;; trace emitted BY the backend, for provenance/explanations (rules only read it)
(function iterate     (Material Perturbation i64) Density)
(relation converged-at (Material Perturbation i64))

;; launch the entire loop once; mixing, residual test, max-iter live inside it
(rule ((perturbation-ready m p))
      ((set (response m p) (solve-response-to-convergence m p))))

;; transforms are typed MORPHISMS (D9): egglog saturates their algebra (compose,
;; id, inverse — compose carries the projective phase ω), backend does only the
;; tensor work, and apply S⁻¹ (apply S x) collapses to x for free.
(rewrite (apply g2 (apply g1 x)) (apply (compose g2 g1) x))
(rewrite (apply (id) x) x)
;; symmetry partner by GROUP ACTION, not equality (D4): O(k2) = apply(S, O(k1)),
;; no re-solve, no raw `union`.
(rule ((irreducible-rep k1) (sym-related k1 k2 S) (= o (op-at-k k1)))
      ((set (op-at-k k2) (apply S o))))

;; quality as an APPEND-ONLY relation, never a :merge lattice (D1 layer 3): a demand
;; is served when CanServe holds (directed, per-knob — may insert a projection
;; morphism, never a free lookup), else a deduped solve request is raised. No join
;; is ever taken, so no phantom level.
(relation cached-result (SemanticId Quality TensorHandle))
(relation demand        (SemanticId Quality))
(relation solve-requested (SemanticId Quality))   ; dedup marker, avoids re-solve loops

(rule ((demand id q) (cached-result id actual h) (CanServe q actual))
      ((launch-eph-layer id (serve id q actual h))))   ; reuse; `serve` = identity or projection

(rule ((demand id q)
       (not (exists (actual h) (and (cached-result id actual h) (CanServe q actual))))
       (not (solve-requested id q)))
      ((solve-requested id q)                      ; miss → request exactly q (real solve appends a row)
       (solve-at id q)))
```

---

## 6. Testing strategy (cross-cutting)

- **Mock backend + analytic toys:** scalar SCF fixed point (Phase 2), Dyson
  closed form (Phase 3) — every orchestration test has a known answer.
- **Call-count instrumentation:** the mock backend records per-kernel invocation
  counts; memoization (Phase 1), symmetry (Phase 4), reductions (Phase 5), and
  incrementality (Phase 9) are all *asserted on counts*, not just outputs.
- **Determinism harness:** same semantic object → identical handle ids across runs
  *and machines* (validates D1; handle hashing depends on semantic operands +
  representation context only — never float bits, never execution config). A
  companion test flips execution config (thread count, block size, mixing) and
  asserts the handle id is unchanged.
- **Identity-layer separation (D1):** swapping *representation context*
  (pseudopotential / basis kind / gauge) yields a **different** SemanticId — assert
  no cross-reuse (the silent-wrong-physics guard); changing only the *approximation
  level* keeps the SemanticId and appends a `cached-result` row, and a demand at a
  dominated level reuses a tighter row without recompute (assert via call count).
- **Phantom-quality guard (D1 layer 3):** seed two **incomparable** cached rows for
  one SemanticId — A=`(Ecut 80, k 4×4×4)`, B=`(Ecut 60, k 8×8×8)`. A demand for
  their join C=`(80, 8×8×8)` must **not** fire reuse (`CanServe(C, A)` and
  `CanServe(C, B)` are both false) and must raise exactly one `solve-at id C` (dedup
  marker holds); a demand `q` with `CanServe(q, A)` fires instantly, serving via the
  right path (identity for tolerance, a projection morphism for cutoff). Asserts
  quality never joins into a level no tensor backs.
- **CanServe correctness (D1 layer 3 / D9):** a `cutoff` reuse must serve via the
  projection `P·Δρ`, not a raw handle return — assert the served result equals the
  projected high-cutoff tensor (and is *not* claimed bit-equal to a genuine
  low-cutoff SCF solve); a `tolerance` reuse serves directly; a `k-mesh` request is
  reused only under accuracy intent, never as exact-config reproduction.
- **Value-isolation tests (D1b):** a property test injects a deliberately
  noisy mock kernel that perturbs a scalar (norm/energy) near a decision boundary
  and asserts the **set of unions / equivalence classes is byte-identical** —
  only predicate-gated *relation* facts (e.g. `converged` firing one iteration
  later) may differ, never equality. Plus a **scalar back-door lint**: a static
  check that no rule body pattern-matches a backend `Scalar` value (backend
  scalars surface only as predicate-fact relations). Plus a write-once/idempotence
  test: re-deriving a handle returns the cached tensor, and the debug divergence
  assertion fires when an impure kernel is injected.
- **Termination tests:** the backend loop always halts (converges or reports
  non-convergence at `max-iter`), and the egglog launch rule fires a bounded
  number of times — no phase relies on lucky saturation to stop iterating (D2).
- **Proof-object tests (Phase 8):** the proof object is well-formed (links only to
  real provenance); its human rendering matches a golden chain; and the lemma D5b
  extracts from it is minimal and correctly certificate-classed.

---

## 7. Risks & open questions

- **Scheduler control:** with the backend owning the loop (D2), egglog only needs
  to fire launch rules once and ingest backend-emitted trace data — a lower bar
  than per-iterate driving. Still verify in Phase 0–2 that the crate cleanly
  supports setting a function from an external call and ingesting the returned
  trace nodes.
- **Phantom-quality merge (D1 layer 3):** never model multi-dimensional quality as
  an egglog `:merge` lattice — on an e-class merge the engine joins the tags and
  fabricates a level (e.g. `(80,8×8×8)`) no tensor backs, and the next rule to trust
  it destroys soundness. Quality is an **append-only relation** queried by a
  partial-order predicate; a join may only *schedule* a real solve, never *claim* a
  result. The phantom-quality guard test (§6) is the regression check.
- **Approximation reuse soundness (D1 layer 3):** even with the relation model,
  `CanServe` is valid only where convergence is monotone (and, for cutoff, where the
  projection is sound); a knob that is not systematically convergent must fall back
  to identity, or the cache silently serves an under-converged result. `CanServe` is
  directed and **per-knob** — tolerance serves directly, cutoff via projection,
  k-mesh only under accuracy intent — never a generic componentwise ≤. A proof
  obligation per knob.
- **Projective phase in morphism composition (D9):** the `apply g2 (apply g1 x) →
  apply (compose g2 g1) x` rewrite is unsound if `compose` drops the factor system
  `ω` (nonsymmorphic / double groups). `compose`/`inverse` must carry `ω`; a unit
  test composes two glide operations and checks the result against the direct
  double-application including phase.
- **Representation-context completeness (D1 layer 2 / D8):** forgetting a frame
  component (a gauge convention, a pseudopotential variant) in the identity hash
  causes silent reuse of incompatible physics objects — the worst, hardest-to-spot
  bug class. The identity-layer separation test (§6) is the guard; treat any new
  kernel input as guilty-until-classified.
- **Float canonicalization & GPU non-determinism:** comparisons and tolerances
  must be deterministic; handle ids must hash provenance, not tensor contents, or
  CSE breaks. Real GPU kernels can return different bits for identical inputs
  (atomic reductions, block scheduling) — the write-once cache + value-isolation
  invariant (D1b) insulate e-graph *soundness* from this, but bit-level
  *reproducibility* of a given run additionally needs deterministic kernels, a
  backend QoS concern surfaced in Phase 10.
- **Backend purity:** every external function must be pure & memoizable; an
  accidental impurity silently corrupts CSE and incrementality — enforce via the
  trait contract and determinism tests.
- **Scalar back-door (D1b):** the easy-to-miss violation is not reading a tensor
  but matching on a backend-returned *scalar* (`(= (norm x) (norm y))`), which
  re-imports non-transitive, GPU-noisy equality. Keep backend numerics as opaque
  `Scalar` handles surfaced only as predicate facts; the scalar back-door lint and
  noisy-scalar property test (§6) are the guards.
- **Proof-object completeness:** the proof object (D5) — and therefore every lemma
  D5b derives from it — depends on full provenance + certificates being retained in
  the store; ensure no kernel drops provenance or its attached bound/witness.
- **Gauge/phase convention alignment (D4/D8):** `apply_symmetry`'s fractional-
  translation phase, time-reversal, and gauge-fixing conventions must match the
  real backend's exactly when it arrives (Phase 10 / QE: its `rotate_wfc`-style
  wavefunction rotation, `igk`/FFT-grid index map, and the phase used to symmetrize
  the induced potential/charge). A wavefunction-side and perturbation-side mismatch
  produces a wrong symmetrized response with no norm/eigenvalue symptom — the
  nonsymmorphic phase-sensitive test (Phase 4) is the guard, and the same
  convention must be reused for the perturbation symmetrization in Phase 6.
- **Certificate production for the numerical kernels is THE hard problem (D5b).**
  With the SMT(T) framing, clause minimization is no longer the difficulty —
  conflict analysis is off-the-shelf CDCL. The difficulty has moved to making the
  **theory solver proof-producing** at the floating-point stages: rigorous a-posteriori
  enclosures on the **Sternheimer solve** (residual → solution-error bounds) and the
  **anisotropic Eliashberg solve** (eigenvalue inclusion). Get those and the SMT(T)
  correspondence is load-bearing rather than metaphorical — a genuinely
  proof-producing numerical theory solver. Without them those stages are opaque
  oracles and anything through them is conjectural. This is the ambitious core; scope
  it as a dedicated kernel-backend workstream, not a Phase-8 afterthought.
- **Clause soundness over-claim (D5b):** sound lemmas exist only where a predicate's
  certificate is rigorous (the D5b table) — Allen-Dynes in its monotone regime, the
  `λ` nonneg-sum bound, the soft-mode witness, or a residual enclosure where invested.
  Everything else is *conjectural* (deprioritize, never permanently prune). The
  failure mode is mislabeling conjectural as sound; the certificate-class-integrity
  test (Phase 8b) is the guard, and the CEGAR refinement loop must actually run.
- **Cache is load-bearing for incrementality (D6):** since reuse across parameter
  sweeps depends entirely on the content-addressed cache (not on retaining the
  e-graph), its memory footprint and eviction policy matter — evicting a
  parameter-independent base solve makes a "fresh context" re-incur the full kernel
  cost. Size the cache and prefer persisting expensive base results (on disk if
  needed) over symbolic re-derivation.
- **Convergence semantics:** the backend loop (D2), not egglog, must fail loudly on
  non-converging / oscillating systems — hit `max-iter` and report non-convergence,
  never hang or emit a false fixed point that egglog would then treat as converged.

---

## 8. Dependency / unlock order

```
P0 plumbing ─► P1 memoization ─► P2 ground-state SCF ─► P3 DFPT loop
                                                          │
                                                          ▼
                                          P4 symmetry (IBZ + irrep/operator reduction)
                                                          │
                                                          ▼
                                          P5 weighted reductions
                                                          │
                                                          ▼
                                          P6 e-ph ─► P7 Tc / target
                                                          │
                                                          ▼
                                          P8a proof object (+render) → P8b theory `explain` (CDCL(T))
                                                          │
                                          P9 incrementality ◄──────┘
                                                   │
                                                   ▼
                                          P10 real backend (CPU→GPU/QE)
```

Symmetry precedes reductions because reductions are weighted sums over the
irreducible set — building them full-mesh-first would mean rebuilding them later.
The minimal end-to-end demonstration of the whole thesis is **P0→P3** (a DFPT loop
converging to an analytic answer through egglog). Everything after is breadth
(symmetry, reductions, more physics) or leverage (explanations, incrementality,
real kernels).
