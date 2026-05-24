//! Phase 8b: the theory solver's `explain` interface (D5b) — this *is* CDCL(T).
//!
//! An outer CDCL search ranges over discrete material features (the **frontier
//! vocabulary**); this module is the **theory `T`** (the DFPT/Eliashberg pipeline)
//! and its `explain` interface. The surrounding bookkeeping — decision trail, UIP
//! cut, backjumping, clause-DB minimization — is ordinary CDCL and is *not* built
//! here; what does not fall out for free, and is the content of this phase, is the
//! theory justification:
//!
//! - [`DfptTheory::propagate`] — sound-surrogate bounds that prune a branch *before*
//!   any DFPT solve (theory propagation, not a heuristic).
//! - [`DfptTheory::explain_conflict`] — the three-stage lemma constructor: frontier
//!   projection → minimal core (checked against the cheap bound, never full re-runs)
//!   → certificate-bounded generalization to a region.
//! - per-predicate **certificate class** (D5b gradient): a lemma is *sound* only on
//!   the Allen-Dynes monotone path; through the non-monotone Eliashberg solve it is
//!   *conjectural* (no enclosure invested).
//!
//! Toy theory: `λ` is **additive** over features, `λ(material) = Σ_f contrib[f][v_f]`
//! with `contrib ≥ 0` (a nonneg-sum / Farkas-style certificate). The target is
//! `Tc ≥ Tc*`, equivalently `λ ≥ λ*` in the monotone Allen-Dynes regime, with `λ*`
//! the sound monotone inversion.

use dfpt_backend::{Backend, CpuBackend, TcRegime};
use std::cell::{Cell, RefCell};

/// The clause class a predicate / lemma can carry (D5b certificate gradient).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CertClass {
    /// Backed by a rigorous certificate (monotone inversion, nonneg-sum bound,
    /// soft-mode witness): the lemma may **permanently** prune its region.
    Sound,
    /// No rigorous certificate: a refinable conjecture — deprioritize, never prune.
    Conjectural,
}

/// Which `Tc` model relates `λ` to the target, hence whether `λ < λ* ⇒ Tc < Tc*`
/// is sound (D5b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcModel {
    /// Allen-Dynes in its monotone regime — the inversion is sound.
    AllenDynesMonotone,
    /// Full numerical Eliashberg eigenvalue solve — non-monotone, conjectural.
    Eliashberg,
}

/// A frontier literal: discrete feature `feature` takes value `value`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lit {
    pub feature: usize,
    pub value: usize,
}

/// A learned theory lemma: a **minimal** core (a conjunction of frontier literals
/// whose fixing forces `¬Target`), **generalized** to a region (per core feature,
/// the values that still refute), with its **certificate class**.
#[derive(Clone, Debug)]
pub struct Lemma {
    pub core: Vec<Lit>,
    pub region: Vec<(usize, Vec<usize>)>,
    pub cert: CertClass,
}

/// A (partial) assignment of frontier features; `None` = unassigned (free).
#[derive(Clone, Debug)]
pub struct Assignment(pub Vec<Option<usize>>);

impl Assignment {
    pub fn full(values: &[usize]) -> Self {
        Assignment(values.iter().map(|&v| Some(v)).collect())
    }
}

/// Outcome of theory propagation: whether `¬Target` is *forced* on every completion
/// of the partial assignment, and the certificate class of that inference.
#[derive(Clone, Copy, Debug)]
pub struct Propagation {
    pub forces_not_target: bool,
    pub cert: CertClass,
}

/// The DFPT/Eliashberg theory solver.
pub struct DfptTheory {
    /// `contrib[feature][value] ≥ 0`: additive coupling contribution.
    contrib: Vec<Vec<f64>>,
    mu: f64,
    wlog: f64,
    tc_threshold: f64,
    /// Sound monotone inversion: `Tc(λ*) = Tc*`.
    lambda_star: f64,
    model: TcModel,
    backend: RefCell<CpuBackend>,
    /// How many authoritative (backend) Tc solves were run — to prove a pruned
    /// branch skipped the solve (propagation vs. heuristic).
    full_solves: Cell<usize>,
}

impl DfptTheory {
    pub fn new(
        contrib: Vec<Vec<f64>>,
        mu: f64,
        wlog: f64,
        tc_threshold: f64,
        model: TcModel,
    ) -> Self {
        let backend = CpuBackend::new();
        let lambda_star = backend
            .allen_dynes_lambda_star(tc_threshold, mu, wlog)
            .expect("threshold must be reachable for some lambda");
        DfptTheory {
            contrib,
            mu,
            wlog,
            tc_threshold,
            lambda_star,
            model,
            backend: RefCell::new(backend),
            full_solves: Cell::new(0),
        }
    }

    pub fn lambda_star(&self) -> f64 {
        self.lambda_star
    }
    pub fn full_solves(&self) -> usize {
        self.full_solves.get()
    }
    fn nfeat(&self) -> usize {
        self.contrib.len()
    }
    fn max_contrib(&self, f: usize) -> f64 {
        self.contrib[f].iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    }

    /// Number of frontier features (the CDCL search variables).
    pub fn n_features(&self) -> usize {
        self.nfeat()
    }
    /// Domain size of feature `f` (the number of discrete values it can take).
    pub fn domain_size(&self, f: usize) -> usize {
        self.contrib[f].len()
    }
    /// The target temperature `Tc*` the search is screening for.
    pub fn target(&self) -> f64 {
        self.tc_threshold
    }
    /// The value of feature `f` with the largest coupling contribution. Because λ is
    /// monotone in each contribution, this maximizes λ over `f` — so the strongest
    /// completion of a partial probes whether *any* completion can reach the target.
    pub fn strongest_value(&self, f: usize) -> usize {
        (0..self.contrib[f].len())
            .max_by(|&a, &b| self.contrib[f][a].partial_cmp(&self.contrib[f][b]).unwrap())
            .unwrap()
    }

    /// The certificate class this theory's lemmas can carry, fixed by the `Tc`
    /// model (D5b): sound only on the monotone Allen-Dynes path.
    pub fn cert_class(&self) -> CertClass {
        match self.model {
            TcModel::AllenDynesMonotone => CertClass::Sound,
            TcModel::Eliashberg => CertClass::Conjectural,
        }
    }

    /// SOUND surrogate: an upper bound on `λ` over *every* completion of `a` (fixed
    /// features at their value, free features at their maximum contribution). A
    /// nonneg-sum / Farkas bound — no backend solve.
    pub fn lambda_upper(&self, a: &Assignment) -> f64 {
        (0..self.nfeat())
            .map(|f| match a.0[f] {
                Some(v) => self.contrib[f][v],
                None => self.max_contrib(f),
            })
            .sum()
    }

    /// An UNSOUND surrogate ("ML / descriptor prediction", D5b: no certificate). A
    /// fast guess that may steer branching but must **never** prune. Modeled here as
    /// the optimistic completion (free features at max, like `lambda_upper`) scaled
    /// down — deliberately not a bound.
    pub fn unsound_lambda_hint(&self, a: &Assignment) -> f64 {
        0.5 * self.lambda_upper(a)
    }

    /// Whether fixing exactly `core` (others free at max) keeps `λ` below `λ*` — the
    /// sound refutation check the minimizer runs (cheap, no full kernel re-runs).
    fn core_refutes(&self, a: &Assignment, core: &[usize]) -> bool {
        let upper: f64 = (0..self.nfeat())
            .map(|f| {
                if core.contains(&f) {
                    self.contrib[f][a.0[f].expect("core feature must be assigned")]
                } else {
                    self.max_contrib(f)
                }
            })
            .sum();
        upper < self.lambda_star
    }

    /// **Theory propagation** (D5b): if the sound upper bound already falls below
    /// `λ*`, no completion can reach the target, so `¬Target` is forced — a prune
    /// taken *before* any DFPT solve. Returns `None` when the bound cannot certify
    /// (the branch must be explored / solved).
    pub fn propagate(&self, a: &Assignment) -> Option<Propagation> {
        (self.lambda_upper(a) < self.lambda_star)
            .then(|| Propagation { forces_not_target: true, cert: self.cert_class() })
    }

    /// Why a propagation fired: the same minimal core, as a clause.
    pub fn explain_propagation(&self, a: &Assignment) -> Lemma {
        self.build_lemma(a)
    }

    /// The minimal, certificate-classed conflict clause for an assignment that
    /// refutes the target. Three stages: frontier projection (the assignment is
    /// already over frontier features — no derived intermediates to eliminate),
    /// minimal-core extraction, region generalization.
    pub fn explain_conflict(&self, a: &Assignment) -> Lemma {
        assert!(
            self.lambda_upper(a) < self.lambda_star,
            "explain_conflict requires an assignment that refutes the target"
        );
        self.build_lemma(a)
    }

    fn build_lemma(&self, a: &Assignment) -> Lemma {
        let core = self.minimal_core(a);
        let region = self.generalize(a, &core);
        Lemma { core, region, cert: self.cert_class() }
    }

    /// Deletion-based minimal core: drop any fixed feature whose removal (freeing it
    /// to its max) still refutes. The result is minimal — removing any remaining
    /// literal makes the target derivable again. (QuickXplain is the `O(k·log(n/k))`
    /// refinement of the same minimal-core notion.)
    fn minimal_core(&self, a: &Assignment) -> Vec<Lit> {
        let mut core: Vec<usize> = (0..self.nfeat()).filter(|&f| a.0[f].is_some()).collect();
        let mut i = 0;
        while i < core.len() {
            let mut trial = core.clone();
            trial.remove(i);
            if self.core_refutes(a, &trial) {
                core = trial; // feature i was unnecessary
            } else {
                i += 1;
            }
        }
        core.into_iter().map(|f| Lit { feature: f, value: a.0[f].unwrap() }).collect()
    }

    /// Generalize each core literal to the widest set of values that still refutes
    /// (the rest of the core fixed, non-core features free at max) — bounded by the
    /// sound nonneg-sum certificate.
    fn generalize(&self, a: &Assignment, core: &[Lit]) -> Vec<(usize, Vec<usize>)> {
        core.iter()
            .map(|lit| {
                let f = lit.feature;
                let vals = (0..self.contrib[f].len())
                    .filter(|&v| {
                        let upper: f64 = (0..self.nfeat())
                            .map(|g| {
                                if g == f {
                                    self.contrib[f][v]
                                } else if core.iter().any(|l| l.feature == g) {
                                    self.contrib[g][a.0[g].unwrap()]
                                } else {
                                    self.max_contrib(g)
                                }
                            })
                            .sum();
                        upper < self.lambda_star
                    })
                    .collect();
                (f, vals)
            })
            .collect()
    }

    /// Authoritative `Tc` for a full material, through the real backend pipeline
    /// (vertices → `lambda_eph` → Allen-Dynes / Eliashberg). Returns the value and
    /// the backend regime tag (Phase 7). Counted as a full solve.
    pub fn tc_value(&self, material: &[usize]) -> (f64, TcRegime) {
        let mut bk = self.backend.borrow_mut();
        let terms: Vec<(f64, dfpt_backend::Handle)> = material
            .iter()
            .enumerate()
            .map(|(f, &v)| {
                let g = bk.scalar(self.contrib[f][v].sqrt(), 0.0).unwrap();
                (1.0, g) // |g|^2 = contrib[f][v], so lambda = Σ contrib
            })
            .collect();
        let lambda = bk.lambda_eph(&terms).unwrap();
        self.full_solves.set(self.full_solves.get() + 1);
        match self.model {
            TcModel::AllenDynesMonotone => {
                let tc = bk.allen_dynes_h(&lambda, self.mu, self.wlog).unwrap();
                let regime = bk.tc_regime_of(tc.id()).unwrap();
                (bk.value_of(&tc).real, regime)
            }
            TcModel::Eliashberg => {
                // Route through the numerical Eliashberg eigenvalue solve: a
                // lambda-scaled Hermitian kernel. The value is a Tc-proxy; the point
                // is the regime tag (EliashbergNumerical -> conjectural).
                let lam = bk.value_of(&lambda).real;
                let k = bk.dense("Kth", 2, 2, &[lam, 0.0, 0.0, 0.5 * lam]).unwrap();
                let (ev, rep) = bk.eliashberg_max_eig(&k).unwrap();
                let regime = bk.tc_regime_of(ev.id()).unwrap();
                (rep.value, regime)
            }
        }
    }

    /// Does this material genuinely miss the target under the authoritative solve?
    pub fn genuinely_fails(&self, material: &[usize]) -> bool {
        self.tc_value(material).0 < self.tc_threshold
    }
}
