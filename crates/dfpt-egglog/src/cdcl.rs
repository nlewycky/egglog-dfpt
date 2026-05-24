//! D-F: the CDCL(T) outer search loop over the DfptTheory (Phase 8b).
//!
//! This is the SMT(T) / CDCL(T) driver the project's framing calls for: an outer
//! search over discrete material features (the CDCL layer), with the DFPT/Eliashberg
//! pipeline as the theory `T`. Decisions assign features; the theory supplies
//!   - **propagation** — a sound surrogate bound that prunes a whole subtree *before*
//!     any expensive solve (`DfptTheory::propagate`), and
//!   - **conflict explanation** — a minimal core learned as a persistent **nogood**
//!     (`DfptTheory::explain_conflict`).
//! Learned nogoods prune symmetric subtrees; conflict-directed backjumping skips
//! decision levels not in the core. SOUND clauses prune permanently; CONJECTURAL
//! clauses are re-verified and dropped on a counterexample (CEGAR, the
//! abstraction-refinement half). The payoff: far fewer authoritative solves than
//! brute-force enumeration.
//!
//! The clause-DB bookkeeping is deliberately minimal (not an industrial SAT core);
//! the content is the theory integration — exactly what does *not* fall out of
//! off-the-shelf CDCL.

use crate::theory::{Assignment, CertClass, DfptTheory, Lit};

/// Search effort counters. `solves` is the real cost (authoritative `tc_value`
/// calls = backend kernel runs); everything else is cheap bookkeeping.
#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub solves: usize,
    pub propagations: usize,
    pub theory_prunes: usize,
    pub clause_prunes: usize,
    pub backjumps: usize,
    pub learned: usize,
}

#[derive(Clone, Debug)]
struct Nogood {
    core: Vec<Lit>,
    cert: CertClass,
}

pub struct CdclSearch<'a> {
    theory: &'a DfptTheory,
    nfeat: usize,
    domains: Vec<usize>,
    target: f64,
    nogoods: Vec<Nogood>,
    stats: Stats,
    solutions: Vec<Vec<usize>>,
}

impl<'a> CdclSearch<'a> {
    pub fn new(theory: &'a DfptTheory) -> Self {
        let nfeat = theory.n_features();
        let domains = (0..nfeat).map(|f| theory.domain_size(f)).collect();
        let target = theory.target();
        CdclSearch { theory, nfeat, domains, target, nogoods: Vec::new(), stats: Stats::default(), solutions: Vec::new() }
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// The learned/injected clauses as `(core, cert)` — for the soundness audit.
    pub fn nogood_cores(&self) -> Vec<(Vec<Lit>, CertClass)> {
        self.nogoods.iter().map(|n| (n.core.clone(), n.cert)).collect()
    }

    /// Inject a clause, as if learned from a conflict-check — used to demonstrate
    /// CEGAR refinement of a conjectural over-prune.
    pub fn inject_nogood(&mut self, core: Vec<Lit>, cert: CertClass) {
        self.nogoods.push(Nogood { core, cert });
    }

    /// Run the CDCL(T) search; returns every feature assignment with `Tc ≥ target`,
    /// sorted (so it can be compared against brute force).
    pub fn solve(&mut self) -> Vec<Vec<usize>> {
        self.solutions.clear();
        let mut assign = vec![None; self.nfeat];
        self.dfs(&mut assign, 0);
        self.solutions.sort();
        self.solutions.clone()
    }

    fn nogood_matches(core: &[Lit], assign: &[Option<usize>]) -> bool {
        core.iter().all(|l| assign[l.feature] == Some(l.value))
    }

    fn learn(&mut self, core: Vec<Lit>, cert: CertClass) {
        if !self.nogoods.iter().any(|n| n.core == core) {
            self.nogoods.push(Nogood { core, cert });
            self.stats.learned += 1;
        }
    }

    /// Returns `Some(feature)` to backjump to that decision level on conflict, or
    /// `None` when the subtree was explored normally.
    fn dfs(&mut self, assign: &mut Vec<Option<usize>>, feat: usize) -> Option<usize> {
        // 1. Theory propagation: can no completion of this partial reach the target?
        let partial = Assignment(assign.clone());
        self.stats.propagations += 1;
        if self.theory.propagate(&partial).is_some() {
            let lemma = self.theory.explain_conflict(&partial);
            let target = lemma.core.iter().map(|l| l.feature).max().unwrap_or(0);
            self.learn(lemma.core, lemma.cert);
            self.stats.theory_prunes += 1;
            return Some(target);
        }

        // 2. Leaf that survived propagation: the authoritative solve (the real cost).
        if feat == self.nfeat {
            self.stats.solves += 1;
            let full: Vec<usize> = assign.iter().map(|x| x.unwrap()).collect();
            if self.theory.tc_value(&full).0 >= self.target {
                self.solutions.push(full);
            }
            return None;
        }

        // 3. Decide feature `feat`.
        for v in 0..self.domains[feat] {
            assign[feat] = Some(v);
            // Clause propagation: skip a value that completes a known-barren core.
            if self.nogoods.iter().any(|n| Self::nogood_matches(&n.core, assign)) {
                self.stats.clause_prunes += 1;
                assign[feat] = None;
                continue;
            }
            let r = self.dfs(assign, feat + 1);
            assign[feat] = None;
            match r {
                // Conflict core doesn't involve `feat` -> backjump past this level.
                Some(t) if t < feat => {
                    self.stats.backjumps += 1;
                    return Some(t);
                }
                // t == feat (this level is in the core) or None: keep trying values.
                _ => {}
            }
        }
        None
    }

    /// CEGAR refinement: re-verify each CONJECTURAL clause with the authoritative
    /// solve. Probe the *strongest* completion of its core (maximal λ); if that
    /// reaches the target the clause over-pruned a real solution — drop it and report
    /// the counterexample. SOUND clauses are trusted and never re-checked. Returns
    /// the recovered counterexamples.
    pub fn cegar_refine(&mut self) -> Vec<Vec<usize>> {
        let mut recovered = Vec::new();
        let mut kept = Vec::new();
        for ng in std::mem::take(&mut self.nogoods) {
            if ng.cert == CertClass::Sound {
                kept.push(ng);
                continue;
            }
            // Strongest completion of the core: core values fixed, the rest at their
            // maximal-coupling value. If even this fails, no completion succeeds.
            let mut cand: Vec<usize> = (0..self.nfeat).map(|f| self.theory.strongest_value(f)).collect();
            for l in &ng.core {
                cand[l.feature] = l.value;
            }
            self.stats.solves += 1;
            if self.theory.tc_value(&cand).0 >= self.target {
                recovered.push(cand); // counterexample: the conjectural clause was wrong
            } else {
                kept.push(ng); // holds for the strongest probe -> keep
            }
        }
        recovered.sort();
        self.nogoods = kept;
        recovered
    }
}

/// Brute-force baseline: solve every full assignment. Returns the (sorted) solution
/// set and the number of solves (the size of the search space).
pub fn brute_force(theory: &DfptTheory) -> (Vec<Vec<usize>>, usize) {
    let nfeat = theory.n_features();
    let domains: Vec<usize> = (0..nfeat).map(|f| theory.domain_size(f)).collect();
    let target = theory.target();
    let total: usize = domains.iter().product();
    let mut sols = Vec::new();
    let mut idx = vec![0usize; nfeat];
    for _ in 0..total {
        if theory.tc_value(&idx).0 >= target {
            sols.push(idx.clone());
        }
        // increment mixed-radix counter
        for k in 0..nfeat {
            idx[k] += 1;
            if idx[k] < domains[k] {
                break;
            }
            idx[k] = 0;
        }
    }
    sols.sort();
    (sols, total)
}
