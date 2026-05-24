//! D-F: the CDCL(T) search loop. Completeness vs brute force with far fewer solves;
//! sound clauses never over-prune; a conjectural over-prune is detected and refined
//! by CEGAR.

use dfpt_egglog::cdcl::{brute_force, CdclSearch};
use dfpt_egglog::theory::{CertClass, DfptTheory, Lit, TcModel};

// 4 features × 3 values; contribution per value [0.2, 0.5, 0.8] (λ = Σ ∈ [0.8, 3.2]).
// target Tc=100 K at ω_log=600 K => λ* ≈ 2.6, so only strongly-coupled tuples pass
// and propagation prunes most of the 81 candidates before any solve.
fn theory() -> DfptTheory {
    DfptTheory::new(vec![vec![0.2, 0.5, 0.8]; 4], 0.10, 600.0, 100.0, TcModel::AllenDynesMonotone)
}

#[test]
fn cdcl_matches_brute_force_with_fewer_solves() {
    let (bf, total) = brute_force(&theory());

    let t = theory();
    let mut s = CdclSearch::new(&t);
    let cdcl = s.solve();

    assert_eq!(cdcl, bf, "CDCL(T) must find exactly the brute-force solution set");
    assert!(!bf.is_empty() && bf.len() < total, "the toy must have a nontrivial solution set");
    assert!(
        s.stats().solves < total,
        "payoff: CDCL did {} authoritative solves vs brute force {}",
        s.stats().solves,
        total
    );
    assert!(s.stats().theory_prunes > 0, "theory propagation must prune subtrees");
}

#[test]
fn sound_clauses_never_over_prune() {
    let t = theory();
    let mut s = CdclSearch::new(&t);
    let sols = s.solve(); // complete (== brute force, proven above)

    // The soundness obligation: a SOUND clause's region genuinely has no solution,
    // i.e. no actual solution matches a sound core.
    for (core, cert) in s.nogood_cores() {
        if cert == CertClass::Sound {
            let over_pruned = sols.iter().any(|sol| core.iter().all(|l| sol[l.feature] == l.value));
            assert!(!over_pruned, "a SOUND clause excluded a real solution (over-prune): {core:?}");
        }
    }
}

#[test]
fn conjectural_over_prune_is_detected_and_refined() {
    let (bf, _) = brute_force(&theory());
    let t = theory();
    let mut s = CdclSearch::new(&t);

    // A CONJECTURAL clause (as if from an unreliable Eliashberg estimate) wrongly
    // claims feature 0's *strongest* value is barren — but that value HELPS reach the
    // target, so the claim over-prunes.
    let best = t.strongest_value(0);
    assert!(bf.iter().any(|sol| sol[0] == best), "there are real solutions with f0 = strongest");
    s.inject_nogood(vec![Lit { feature: 0, value: best }], CertClass::Conjectural);

    let pruned = s.solve();
    assert!(pruned.len() < bf.len(), "the conjectural clause must over-prune (miss solutions)");
    assert!(
        !pruned.iter().any(|sol| sol[0] == best),
        "all f0 = strongest solutions were (wrongly) pruned"
    );

    // CEGAR: re-verify the conjectural clause, find the counterexample, drop it.
    let recovered = s.cegar_refine();
    assert!(!recovered.is_empty(), "CEGAR must find a counterexample to the conjectural clause");
    assert!(recovered.iter().all(|c| c[0] == best), "the counterexample lies in the over-pruned region");

    // Completeness restored after refinement.
    let after = s.solve();
    assert_eq!(after, bf, "after CEGAR refinement the search is complete again");

    // A SOUND clause in the same spot would NOT be refuted (the strongest probe
    // confirms its region only when genuinely barren) — sound clauses prune forever.
}
