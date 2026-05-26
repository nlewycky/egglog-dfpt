//! D-E E3: cross-run learning. A cold search learns sound nogoods; persisting them
//! and re-injecting into a fresh search lets the next run start pre-pruned — the same
//! solutions with no extra work, the knowledge accumulating across sessions.

use dfpt_egglog::cdcl::CdclSearch;
use dfpt_egglog::learn_persist::{load_nogoods, save_nogoods};
use dfpt_egglog::theory::{CertClass, DfptTheory, TcModel};

fn theory() -> DfptTheory {
    DfptTheory::new(vec![vec![0.2, 0.5, 0.8]; 4], 0.10, 600.0, 100.0, TcModel::AllenDynesMonotone)
}

#[test]
fn sound_nogoods_persist_and_prune_a_fresh_search() {
    let path = std::env::temp_dir().join(format!("dfpt_nogoods_{}.bin", std::process::id()));

    // Cold run: no prior knowledge.
    let t = theory();
    let mut cold = CdclSearch::new(&t);
    let cold_sols = cold.solve();
    let cold = cold; // freeze
    let cores = cold.nogood_cores();
    let sound_count = cores.iter().filter(|(_, c)| *c == CertClass::Sound).count();
    assert!(sound_count > 0, "the cold run must learn at least one sound clause to persist");

    save_nogoods(&cores, &path).unwrap();

    // Warm run: a fresh search seeded with the persisted sound clauses.
    let t2 = theory();
    let mut warm = CdclSearch::new(&t2);
    let loaded = load_nogoods(&path).unwrap();
    assert_eq!(loaded.len(), sound_count, "all sound clauses round-trip");
    for core in loaded {
        warm.inject_nogood(core, CertClass::Sound);
    }
    let warm_sols = warm.solve();

    // Soundness preserved: identical solution set (persisted sound clauses never
    // over-prune).
    assert_eq!(warm_sols, cold_sols, "cross-run learning must not change the answer");
    // The persisted clauses are actively used from the start of the warm run...
    assert!(warm.stats().clause_prunes > 0, "injected clauses must prune in the fresh run");
    // ...and the warm run does no MORE expensive solves than the cold run: the
    // accumulated knowledge can only help.
    assert!(
        warm.stats().solves <= cold.stats().solves,
        "warm solves {} must not exceed cold solves {}",
        warm.stats().solves,
        cold.stats().solves
    );
    // The concrete payoff: the pre-injected clauses prune subtrees *shallowly* (before
    // descent), so the warm run explores strictly less of the tree — fewer theory
    // propagations for the same answer.
    assert!(
        warm.stats().propagations < cold.stats().propagations,
        "warm propagations {} should be fewer than cold {} (pre-pruned search)",
        warm.stats().propagations,
        cold.stats().propagations
    );

    eprintln!(
        "cold: solves={} props={} prunes={} | warm: solves={} props={} prunes={} | sound persisted={}",
        cold.stats().solves,
        cold.stats().propagations,
        cold.stats().clause_prunes,
        warm.stats().solves,
        warm.stats().propagations,
        warm.stats().clause_prunes,
        sound_count
    );

    std::fs::remove_file(&path).ok();
}

#[test]
fn conjectural_clauses_are_not_persisted() {
    let path = std::env::temp_dir().join(format!("dfpt_nogoods_conj_{}.bin", std::process::id()));
    // Hand a search a conjectural clause alongside any sound ones it learns.
    let t = theory();
    let mut s = CdclSearch::new(&t);
    s.solve();
    s.inject_nogood(
        vec![dfpt_egglog::theory::Lit { feature: 0, value: 2 }],
        CertClass::Conjectural,
    );
    let cores = s.nogood_cores();
    let conj = cores.iter().filter(|(_, c)| *c == CertClass::Conjectural).count();
    assert!(conj > 0, "test setup: there is a conjectural clause present");

    save_nogoods(&cores, &path).unwrap();
    let loaded = load_nogoods(&path).unwrap();
    // Only sound clauses survive persistence — conjectures must be re-validated, not
    // trusted across runs.
    let sound = cores.iter().filter(|(_, c)| *c == CertClass::Sound).count();
    assert_eq!(loaded.len(), sound, "conjectural clauses must NOT be persisted");

    std::fs::remove_file(&path).ok();
}
