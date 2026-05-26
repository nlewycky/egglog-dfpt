//! D-E E3: cross-run learning. The CDCL(T) search learns SOUND nogoods (regions a
//! rigorous certificate proves barren). Persisting them lets the *next* run start
//! pre-pruned — the same answer with strictly less search. Over many sessions this is
//! how the system chips away at a problem too large to crack in one run: each run
//! banks its sound deductions for the next.
//!
//! Run: cargo run -p dfpt-egglog --example persistent_learning

use dfpt_egglog::cdcl::CdclSearch;
use dfpt_egglog::learn_persist::{load_nogoods, save_nogoods};
use dfpt_egglog::theory::{CertClass, DfptTheory, TcModel};

fn theory() -> DfptTheory {
    // 4 features × 3 coupling values; target Tc = 100 K. Allen-Dynes monotone ⇒ the
    // learned λ-deficiency clauses are SOUND (safe to persist).
    DfptTheory::new(vec![vec![0.2, 0.5, 0.8]; 4], 0.10, 600.0, 100.0, TcModel::AllenDynesMonotone)
}

fn main() {
    let path = std::env::temp_dir().join("dfpt_demo_nogoods.bin");

    // --- Session 1 (cold): no prior knowledge. ---
    let t = theory();
    let mut cold = CdclSearch::new(&t);
    let sols = cold.solve();
    let cores = cold.nogood_cores();
    let sound = cores.iter().filter(|(_, c)| *c == CertClass::Sound).count();
    save_nogoods(&cores, &path).unwrap();

    println!("Session 1 (cold):");
    println!("  solutions found : {}", sols.len());
    println!("  propagations    : {}", cold.stats().propagations);
    println!("  solves          : {}", cold.stats().solves);
    println!("  sound clauses learned & persisted : {sound}\n");

    // --- Session 2 (warm): a fresh search seeded with the persisted sound clauses. ---
    let t2 = theory();
    let mut warm = CdclSearch::new(&t2);
    for core in load_nogoods(&path).unwrap() {
        warm.inject_nogood(core, CertClass::Sound);
    }
    let sols2 = warm.solve();

    println!("Session 2 (warm, sound clauses reloaded):");
    println!("  solutions found : {}  (identical: {})", sols2.len(), sols2 == sols);
    println!("  propagations    : {}", warm.stats().propagations);
    println!("  solves          : {}", warm.stats().solves);
    println!("  clause prunes   : {}  (the reloaded knowledge, pruning from the start)", warm.stats().clause_prunes);

    let saved = cold.stats().propagations as i64 - warm.stats().propagations as i64;
    println!(
        "\nCross-run learning: {saved} fewer propagations for the same {} solutions —",
        sols.len()
    );
    println!("the warm run reused last session's sound deductions instead of re-deriving them.");
    println!("(Conjectural clauses are NOT persisted: an unverified guess must never");
    println!("permanently prune a real solution across runs.)");

    std::fs::remove_file(&path).ok();
}
