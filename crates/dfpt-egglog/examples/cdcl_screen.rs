//! D-F end-to-end: a CDCL(T) screen over a discrete material space, vs brute force.
//!
//! Run: cargo run -p dfpt-egglog --example cdcl_screen

use dfpt_egglog::cdcl::{brute_force, CdclSearch};
use dfpt_egglog::theory::{CertClass, DfptTheory, Lit, TcModel};

fn theory() -> DfptTheory {
    // 4 features × 3 coupling values; screen for Tc ≥ 100 K (λ* ≈ 2.6).
    DfptTheory::new(vec![vec![0.2, 0.5, 0.8]; 4], 0.10, 600.0, 100.0, TcModel::AllenDynesMonotone)
}

fn main() {
    let (bf, total) = brute_force(&theory());
    println!("Search space: {total} candidates (4 features × 3 values).");
    println!("Brute force:  {total} authoritative solves -> {} pass (Tc ≥ 100 K).\n", bf.len());

    let t = theory();
    let mut s = CdclSearch::new(&t);
    let sols = s.solve();
    let st = s.stats();
    println!("CDCL(T):");
    println!("  authoritative solves : {:>3}   (vs {total} brute force — the payoff)", st.solves);
    println!("  theory-propagation prunes (subtrees skipped before any solve): {}", st.theory_prunes);
    println!("  learned-clause prunes (symmetric subtrees): {}", st.clause_prunes);
    println!("  backjumps: {}   learned clauses: {}", st.backjumps, st.learned);
    println!("  solutions found: {} (matches brute force: {})\n", sols.len(), sols == bf);

    // CEGAR: a conjectural clause (e.g. from an unreliable Eliashberg estimate)
    // wrongly prunes the strongest value of feature 0.
    let best = t.strongest_value(0);
    let mut s2 = CdclSearch::new(&t);
    s2.inject_nogood(vec![Lit { feature: 0, value: best }], CertClass::Conjectural);
    let pruned = s2.solve();
    println!("With a CONJECTURAL clause '(f0 = {best}) ⇒ barren' (over-pruning):");
    println!("  solutions found: {} (incomplete — {} missed)", pruned.len(), bf.len() - pruned.len());
    let recovered = s2.cegar_refine();
    let after = s2.solve();
    println!("  CEGAR refinement: found {} counterexample(s), dropped the clause", recovered.len());
    println!("  solutions after refinement: {} (complete again: {})", after.len(), after == bf);
    println!("\nSound clauses prune permanently; conjectural ones are refined on a counterexample.");
}
