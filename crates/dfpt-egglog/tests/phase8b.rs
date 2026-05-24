//! Phase 8b: the theory-solver `explain` interface (CDCL(T) / D5b). Five checks
//! mapping to the plan: minimality, soundness, certificate-class integrity,
//! propagation vs. heuristic, and recovery of the known threshold.

use dfpt_backend::{Backend, CpuBackend, TcRegime};
use dfpt_egglog::theory::{Assignment, CertClass, DfptTheory, Lit, TcModel};

const MU: f64 = 0.1;
const WLOG: f64 = 500.0;
const THRESH: f64 = 40.0;

// element contributions [0.3,0.6,0.9], lattice [0.1,0.4,0.7]; lambda = sum, in
// [0.4, 1.6]; lambda* ~ 1.10 (Allen-Dynes inversion of Tc=40).
fn contrib() -> Vec<Vec<f64>> {
    vec![vec![0.3, 0.6, 0.9], vec![0.1, 0.4, 0.7]]
}

fn theory(model: TcModel) -> DfptTheory {
    DfptTheory::new(contrib(), MU, WLOG, THRESH, model)
}

fn assign_core(nfeat: usize, core: &[Lit]) -> Assignment {
    let mut v = vec![None; nfeat];
    for l in core {
        v[l.feature] = Some(l.value);
    }
    Assignment(v)
}

#[test]
fn learned_lemma_is_minimal() {
    let t = theory(TcModel::AllenDynesMonotone);
    // (element=0, lattice=0): lambda = 0.4 < lambda* -> refutes the target.
    let conflict = Assignment::full(&[0, 0]);
    let lemma = t.explain_conflict(&conflict);
    assert!(!lemma.core.is_empty());

    // Fixing the whole core forces ¬Target...
    let core_assign = assign_core(2, &lemma.core);
    assert!(t.propagate(&core_assign).is_some(), "the core must force ¬Target");

    // ...but removing ANY core literal makes the target derivable again (minimal).
    for i in 0..lemma.core.len() {
        let mut reduced = lemma.core.clone();
        reduced.remove(i);
        let weaker = assign_core(2, &reduced);
        assert!(
            t.propagate(&weaker).is_none(),
            "dropping core literal {:?} must un-force ¬Target (core not minimal)",
            lemma.core[i]
        );
    }
}

#[test]
fn sound_lemma_never_falsely_prunes() {
    let t = theory(TcModel::AllenDynesMonotone);
    let lemma = t.explain_conflict(&Assignment::full(&[0, 0]));
    assert_eq!(lemma.cert, CertClass::Sound);

    // Every material consistent with the (generalized) sound lemma must GENUINELY
    // fail under the authoritative backend solve — no false permanent prune.
    // The lemma's core fixes some features to a region; the rest are free.
    let region: std::collections::HashMap<usize, Vec<usize>> = lemma.region.into_iter().collect();
    for e in 0..3 {
        for l in 0..3 {
            let material = [e, l];
            let in_region = lemma
                .core
                .iter()
                .all(|lit| region[&lit.feature].contains(&material[lit.feature]));
            if in_region {
                assert!(
                    t.genuinely_fails(&material),
                    "material {material:?} satisfies the sound lemma but does NOT fail"
                );
            }
        }
    }
}

#[test]
fn certificate_class_tracks_the_derivation_regime() {
    let conflict = Assignment::full(&[0, 0]);

    // Allen-Dynes monotone path: the lemma is SOUND, and its nonneg-sum certificate
    // holds (the upper bound over the core falls below lambda*).
    let sound = theory(TcModel::AllenDynesMonotone);
    let lemma = sound.explain_conflict(&conflict);
    assert_eq!(lemma.cert, CertClass::Sound);
    let core_assign = assign_core(2, &lemma.core);
    assert!(sound.lambda_upper(&core_assign) < sound.lambda_star(), "nonneg-sum bound must certify");
    // ...cross-checked against the backend regime tag (Phase 7).
    assert_eq!(sound.tc_value(&[0, 0]).1, TcRegime::AllenDynesMonotone);

    // Eliashberg path: the REGION lemma (λ < λ* ⇒ ¬Target) stays CONJECTURAL — the
    // λ→Tc map is non-monotone, so the surrogate region argument isn't justified,
    // regardless of eigenvalue accuracy.
    let conj = theory(TcModel::Eliashberg);
    assert_eq!(conj.explain_conflict(&conflict).cert, CertClass::Conjectural);
    // But the per-POINT eigenvalue IS now rigorously enclosed (D-B, Kato-Temple): the
    // isolated max yields a sound point verdict (EliashbergEnclosed), even though a
    // region clause over it is not. (A degenerate max would stay EliashbergNumerical.)
    assert_eq!(conj.tc_value(&[0, 0]).1, TcRegime::EliashbergEnclosed);
    assert!(conj.tc_value(&[0, 0]).1.is_sound(), "an enclosed point verdict is sound");
}

#[test]
fn sound_surrogate_prunes_without_a_solve_unsound_never_prunes() {
    let t = theory(TcModel::AllenDynesMonotone);

    // Sound surrogate: lattice=0 fixed, element free. Upper bound = 0.9 + 0.1 = 1.0
    // < lambda* -> ¬Target forced, with NO backend solve.
    let prunable = Assignment(vec![None, Some(0)]);
    let prop = t.propagate(&prunable).expect("sound bound must prune");
    assert_eq!(prop.cert, CertClass::Sound);
    assert_eq!(t.full_solves(), 0, "a pruned branch must NOT call the DFPT solve");

    // A branch the sound bound cannot certify: element=2 fixed, lattice free. Upper
    // bound = 0.9 + 0.7 = 1.6 >= lambda* -> no sound prune, even though the UNSOUND
    // surrogate "predicts" a low lambda. The heuristic must never trigger a prune.
    let not_prunable = Assignment(vec![Some(2), None]);
    assert!(t.unsound_lambda_hint(&not_prunable) < t.lambda_star(), "heuristic guesses low");
    assert!(t.propagate(&not_prunable).is_none(), "unsound surrogate must not prune");
    assert_eq!(t.full_solves(), 0, "propagation never runs the authoritative solve");
}

#[test]
fn recovers_the_allen_dynes_threshold() {
    let t = theory(TcModel::AllenDynesMonotone);

    // lambda* is exactly the backend's sound monotone inversion of Tc = 40.
    let bk = CpuBackend::new();
    let lstar_ref = bk.allen_dynes_lambda_star(THRESH, MU, WLOG).unwrap();
    assert!((t.lambda_star() - lstar_ref).abs() < 1e-12, "lambda* must match the inversion");

    // Round-trip: Tc(lambda*) = 40.
    let mut bk2 = CpuBackend::new();
    let tc_at_star = bk2.allen_dynes(t.lambda_star(), MU, WLOG).unwrap();
    assert!((bk2.value_of(&tc_at_star).real - THRESH).abs() < 1e-4, "Tc(lambda*) must be the threshold");

    // The threshold sits between two real materials: lambda = 1.0 fails, lambda = 1.3
    // succeeds — so the region boundary the theory draws reproduces lambda*.
    assert!(t.genuinely_fails(&[2, 0]), "lambda=1.0 (<lambda*) must miss the target");
    assert!(!t.genuinely_fails(&[2, 1]), "lambda=1.3 (>lambda*) must clear the target");
    assert!(t.lambda_star() > 1.0 && t.lambda_star() < 1.3, "lambda* must lie between them");
}
