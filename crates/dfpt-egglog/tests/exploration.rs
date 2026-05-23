//! Exploration harness (not part of the phase suite): put the system through its
//! paces to gain real-world experience — determinism across runs, graceful failure
//! on bad inputs, the proof object on a branching DAG, cache behavior under a
//! realistic workload, and a mini end-to-end screening on the real backend.
//! Run with: cargo test -p dfpt-egglog --test exploration -- --nocapture

use dfpt_backend::{Backend, CpuBackend, ScfOpts};
use dfpt_egglog::theory::{Assignment, DfptTheory, TcModel};

const CHI0: [f64; 9] = [0.50, 0.10, 0.0, 0.10, 0.40, 0.05, 0.0, 0.05, 0.30];
const KD: [f64; 9] = [0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2];
const VEXT: [f64; 3] = [1.0, 0.5, -0.3];
const HSYM: [f64; 9] = [0.0, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 1.0, 1.0];

// ---- Probe 1: determinism of handle ids across independent backend instances ----
fn deep_pipeline_ids() -> Vec<u64> {
    let mut b = CpuBackend::new();
    let chi0 = b.dense("chi0", 3, 3, &CHI0).unwrap();
    let kk = b.dense("K", 3, 3, &KD).unwrap();
    let v = b.dense("dVext", 3, 1, &VEXT).unwrap();
    let (drho, _) = b.solve_linear_scf(&chi0, &kk, &v, ScfOpts { tol: 1e-12, ..Default::default() }).unwrap();
    let h = b.dense("H", 3, 3, &HSYM).unwrap();
    let (psi, _) = b.eig_state(&h, 0).unwrap();
    let kdrho = b.matmul(&kk, &drho).unwrap();
    let dv = b.axpy((1.0, 0.0), &kdrho, &v).unwrap();
    let dvop = b.diag(&dv).unwrap();
    let g = b.eph_vertex(&psi, &dvop, &psi).unwrap();
    let lam = b.lambda_eph(&[(0.8, g.clone())]).unwrap();
    let tc = b.allen_dynes_h(&lam, 0.1, 500.0).unwrap();
    vec![drho.id(), psi.id(), dv.id(), dvop.id(), g.id(), lam.id(), tc.id()]
}

#[test]
fn probe_determinism_across_runs() {
    let a = deep_pipeline_ids();
    let b = deep_pipeline_ids();
    eprintln!("[determinism] run-1 ids: {a:?}");
    eprintln!("[determinism] run-2 ids: {b:?}");
    assert_eq!(a, b, "FINDING: same semantic pipeline produced different ids across runs");
    eprintln!("[determinism] OK — identical handle ids across two independent backends");
}

// ---- Probe 2: graceful failure on bad inputs (must Err, never panic/UB) ----
#[test]
fn probe_robustness_bad_inputs() {
    let mut b = CpuBackend::new();

    let singular = b.dense("S", 2, 2, &[1.0, 1.0, 1.0, 1.0]).unwrap();
    eprintln!("[robust] inverse(singular)        -> {:?}", b.inverse(&singular).map(|h| h.id()));

    let a23 = b.dense("a23", 2, 3, &[1.0; 6]).unwrap();
    let a22 = b.dense("a22", 2, 2, &[1.0; 4]).unwrap();
    eprintln!("[robust] matmul(2x3, 2x2)          -> {:?}", b.matmul(&a23, &a22).map(|h| h.id()));

    let h = b.dense("h3", 3, 3, &HSYM).unwrap();
    eprintln!("[robust] eig_state(band=99)        -> {:?}", b.eig_state(&h, 99).map(|(x, _)| x.id()));

    eprintln!("[robust] weighted_reduce(empty)    -> {:?}", b.weighted_reduce(&[]).map(|h| h.id()));

    let ah = b.dense("a", 1, 1, &[1.5]).unwrap();
    let uh = b.dense("u", 1, 1, &[1.2]).unwrap();
    let vh = b.dense("v", 1, 1, &[1.0]).unwrap();
    let (_x, rep) = b.solve_linear_scf(&ah, &uh, &vh, ScfOpts { max_iter: 50, ..Default::default() }).unwrap();
    eprintln!("[robust] scf(|aU|=1.8) converged?  -> {} (iters {})", rep.converged(), rep.iterations);

    // Singular system: now rejected (FullPivLU rank check), not a silent inf/NaN.
    let sing = b.dense("Asing", 2, 2, &[1.0, 1.0, 1.0, 1.0]).unwrap();
    let rhs = b.dense("rhs", 2, 1, &[1.0, 2.0]).unwrap();
    let lu = b.lu_solve(&sing, &rhs);
    eprintln!("[robust] lu_solve(singular)        -> {:?}", lu.as_ref().map(|h| h.id()));
    assert!(lu.is_err(), "lu_solve must reject a singular system");
    eprintln!("[robust] survived all bad inputs without panic");
}

// ---- Probe 3: proof object on a BRANCHING DAG (e-ph vertex, two wf branches) ----
#[test]
fn probe_proof_object_branching() {
    let mut b = CpuBackend::new();
    let hk = b.dense("Hk", 3, 3, &HSYM).unwrap();
    let hkq = b.dense("Hkq", 3, 3, &[1.0, 0.2, 0.0, 0.2, 0.0, 0.3, 0.0, 0.3, 0.5]).unwrap();
    let (psi_in, _) = b.eig_state(&hk, 0).unwrap();
    let (psi_out, _) = b.eig_state(&hkq, 0).unwrap();
    let chi0 = b.dense("chi0", 3, 3, &CHI0).unwrap();
    let kk = b.dense("K", 3, 3, &KD).unwrap();
    let v = b.dense("dVext", 3, 1, &VEXT).unwrap();
    let (drho, _) = b.solve_linear_scf(&chi0, &kk, &v, ScfOpts { tol: 1e-12, ..Default::default() }).unwrap();
    let kdrho = b.matmul(&kk, &drho).unwrap();
    let dvv = b.axpy((1.0, 0.0), &kdrho, &v).unwrap();
    let dv = b.diag(&dvv).unwrap();
    let g = b.eph_vertex(&psi_out, &dv, &psi_in).unwrap();

    let proof = b.proof_object(g.id()).expect("vertex proof");
    eprintln!("[proof] e-ph vertex tree:\n{}", proof.render());
    let chain = proof.because_chain();
    eprintln!("[proof] because-chain: {chain}");
    eprintln!("[proof] root children: {} (psi_out, dV, psi_in branches)", proof.children.len());
    assert_eq!(proof.children.len(), 3, "vertex has three operand branches");
    // The chain now covers ALL branches (no silent drop): the dV branch is present.
    assert!(chain.contains("diag ="), "because-chain must include the dV branch, not just psi_out");
}

// ---- Probe 4: cache behavior under a realistic shared-subsolve workload ----
#[test]
fn probe_cache_hit_rate() {
    let mut b = CpuBackend::new();
    // Mesh of 6 k-points; 3 distinct Hamiltonians shared across them (an orbit-like
    // sharing). Solve each point; repeated Hamiltonians should hit cache.
    let labels = ["Ha", "Hb", "Hc"];
    let data = [HSYM, [1.0, 0.2, 0.0, 0.2, 0.0, 0.3, 0.0, 0.3, 0.5], [0.5, 0.0, 0.1, 0.0, 0.7, 0.0, 0.1, 0.0, 0.9]];
    let mesh = [0usize, 1, 2, 0, 1, 2]; // 6 points, each H appears twice
    for &m in &mesh {
        let h = b.dense(labels[m], 3, 3, &data[m]).unwrap();
        let _ = b.eig_state(&h, 0).unwrap();
    }
    let solves = b.kernel_calls("eig_state");
    let hits = b.cache_hits();
    eprintln!("[cache] 6 mesh points, 3 distinct H: eig_state ran {solves}, cache_hits {hits}");
    assert_eq!(solves, 3, "only distinct Hamiltonians solve");
}

// ---- Probe 5: mini end-to-end screening on the REAL backend pipeline ----
#[test]
fn probe_mini_screening() {
    // contrib over 2 features; lambda* ~ 1.10 for Tc=40.
    let t = DfptTheory::new(vec![vec![0.3, 0.6, 0.9], vec![0.1, 0.4, 0.7]], 0.1, 500.0, 40.0, TcModel::AllenDynesMonotone);
    eprintln!("[screen] lambda* = {:.4}", t.lambda_star());

    let mut targets = 0;
    let mut pruned = 0;
    for e in 0..3 {
        for l in 0..3 {
            let material = [e, l];
            // Try to prune with the sound surrogate before solving (partial: fix e only).
            let partial = Assignment(vec![Some(e), None]);
            if t.propagate(&partial).is_some() {
                pruned += 1;
                let lemma = t.explain_conflict(&Assignment::full(&material));
                eprintln!("[screen] {material:?} PRUNED (no solve); lemma core {:?} cert {:?}", lemma.core, lemma.cert);
                continue;
            }
            let (tc, regime) = t.tc_value(&material);
            let hit = tc >= 40.0;
            if hit {
                targets += 1;
            }
            eprintln!("[screen] {material:?} solved: Tc={tc:.1} ({regime:?}) target={hit}");
        }
    }
    eprintln!("[screen] {targets} targets found, {pruned} branches pruned, {} full solves", t.full_solves());
}
