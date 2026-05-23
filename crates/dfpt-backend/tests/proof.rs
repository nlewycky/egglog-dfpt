//! Phase 8a: the proof object (D5). The provenance DAG rooted at a `tc` handle,
//! each node carrying its value and certificates, renders to a human "because"
//! chain and an indented tree — one object, two views. It is well-formed: every
//! node links to a real stored value, leaves are real leaf kernels, and the root
//! carries the regime certificate Phase 8b will consume.

use dfpt_backend::{Backend, CpuBackend, ProofNode};

/// tc derivation that lands below the 40 K target: lambda = 0.8 from one e-ph
/// vertex, fed to Allen-Dynes. Returns (backend, tc_handle_id, analytic tc).
fn build_tc(b: &mut CpuBackend) -> (u64, f64) {
    let g = b.scalar(1.0, 0.0).unwrap(); // |g|^2 = 1.0
    let lambda = b.lambda_eph(&[(0.8, g)]).unwrap(); // lambda = 0.8
    let (mu, wlog) = (0.1, 500.0);
    let tc = b.allen_dynes_h(&lambda, mu, wlog).unwrap();

    let lam = 0.8;
    let denom = lam - mu * (1.0 + 0.62 * lam);
    let tc_val = (wlog / 1.2) * (-1.04 * (1.0 + lam) / denom).exp();
    (tc.id(), tc_val)
}

#[test]
fn proof_object_renders_because_chain_and_tree() {
    let mut b = CpuBackend::new();
    let (tc_id, tc_val) = build_tc(&mut b);
    let proof = b.proof_object(tc_id).expect("tc must have a proof object");

    // The human "because" chain (D5's "Tc < 40 because lambda = ..." view).
    let expect_chain = format!(
        "allen_dynes_h = {tc_val:.2} (sound) because weighted_reduce = 0.80 \
         because abs2 = 1.00 because scalar = 1.00"
    );
    assert_eq!(proof.because_chain(), expect_chain);

    // The same object as an indented tree (the machine view).
    let expect_tree = format!(
        "allen_dynes_h = {tc_val:.2} [regime: sound]\n  \
         weighted_reduce = 0.80\n    abs2 = 1.00\n      scalar = 1.00\n"
    );
    assert_eq!(proof.render(), expect_tree);
}

#[test]
fn because_chain_covers_every_branch() {
    // A multi-operand node (the e-ph vertex: psi_out, dV, psi_in) must narrate ALL
    // branches, not silently follow one. Linear sub-chains stay linear.
    let mut b = CpuBackend::new();
    let h = b.dense("H", 3, 3, &[0.0, 1.0, 0.0, 1.0, 0.5, 1.0, 0.0, 1.0, 1.0]).unwrap();
    let (psi, _) = b.eig_state(&h, 0).unwrap();
    let dv = b.dense("dV", 3, 3, &[1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0]).unwrap();
    b.register_named("dV", &dv); // a named input leaf -> shows its label in the chain
    let g = b.eph_vertex(&psi, &dv, &psi).unwrap();

    let chain = b.proof_object(g.id()).unwrap().because_chain();
    // The three operand branches are all present, grouped as "because (... and ...)".
    assert!(chain.starts_with("eph_vertex ="), "{chain}");
    assert!(chain.contains(" because ("), "branch group must be parenthesized: {chain}");
    assert_eq!(chain.matches(", and ").count(), 2, "three operands -> two separators: {chain}");
    assert!(chain.contains("eig_state ="), "the wavefunction branch must appear: {chain}");
    assert!(chain.contains("dV ="), "the potential branch must appear: {chain}");
}

#[test]
fn proof_object_is_well_formed() {
    let mut b = CpuBackend::new();
    let (tc_id, _) = build_tc(&mut b);
    let proof = b.proof_object(tc_id).unwrap();

    let (mut count, mut leaves) = (0usize, 0usize);
    walk(&proof, &mut |n| {
        count += 1;
        assert_eq!(n.value.present, 1, "node {} ({}) must link to a real stored value", n.id, n.op);
        if n.children.is_empty() {
            leaves += 1;
            assert!(
                matches!(n.op.as_str(), "scalar" | "dense" | "dense_complex" | "identity"),
                "a leaf must be a real leaf kernel, not a fabricated one (got `{}`)",
                n.op
            );
        }
    });
    assert_eq!(count, 4, "tc <- lambda(weighted_reduce) <- abs2 <- scalar");
    assert_eq!(leaves, 1, "exactly one leaf (the vertex scalar)");

    // The root carries the certificate Phase 8b consumes (the regime tag).
    assert!(proof.certificate.regime.is_some(), "tc node must carry its regime certificate");
}

#[test]
fn proof_object_absent_for_unknown_handle() {
    let b = CpuBackend::new();
    assert!(b.proof_object(0xdead_beef).is_none(), "no proof object for an unknown id");
}

fn walk(n: &ProofNode, f: &mut impl FnMut(&ProofNode)) {
    f(n);
    for c in &n.children {
        walk(c, f);
    }
}
