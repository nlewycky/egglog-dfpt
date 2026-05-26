//! Phase 4 (state-level): the plane-wave Seitz action reconstructs symmetry
//! partners by the group action (D4), with the G-dependent fractional-translation
//! phase that distinguishes a glide from a plain mirror. The decisive check is on
//! a **nonsymmorphic** toy (tau != 0): a partner built with the correct phase is an
//! eigenstate of H(k'); built with the phase dropped (tau = 0) it is not — even
//! though it stays normalized. A symmorphic test would pass either way.

use dfpt_backend::{Backend, CpuBackend, Handle};
use std::f64::consts::PI;

/// Glide-symmetric 1D Bloch Hamiltonian on a plane-wave grid m = -nmax..+nmax.
/// H(k)_{m,m'} = (k + 2*pi*m)^2/2 delta + V_{m-m'}, with a potential obeying the
/// glide condition V_d = (-1)^d V_{-d} for {mirror | tau=1/2}: even-g real
/// (V_{+-2} = A/2), odd-g imaginary (V_{+1} = -iB/2, V_{-1} = +iB/2). By
/// construction U(k) H(k) U(k)^H = H(-k) where U is the Seitz action below.
fn glide_h(b: &mut CpuBackend, label: &str, k: f64, nmax: i64, a: f64, bb: f64) -> Handle {
    let n = (2 * nmax + 1) as usize;
    let two_pi = 2.0 * PI;
    let mut re = vec![0.0f64; n * n];
    let mut im = vec![0.0f64; n * n];
    for i in 0..n {
        for ip in 0..n {
            let m = i as i64 - nmax;
            let mp = ip as i64 - nmax;
            let d = m - mp;
            let idx = i * n + ip;
            match d {
                0 => {
                    let g = k + two_pi * (m as f64);
                    re[idx] = 0.5 * g * g;
                }
                1 => im[idx] = -bb / 2.0,
                -1 => im[idx] = bb / 2.0,
                2 | -2 => re[idx] = a / 2.0,
                _ => {}
            }
        }
    }
    b.dense_complex(label, n, n, &re, &im).unwrap()
}

/// ||H psi - lambda psi||, the eigenstate residual (gauge-invariant).
fn eig_residual(b: &mut CpuBackend, h: &Handle, psi: &Handle, lambda: f64) -> f64 {
    let hpsi = b.matmul(h, psi).unwrap();
    let resid = b.axpy((-lambda, 0.0), psi, &hpsi).unwrap();
    b.value_of(&resid).norm
}

/// |<x|y>| via the e-ph vertex with dV = I (a plain inner product magnitude).
fn overlap(b: &mut CpuBackend, x: &Handle, y: &Handle, eye: &Handle) -> f64 {
    let g = b.eph_vertex(x, eye, y).unwrap();
    b.value_of(&g).norm
}

/// |<out|dV|in>|^2 — a single e-ph scattering weight (Phase 6).
fn vmag2(b: &mut CpuBackend, out: &Handle, dv: &Handle, inp: &Handle) -> f64 {
    let g = b.eph_vertex(out, dv, inp).unwrap();
    let v = b.value_of(&g).norm;
    v * v
}

#[test]
fn nonsymmorphic_partner_needs_fractional_translation_phase() {
    let mut b = CpuBackend::new();
    let (nmax, a, bb) = (3i64, 1.0, 2.0);
    let (k, kp) = (0.7, -0.7); // mirror: k' = -k

    let hk = glide_h(&mut b, "Hk", k, nmax, a, bb);
    let (psi, rep) = b.eig_state(&hk, 0).unwrap();
    let lambda = rep.value;
    assert!(rep.bound < 1e-9, "eig_state must return a true eigenstate, residual {}", rep.bound);

    let hkp = glide_h(&mut b, "Hkp", kp, nmax, a, bb);

    // Correct Seitz action (tau = 1/2): partner is an eigenstate of H(k').
    let partner = b.apply_symmetry(&psi, -1, 0.5, k, false, 0).unwrap();
    let r_ok = eig_residual(&mut b, &hkp, &partner, lambda);
    assert!(r_ok < 1e-9, "group-action partner must be an eigenstate of H(k'), residual {r_ok}");

    // Norm is preserved either way (the symptom that does NOT catch the bug).
    let n_psi = b.value_of(&psi).norm;
    assert!((b.value_of(&partner).norm - n_psi).abs() < 1e-12, "Seitz action must be unitary");

    // Dropped fractional-translation phase (tau = 0, the symmorphic mistake): still
    // normalized, but no longer an eigenstate — the nonsymmorphic phase guard.
    let wrong = b.apply_symmetry(&psi, -1, 0.0, k, false, 0).unwrap();
    assert!((b.value_of(&wrong).norm - n_psi).abs() < 1e-12, "still normalized");
    let r_bad = eig_residual(&mut b, &hkp, &wrong, lambda);
    assert!(
        r_bad > 1e-2,
        "dropping the e^(-iG.tau) phase must break the eigenstate property (got {r_bad}); \
         correct phase gave {r_ok}"
    );
}

#[test]
fn seitz_round_trip_is_a_global_phase() {
    // Applying the symmetry to k then back from -k maps the nondegenerate ground
    // state of H(k) to an eigenstate of H(k) at the same eigenvalue — so it returns
    // the original coefficients up to a single global phase. The round-trip overlap
    // therefore has magnitude ||psi||^2 (the D9 algebra apply(S^-1)(apply S x) ~ x).
    let mut b = CpuBackend::new();
    let (nmax, k) = (3i64, 0.4);
    let hk = glide_h(&mut b, "Hk2", k, nmax, 1.0, 1.5);
    let (psi, _) = b.eig_state(&hk, 0).unwrap();

    // First glide: k -> -k. Second glide: -k -> k (apply with the partner's k).
    let p1 = b.apply_symmetry(&psi, -1, 0.5, k, false, 0).unwrap();
    let p2 = b.apply_symmetry(&p1, -1, 0.5, -k, false, 0).unwrap();

    // overlap = <psi|p2> via the e-ph vertex with dV = I; |overlap| == ||psi||^2
    // iff p2 = (global phase) psi.
    let eye = b.identity((2 * nmax + 1) as usize).unwrap();
    let g = b.eph_vertex(&psi, &eye, &p2).unwrap();
    let ov = b.value_of(&g).norm;
    let nn = b.value_of(&psi).norm;
    assert!((ov - nn * nn).abs() < 1e-9, "glide^2 must be a global phase; |<psi|p2>|={ov}");
}

#[test]
fn time_reversal_maps_state_to_minus_k() {
    // Time reversal Theta = (complex conjugation) . (G -> -G), with no spatial
    // translation: c'(-G) = conj(c(G)), landing at -k. For a real potential H is
    // TR-invariant, so Theta psi_k is an eigenstate of H(-k) at the same energy.
    let mut b = CpuBackend::new();
    let (nmax, k) = (3i64, 0.6);
    let hk = glide_h(&mut b, "Hk_tr", k, nmax, 1.0, 1.5);
    let (psi, rep) = b.eig_state(&hk, 0).unwrap();
    let lambda = rep.value;

    // s = -1 realizes G -> -G; tau = 0 (pure TR, no fractional translation); tr = 1.
    let theta_psi = b.apply_symmetry(&psi, -1, 0.0, k, true, 0).unwrap();

    let hmk = glide_h(&mut b, "Hmk_tr", -k, nmax, 1.0, 1.5);
    let r = eig_residual(&mut b, &hmk, &theta_psi, lambda);
    assert!(r < 1e-9, "time-reversed state must be an eigenstate of H(-k), residual {r}");

    // Recovery: Theta psi_k matches the directly-solved psi(-k) up to a phase.
    let (psi_mk, _) = b.eig_state(&hmk, 0).unwrap();
    let eye = b.identity((2 * nmax + 1) as usize).unwrap();
    let ov = overlap(&mut b, &psi_mk, &theta_psi, &eye);
    assert!((ov - 1.0).abs() < 1e-7, "TR must recover psi(-k) up to phase, |overlap|={ov}");

    // Theta^2 = +1 for spinless TR: applying it again returns exactly to psi_k.
    // (The Kramers case Theta^2 = -1 needs spin-1/2 spinors; deferred.)
    let theta2 = b.apply_symmetry(&theta_psi, -1, 0.0, -k, true, 0).unwrap();
    let diff = b.axpy((-1.0, 0.0), &psi, &theta2).unwrap();
    assert!(b.value_of(&diff).norm < 1e-9, "spinless Theta^2 must be the identity");
}

#[test]
fn degenerate_multiplet_is_a_representation_space_not_independent_bands() {
    // A 2-fold degenerate multiplet (eigenvalue 1, bands 0 & 1) plus a separate band
    // (eigenvalue 3). S commutes with H (a little-group operation) and acts within
    // the doublet as a 2x2 rotation D(S) that MIXES the two bands. The bug this
    // guards against: treating the multiplet as independent bands (band a -> band a')
    // instead of one representation space transforming by D(S).
    let mut b = CpuBackend::new();
    let n = 3usize;
    // H = diag(1, 1, 3): bands 0,1 degenerate at lambda = 1.
    let h = b.dense("Hdeg", n, n, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0]).unwrap();
    // S = blockdiag(rotation(pi/4), -1): unitary, commutes with H, mixes the doublet.
    let c = std::f64::consts::FRAC_1_SQRT_2;
    let s = b.dense("Sdeg", n, n, &[c, -c, 0.0, c, c, 0.0, 0.0, 0.0, -1.0]).unwrap();

    let (psi_a, rep) = b.eig_state(&h, 0).unwrap();
    let (psi_b, _) = b.eig_state(&h, 1).unwrap();
    let lambda = rep.value;
    assert!((lambda - 1.0).abs() < 1e-12, "degenerate eigenvalue should be 1");

    let eye = b.identity(n).unwrap();
    // Sanity: the solver returns an orthonormal basis of the doublet.
    assert!(overlap(&mut b, &psi_a, &psi_b, &eye) < 1e-9, "doublet basis must be orthonormal");

    let s_psi_a = b.matmul(&s, &psi_a).unwrap();

    // (correct) Representation-space view: S psi_a stays in the doublet — still an
    // eigenstate of H at the degenerate eigenvalue.
    let resid = eig_residual(&mut b, &h, &s_psi_a, lambda);
    assert!(resid < 1e-9, "S psi_a must remain in the degenerate eigenspace, residual {resid}");

    // Total weight in the 2D doublet basis is 1: S psi_a lies entirely inside the
    // representation space (no leakage onto the separate band).
    let oa = overlap(&mut b, &psi_a, &s_psi_a, &eye);
    let ob = overlap(&mut b, &psi_b, &s_psi_a, &eye);
    assert!(
        (oa * oa + ob * ob - 1.0).abs() < 1e-9,
        "S psi_a must lie entirely in the doublet (oa^2+ob^2={})",
        oa * oa + ob * ob
    );

    // (the bug) Band-by-band would expect S psi_a ~ a single band (oa ~ 1). Instead
    // it is a genuine mixture: D(S) is off-diagonal on the multiplet.
    assert!(
        oa < 0.99 && ob > 0.01,
        "S must MIX the degenerate bands (oa={oa}, ob={ob}), not map band->band"
    );

    // Contrast: a NON-degenerate band maps to itself up to a phase (a single ray),
    // which is exactly why band-by-band reasoning is tempting — and wrong for the
    // multiplet.
    let (psi_2, _) = b.eig_state(&h, 2).unwrap();
    let s_psi_2 = b.matmul(&s, &psi_2).unwrap();
    let o2 = overlap(&mut b, &psi_2, &s_psi_2, &eye);
    assert!((o2 - 1.0).abs() < 1e-9, "non-degenerate band stays a single ray under S (o2={o2})");
}

// ----- D3: thread the Phase-4 degeneracy / time-reversal facts through Phase-5/6 -----

#[test]
fn degenerate_multiplet_eph_weight_is_the_basis_invariant_trace() {
    // D3 (degeneracy → Phase-6 vertex): the e-ph scattering weight from a degenerate
    // multiplet is the TRACE over the multiplet, T = Σ_{a,b} |<ψ_a|dV|ψ_b>|². The
    // solver's choice of degenerate basis is a gauge (any D(S) rotation is as valid),
    // so a physical weight MUST be invariant under it — and T is (it is ‖P dV P‖²_F).
    // The band-DIAGONAL sum Σ_a |<ψ_a|dV|ψ_a>|² is NOT invariant, so band-by-band e-ph
    // reasoning on a multiplet is unphysical. This carries the Phase-4 "multiplet is a
    // representation space" fact into the Phase-6 contraction.
    let mut b = CpuBackend::new();
    let n = 3usize;
    let h = b.dense("Hdeg6", n, n, &[1., 0., 0., 0., 1., 0., 0., 0., 3.]).unwrap();
    // Real (Hermitian, TR-even) perturbation, distinct on the doublet so the diagonal
    // sum is basis-sensitive.
    let dv = b.dense("dV6", n, n, &[3., 0., 0., 0., 1., 0., 0., 0., 0.]).unwrap();
    // The doublet-mixing unitary D(S) = blockdiag(rot(π/4), -1) (commutes with H).
    let c = std::f64::consts::FRAC_1_SQRT_2;
    let s = b.dense("Sdeg6", n, n, &[c, -c, 0., c, c, 0., 0., 0., -1.]).unwrap();

    let (psi_a, _) = b.eig_state(&h, 0).unwrap();
    let (psi_b, _) = b.eig_state(&h, 1).unwrap();
    // A different orthonormal basis of the SAME doublet.
    let phi_a = b.matmul(&s, &psi_a).unwrap();
    let phi_b = b.matmul(&s, &psi_b).unwrap();

    let trace = |b: &mut CpuBackend, a: &Handle, bb: &Handle, dv: &Handle| {
        vmag2(b, a, dv, a) + vmag2(b, a, dv, bb) + vmag2(b, bb, dv, a) + vmag2(b, bb, dv, bb)
    };
    let diag = |b: &mut CpuBackend, a: &Handle, bb: &Handle, dv: &Handle| {
        vmag2(b, a, dv, a) + vmag2(b, bb, dv, bb)
    };

    let t = trace(&mut b, &psi_a, &psi_b, &dv);
    let t_rot = trace(&mut b, &phi_a, &phi_b, &dv);
    assert!((t - t_rot).abs() < 1e-9, "multiplet e-ph trace must be D(S)-invariant: {t} vs {t_rot}");

    let d = diag(&mut b, &psi_a, &psi_b, &dv);
    let d_rot = diag(&mut b, &phi_a, &phi_b, &dv);
    assert!(
        (d - d_rot).abs() > 0.5,
        "band-diagonal e-ph sum is basis-DEPENDENT (the bug it guards): {d} vs {d_rot}"
    );
}

#[test]
fn time_reversal_folds_the_ibz_weighted_reduction() {
    // D3 (TR → Phase-5 reduction): for a TR-symmetric H, the star of k contains -k. The
    // TR image Θψ_k (apply_symmetry) supplies the -k contribution with NO second solve,
    // and the intraband vertex is TR-even (|g_{-k}| = |g_k|). A weighted IBZ sum (rep k,
    // weight 2) then equals the full {k, -k} sum — the Phase-4 TR fact threaded into the
    // weighted reduction, halving the expensive solves.
    let mut b = CpuBackend::new();
    let (nmax, k) = (3i64, 0.6);
    let n = (2 * nmax + 1) as usize;
    let hk = glide_h(&mut b, "Hk_fold", k, nmax, 1.0, 1.5);
    let (psi_k, _) = b.eig_state(&hk, 0).unwrap();

    // TR-even diagonal perturbation: a function of |m| (even under G -> -G), so the
    // spatial part of Θ leaves it invariant and the intraband vertex is genuinely
    // TR-even. (A G-asymmetric dV would NOT be TR-even — TR relates dV(G) to dV(-G).)
    let mut dvd = vec![0.0; n * n];
    for i in 0..n {
        dvd[i * n + i] = ((i as i64 - nmax).abs() as f64) + 0.5;
    }
    let dv = b.dense("dV_fold", n, n, &dvd).unwrap();

    let gk = b.eph_vertex(&psi_k, &dv, &psi_k).unwrap();

    // The -k vertex from the TR image (no re-solve at -k).
    let theta_psi = b.apply_symmetry(&psi_k, -1, 0.0, k, true, 0).unwrap();
    let g_mk_tr = b.eph_vertex(&theta_psi, &dv, &theta_psi).unwrap();

    // Oracle: actually solve at -k.
    let hmk = glide_h(&mut b, "Hmk_fold", -k, nmax, 1.0, 1.5);
    let (psi_mk, _) = b.eig_state(&hmk, 0).unwrap();
    let g_mk_brute = b.eph_vertex(&psi_mk, &dv, &psi_mk).unwrap();

    let (mk_tr, mk_brute, k_mag) =
        (b.value_of(&g_mk_tr).norm, b.value_of(&g_mk_brute).norm, b.value_of(&gk).norm);
    assert!((mk_tr - mk_brute).abs() < 1e-7, "TR image must give the -k vertex: {mk_tr} vs {mk_brute}");
    assert!((mk_tr - k_mag).abs() < 1e-7, "intraband vertex is TR-even: |g_-k|={mk_tr} == |g_k|={k_mag}");

    // Phase-5: weighted IBZ sum (rep k, weight 2 for the {k,-k} star) == full sum, using
    // the TR image for the -k term.
    let ibz = b.weighted_reduce(&[(2.0, gk)]).unwrap();
    let full = b.weighted_reduce(&[(1.0, gk), (1.0, g_mk_tr)]).unwrap();
    let diff = b.axpy((-1.0, 0.0), &ibz, &full).unwrap();
    assert!(b.value_of(&diff).norm < 1e-7, "TR-folded IBZ sum must equal the full {{k,-k}} sum");
}
