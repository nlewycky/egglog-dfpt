//! D-D D2: 2D-irrep operator reduction under C3v (≅ S3) on 3 sites. The permutation
//! representation decomposes as A1 ⊕ E (E genuinely 2-dimensional). Character-table
//! projectors split a symmetric coupling operator into its irreducible blocks; the
//! doubly-degenerate E mode is one 2D space (Schur), and the response reduces to one
//! representative per irrep — fewer than the full perturbation count.
//!
//! Run: cargo run -p dfpt-backend --example irrep_reduction

use dfpt_backend::{Backend, CpuBackend, Handle};

fn group(b: &mut CpuBackend) -> [Handle; 6] {
    let m = |b: &mut CpuBackend, n: &str, d: [f64; 9]| b.dense(n, 3, 3, &d).unwrap();
    [
        m(b, "E", [1., 0., 0., 0., 1., 0., 0., 0., 1.]),
        m(b, "C3", [0., 0., 1., 1., 0., 0., 0., 1., 0.]),
        m(b, "C3b", [0., 1., 0., 0., 0., 1., 1., 0., 0.]),
        m(b, "s1", [1., 0., 0., 0., 0., 1., 0., 1., 0.]),
        m(b, "s2", [0., 0., 1., 0., 1., 0., 1., 0., 0.]),
        m(b, "s3", [0., 1., 0., 1., 0., 0., 0., 0., 1.]),
    ]
}

fn projector(b: &mut CpuBackend, us: &[Handle; 6], chi: [f64; 6], d: f64) -> Handle {
    let terms: Vec<(f64, Handle)> = (0..6).map(|i| (d / 6.0 * chi[i], us[i])).collect();
    b.weighted_reduce(&terms).unwrap()
}

fn trace(b: &CpuBackend, h: &Handle) -> f64 {
    let (r, c, re, _) = b.read_tensor(h).unwrap();
    (0..r.min(c)).map(|i| re[i * c + i]).sum()
}

fn main() {
    let mut b = CpuBackend::new();
    let g = group(&mut b);

    println!("C3v on 3 sites — character table and decomposition\n");
    println!("        E   2C3   3σv     mult   dim");
    let rows: [(&str, [f64; 6], f64); 3] = [
        ("A1", [1., 1., 1., 1., 1., 1.], 1.0),
        ("A2", [1., 1., 1., -1., -1., -1.], 1.0),
        ("E", [2., -1., -1., 0., 0., 0.], 2.0),
    ];
    for (name, chi, d) in rows {
        let p = projector(&mut b, &g, chi, d);
        let tr = trace(&b, &p);
        let mult = (tr / d).round() as i64;
        println!("  {name:<4}  {:>2}   {:>2}    {:>2}      {mult}      {}", chi[0] as i64, chi[1] as i64, chi[3] as i64, d as i64);
    }
    println!("\n  3-site rep = A1 ⊕ E   (A2 absent)   →   1 + 2 = 3 ✓\n");

    // A C3v-invariant coupling D = 3I + J: eigenvalues 6 (A1) and 3,3 (E, degenerate).
    let ones = b.dense("J", 3, 3, &[1.0; 9]).unwrap();
    let id = b.identity(3).unwrap();
    let d = b.weighted_reduce(&[(3.0, id), (1.0, ones)]).unwrap();
    let evs: Vec<f64> = (0..3).map(|k| b.eig_state(&d, k).unwrap().1.value).collect();
    println!("  G-invariant operator D = 3I + J");
    println!("    eigenvalues: {:.1}, {:.1}, {:.1}   (the E pair is one 2D space, not two bands)", evs[0], evs[1], evs[2]);

    let p_a1 = projector(&mut b, &g, rows[0].1, 1.0);
    let p_e = projector(&mut b, &g, rows[2].1, 2.0);
    let lam = |b: &mut CpuBackend, p: &Handle| {
        let pd = b.matmul(p, &d).unwrap();
        trace(b, &pd) / trace(b, p)
    };
    let (la1, le) = (lam(&mut b, &p_a1), lam(&mut b, &p_e));
    let d_inv_sym = b.weighted_reduce(&[(1.0 / la1, p_a1), (1.0 / le, p_e)]).unwrap();
    let d_inv_brute = b.inverse(&d).unwrap();
    let diff = b.weighted_reduce(&[(1.0, d_inv_sym), (-1.0, d_inv_brute)]).unwrap();
    println!("\n  Reduction: D⁻¹ from 2 irrep eigenvalues (λ_A1={la1:.1}, λ_E={le:.1}) vs 3 site solves");
    println!("    ‖D⁻¹(symmetry-reduced) − D⁻¹(brute force)‖ = {:.2e}", b.value_of(&diff).norm);
    println!("    irreducible solves: 2  <  full perturbations: 3");
}
