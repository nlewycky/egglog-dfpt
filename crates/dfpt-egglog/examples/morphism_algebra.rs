//! D-D / D9: the morphism algebra as an egglog datatype. Symmetry actions, irrep
//! projections and approximation projections are all morphisms `Obj -> Obj`. Modeling
//! them symbolically lets egglog *saturate the group algebra* and recognize, before
//! any numerics run, when a chain of transforms is redundant:
//!
//!   apply S⁻¹ (apply S x)  ->  x
//!
//! so the backend `apply_symmetry` kernel is **never invoked** for a round-trip. And
//! the trap: the action must carry the projective factor system ω — a nonsymmorphic
//! glide squares to a lattice translation T that *displaces* you, NOT a return to the
//! start, so the naive "the glide is an involution" rewrite silently drops ω.
//!
//! There is deliberately no `Id` element: composed applies are *unfolded* into nested
//! applies and inverses cancel structurally, which keeps `Compose` associativity safe
//! (the earlier divergence came from collapsing an applied chain to bare `x` while a
//! fusion rule was active — not from associativity, which actually canonicalizes).
//!
//! Run: cargo run -p dfpt-egglog --example morphism_algebra

use egglog::EGraph;

const ALGEBRA: &str = r#"
    (datatype Obj (state String))
    (datatype Morphism (Op String) (Compose Morphism Morphism) (Inverse Morphism))
    (constructor apply (Morphism Obj) Obj)
    (birewrite (Compose (Compose a b) c) (Compose a (Compose b c)))
    (rewrite (Inverse (Inverse g)) g)
    (rewrite (Inverse (Compose a b)) (Compose (Inverse b) (Inverse a)))
    (rewrite (apply (Compose g2 g1) x) (apply g2 (apply g1 x)))
    (rewrite (apply (Inverse g) (apply g x)) x)
    (rewrite (apply g (apply (Inverse g) x)) x)
    (let x (state "psi"))
    (let s (Op "S"))
    (run 20)
"#;

fn proves(eg_src: &str, claim: &str) -> bool {
    let mut eg = EGraph::default();
    eg.parse_and_run_program(None, eg_src).unwrap();
    eg.parse_and_run_program(None, claim).is_ok()
}

fn main() {
    println!("D9 morphism algebra — symbolic saturation eliminates redundant transforms.\n");

    let round_trip = proves(
        &format!("{ALGEBRA}\n(let chain (apply (Inverse s) (apply s x)))\n(run 20)"),
        "(check (= chain x))",
    );
    println!(
        "  apply S⁻¹ (apply S x) == x          : {}   (round-trip recognized; 0 backend applies)",
        if round_trip { "PROVED" } else { "no" }
    );

    let assoc = proves(
        &format!(
            "{ALGEBRA}\n(let l (apply (Compose (Compose (Op \"A\") (Op \"B\")) (Op \"C\")) x))\n\
             (let r (apply (Compose (Op \"A\") (Compose (Op \"B\") (Op \"C\"))) x))\n(run 20)"
        ),
        "(check (= l r))",
    );
    println!(
        "  (A·B)·C applied == A·(B·C) applied  : {}   (Compose associativity, safe — no Id)",
        if assoc { "PROVED" } else { "no" }
    );

    println!("\nThe factor-system trap (nonsymmorphic glide, plan §7):");
    let correct = r#"
        (datatype Obj (state String))
        (datatype Morphism (G) (T) (Compose Morphism Morphism))
        (constructor apply (Morphism Obj) Obj)
        (rewrite (apply (Compose g2 g1) x) (apply g2 (apply g1 x)))
        (rewrite (Compose (G) (G)) (T))
        (let x (state "psi"))
        (let g2x (apply (Compose (G) (G)) x))
        (run 20)
    "#;
    let keeps_factor = proves(correct, "(check (= g2x (apply (T) x)))");
    let wrongly_trivial = proves(correct, "(check (= g2x x))");
    println!(
        "  CORRECT: glide² == apply T x        : {}   == x (return to start) : {}",
        if keeps_factor { "yes" } else { "no" },
        if wrongly_trivial { "yes" } else { "NO (ω kept: T displaces)" }
    );

    let naive = r#"
        (datatype Obj (state String))
        (datatype Morphism (G) (T) (Compose Morphism Morphism))
        (constructor apply (Morphism Obj) Obj)
        (rewrite (apply (Compose g2 g1) x) (apply g2 (apply g1 x)))
        (rewrite (Compose (G) (G)) (T))
        (rewrite (apply (G) (apply (G) x)) x)
        (let x (state "psi"))
        (let g2x (apply (Compose (G) (G)) x))
        (run 20)
    "#;
    let naive_trivial = proves(naive, "(check (= g2x x))");
    println!(
        "  NAIVE  : glide² == x (return)       : {}   <- drops ω (\"glide is an involution\")",
        if naive_trivial { "yes (WRONG)" } else { "no" }
    );
}
