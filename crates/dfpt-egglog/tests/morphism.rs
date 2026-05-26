//! D-D / D9: the symbolic morphism algebra, in egglog itself. Symmetry actions,
//! irrep projections and approximation projections are morphisms `Obj -> Obj`;
//! modeling them as a datatype lets egglog **saturate their algebra symbolically**,
//! leaving only the genuine tensor transforms to the backend. The payoffs:
//!   - `apply S⁻¹ (apply S x)` collapses to `x` — a symmetry round-trip is recognized
//!     algebraically, so the backend apply is *never invoked* (D9 dedup);
//!   - `Compose` is **associative**, so a morphism built `(A·B)·C` is recognized equal
//!     to `A·(B·C)` (and a cost-based extraction can pick the single composed apply).
//! And the trap (plan §7): the action must live on the **central extension** carrying
//! the projective factor system ω. For a nonsymmorphic glide, `G² = T` (a lattice
//! translation that displaces you, NOT a return to the start), so glide² acts as
//! `apply T x ≠ x`; the naive "glide is an involution" rewrite drops ω and is unsound.
//!
//! Design note (no identity element): there is deliberately **no `Id` morphism and no
//! `apply Id x -> x` rewrite**. The earlier divergence was NOT caused by associativity
//! — bisection with the egglog CLI showed associativity actually *canonicalizes* the
//! parenthesizations (dropping it made the e-graph 150× larger). The real culprit is
//! collapsing an applied chain back to the bare object `x` *while a fusion rule is
//! active*: any such collapse makes `x ≡ apply(M, x)`, and fusion then prepends `M`
//! without bound. The fix is to **unfold** composed applies into nested applies
//! (`apply (Compose g2 g1) x -> apply g2 (apply g1 x)`) and cancel structurally
//! (`apply (Inverse g) (apply g x) -> x`) rather than fuse-then-collapse. Unfold +
//! cancel builds no self-application cycle, so `Compose` associativity is safe
//! (saturates at a handful of e-nodes regardless of run count) and the round-trip
//! still reaches bare `x`.
//!
//! Pure egglog (no backend) — this is the symbolic-engine layer doing its job.

use egglog::EGraph;

const ALGEBRA: &str = r#"
(datatype Obj (state String))
(datatype Morphism
  (Op String)
  (Compose Morphism Morphism)
  (Inverse Morphism))
(constructor apply (Morphism Obj) Obj)

; Compose is associative (safe: no identity element is injected anywhere)
(birewrite (Compose (Compose a b) c) (Compose a (Compose b c)))
(rewrite (Inverse (Inverse g)) g)
(rewrite (Inverse (Compose a b)) (Compose (Inverse b) (Inverse a)))

; the morphism action: a composed morphism acts by sequential application (unfold),
; and an inverse adjacent to its morphism cancels structurally (D9)
(rewrite (apply (Compose g2 g1) x) (apply g2 (apply g1 x)))
(rewrite (apply (Inverse g) (apply g x)) x)
(rewrite (apply g (apply (Inverse g) x)) x)
"#;

#[test]
fn round_trip_collapses_to_x() {
    // apply S⁻¹ (apply S x) -> x, recognized purely symbolically (no backend apply).
    // Both the nested form and the pre-composed form `apply (Compose S⁻¹ S) x` reach x.
    let mut eg = EGraph::default();
    eg.parse_and_run_program(None, ALGEBRA).unwrap();
    eg.parse_and_run_program(
        None,
        r#"
        (let x (state "psi"))
        (let s (Op "S"))
        (let chain  (apply (Inverse s) (apply s x)))
        (let chainc (apply (Compose (Inverse s) s) x))
        (run 20)
        (check (= chain x))
        (check (= chainc x))
        "#,
    )
    .expect("apply S⁻¹ (apply S x) must collapse to x");
}

#[test]
fn compose_is_associative() {
    // (A·B)·C and A·(B·C) are recognized equal, and both equal the nested application
    // apply A (apply B (apply C x)). Associativity is safe here (no divergence).
    let mut eg = EGraph::default();
    eg.parse_and_run_program(None, ALGEBRA).unwrap();
    eg.parse_and_run_program(
        None,
        r#"
        (let x (state "psi"))
        (let lassoc (apply (Compose (Compose (Op "A") (Op "B")) (Op "C")) x))
        (let rassoc (apply (Compose (Op "A") (Compose (Op "B") (Op "C"))) x))
        (let nested (apply (Op "A") (apply (Op "B") (apply (Op "C") x))))
        (run 20)
        (check (= lassoc rassoc))
        (check (= lassoc nested))
        "#,
    )
    .expect("(A·B)·C, A·(B·C) and the nested application must all coincide");
}

#[test]
fn nonsymmorphic_factor_system_must_not_be_dropped() {
    // CORRECT: the glide squares to the lattice translation T, which displaces you —
    // glide² acts as `apply T x`, NOT a return to the start. ω is retained.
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
    let mut eg = EGraph::default();
    eg.parse_and_run_program(None, correct).unwrap();
    eg.parse_and_run_program(None, r#"(check (= g2x (apply (T) x)))"#).expect("glide² must act as T");
    assert!(
        eg.parse_and_run_program(None, r#"(check (= g2x x))"#).is_err(),
        "the correct algebra must NOT make glide² return you to the start (T displaces)"
    );

    // THE TRAP: a naive "the glide is an involution" rewrite drops ω and wrongly makes
    // glide² return you to the start.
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
        (check (= g2x x))
    "#;
    let mut eg2 = EGraph::default();
    eg2.parse_and_run_program(None, naive)
        .expect("the naive (unsound) algebra wrongly makes glide² trivial — the dropped-ω trap");
}
