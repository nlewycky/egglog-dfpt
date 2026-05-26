//! D-E E1: multi-dimensional quality, the directed `can_serve` partial order, the
//! cutoff projection morphism, and the phantom-quality guard.

use dfpt_backend::{
    can_serve, load_quality_cache, save_quality_cache, Backend, CpuBackend, Quality, QualityCache,
    Serve, ServeOutcome,
};

// Plane-wave field at energy cutoff `c`: coefficients 1/(i+1) for i in [0, c), zero
// above (a cutoff-c calculation only populates c plane waves). `n` is the fixed max
// basis size; projecting cutoff c -> c' zeros [c', n), exactly reproducing a fresh
// cutoff-c' field (the toy's exact-projection assumption).
fn field(b: &mut CpuBackend, cutoff: u32, n: usize) -> dfpt_backend::Handle {
    let data: Vec<f64> = (0..n).map(|i| if (i as u32) < cutoff { 1.0 / (i as f64 + 1.0) } else { 0.0 }).collect();
    b.dense(&format!("field_c{cutoff}"), n, 1, &data).unwrap()
}

#[test]
fn quality_order_is_partial_not_total() {
    let a = Quality::new(80, 4, 6); // finer cutoff, coarser k-mesh
    let b = Quality::new(60, 8, 6); // coarser cutoff, finer k-mesh
    // Incomparable: neither <= the other.
    assert_eq!(a.partial_cmp(&b), None);
    assert_eq!(b.partial_cmp(&a), None);
    // The meet (60,4,6) is below both; the join (80,8,6) is above both.
    let meet = Quality::new(60, 4, 6);
    let join = Quality::new(80, 8, 6);
    assert!(meet < a && meet < b);
    assert!(join > a && join > b);
}

#[test]
fn can_serve_is_directed_per_knob() {
    let req = Quality::new(60, 4, 6);
    // tighter tol + finer kmesh + equal cutoff -> direct reuse.
    assert_eq!(can_serve(req, Quality::new(60, 8, 7)), Serve::Direct);
    // higher cutoff (others adequate) -> must project down to the requested cutoff.
    assert_eq!(can_serve(req, Quality::new(80, 4, 6)), Serve::Project { to_cutoff: 60 });
    // deficient on ANY knob -> cannot serve.
    assert_eq!(can_serve(req, Quality::new(80, 2, 6)), Serve::No); // coarser k-mesh
    assert_eq!(can_serve(req, Quality::new(40, 8, 9)), Serve::No); // lower cutoff
    assert_eq!(can_serve(req, Quality::new(60, 4, 5)), Serve::No); // looser tol
}

#[test]
fn projection_morphism_reproduces_a_fresh_low_cutoff_solve() {
    let mut b = CpuBackend::new();
    let n = 100;
    let hi = field(&mut b, 80, n); // cutoff-80 field
    let projected = b.project_cutoff(&hi, 60).unwrap(); // P_60 · field_80
    let fresh = field(&mut b, 60, n); // a genuine cutoff-60 solve
    // The projection equals the fresh low-cutoff field (norms agree exactly), and is
    // a DISTINCT handle from the cutoff-80 source (a real op, not an alias).
    let pn = b.value_of(&projected).norm;
    let fn_ = b.value_of(&fresh).norm;
    assert!((pn - fn_).abs() < 1e-12, "projected norm {pn} != fresh cutoff-60 norm {fn_}");
    assert_ne!(projected.id, hi.id);
    assert!(b.value_of(&projected).norm < b.value_of(&hi).norm, "projection must drop high-G weight");
}

#[test]
fn cache_reuses_directly_and_via_projection() {
    let mut b = CpuBackend::new();
    let mut cache = QualityCache::new();
    let sem = 0xDF; // a semantic id (what is computed)
    let n = 100;

    // First demand at (cutoff 80, kmesh 8, tol 6): a fresh solve.
    let (h80, o1) = cache
        .demand(&mut b, sem, Quality::new(80, 8, 6), |bk, q| Ok(field(bk, q.cutoff, n)))
        .unwrap();
    assert_eq!(o1, ServeOutcome::Solved);

    // Re-demand the SAME quality: direct reuse, no new solve.
    let (h80b, o2) = cache
        .demand(&mut b, sem, Quality::new(80, 8, 6), |_, _| panic!("must not solve"))
        .unwrap();
    assert_eq!(o2, ServeOutcome::Reused);
    assert_eq!(h80.id, h80b.id);

    // Demand a lower cutoff (others within budget): served by PROJECTING the 80 row.
    let (hp, o3) = cache
        .demand(&mut b, sem, Quality::new(60, 8, 6), |_, _| panic!("must not solve; project"))
        .unwrap();
    assert_eq!(o3, ServeOutcome::Projected);
    // It equals a fresh cutoff-60 field.
    let fresh60 = field(&mut b, 60, n);
    assert!((b.value_of(&hp).norm - b.value_of(&fresh60).norm).abs() < 1e-12);
}

#[test]
fn phantom_quality_guard_forces_exactly_one_solve_for_the_join() {
    let mut b = CpuBackend::new();
    let mut cache = QualityCache::new();
    let sem = 42;
    let n = 100;
    let mut solves = 0;

    // Cache two INCOMPARABLE results: A finer on cutoff, B finer on k-mesh.
    let a = Quality::new(80, 4, 6);
    let bq = Quality::new(60, 8, 6);
    for q in [a, bq] {
        let (_, o) = cache.demand(&mut b, sem, q, |bk, q| { solves += 1; Ok(field(bk, q.cutoff, n)) }).unwrap();
        assert_eq!(o, ServeOutcome::Solved);
    }
    assert_eq!(solves, 2);

    // The MEET (60,4,6) is below both -> servable without a solve (B serves directly,
    // A via projection): no phantom needed, and no new solve.
    let (_, om) = cache.demand(&mut b, sem, Quality::new(60, 4, 6), |_, _| { solves += 1; panic!("meet must reuse") }).unwrap();
    assert!(matches!(om, ServeOutcome::Reused | ServeOutcome::Projected));
    assert_eq!(solves, 2, "the meet must not trigger a solve");

    // The JOIN (80,8,6) is above both -> NEITHER row can serve (A lacks k-mesh, B lacks
    // cutoff). The phantom-quality guard forbids merging them; exactly ONE fresh solve.
    let (_, oj) = cache.demand(&mut b, sem, Quality::new(80, 8, 6), |bk, q| { solves += 1; Ok(field(bk, q.cutoff, n)) }).unwrap();
    assert_eq!(oj, ServeOutcome::Solved);
    assert_eq!(solves, 3, "the join must raise exactly one new solve, not reuse a phantom");
}

#[test]
fn cache_persists_across_sessions() {
    let path = std::env::temp_dir().join(format!("dfpt_qcache_{}.bin", std::process::id()));
    let sem = 7;
    let n = 100;
    let q = Quality::new(80, 8, 6);

    // Session 1: solve once, remember the value, persist the cache to disk.
    let (id1, norm1) = {
        let mut b = CpuBackend::new();
        let mut cache = QualityCache::new();
        let (h, o) = cache.demand(&mut b, sem, q, |bk, q| Ok(field(bk, q.cutoff, n))).unwrap();
        assert_eq!(o, ServeOutcome::Solved);
        save_quality_cache(&cache, &b, &path).unwrap();
        (h.id, b.value_of(&h).norm)
    };

    // Session 2: a COLD backend. Reload the cache, then re-demand the same physics —
    // it must be served from cache (no solve), with the same handle id and value.
    let mut b2 = CpuBackend::new();
    let mut cache2 = load_quality_cache(&mut b2, &path).unwrap();
    let (h2, o2) = cache2
        .demand(&mut b2, sem, q, |_, _| panic!("cross-session reuse must not recompute"))
        .unwrap();
    assert_eq!(o2, ServeOutcome::Reused);
    assert_eq!(h2.id, id1, "re-injected under the original content id");
    assert!((b2.value_of(&h2).norm - norm1).abs() < 1e-12, "persisted value must round-trip exactly");

    // A coarser-cutoff demand is now served by PROJECTING the reloaded high-cutoff row
    // — cross-session reuse extends to the projection morphism, still no fresh solve.
    let (_, o3) = cache2
        .demand(&mut b2, sem, Quality::new(60, 8, 6), |_, _| panic!("must project, not solve"))
        .unwrap();
    assert_eq!(o3, ServeOutcome::Projected);

    std::fs::remove_file(&path).ok();
}

#[test]
fn eviction_preserves_expensive_solves_drops_cheap_ops() {
    let mut b = CpuBackend::new();
    let a = b.dense("A", 2, 2, &[2.0, 0.0, 0.0, 3.0]).unwrap(); // leaf (input)
    let i = b.dense("I", 2, 2, &[1.0, 0.0, 0.0, 1.0]).unwrap(); // leaf (input)
    let _prod = b.matmul(&a, &i).unwrap(); // cheap derived op
    let (_eig, _) = b.eig_state(&a, 0).unwrap(); // expensive base solve
    assert_eq!(b.kernel_calls("matmul"), 1);
    assert_eq!(b.kernel_calls("eig_state"), 1);
    assert_eq!(b.kernel_calls("dense"), 2);

    let evicted = b.evict_recomputable();
    assert!(evicted >= 1, "the cheap matmul should be evicted");

    // Re-derive everything. The cheap matmul recomputes (miss); the expensive eig_state
    // and the input leaves are preserved (hits) — the policy keeps the costly work.
    let _ = b.matmul(&a, &i).unwrap();
    let _ = b.eig_state(&a, 0).unwrap();
    let _ = b.dense("A", 2, 2, &[2.0, 0.0, 0.0, 3.0]).unwrap();
    assert_eq!(b.kernel_calls("matmul"), 2, "evicted cheap op was recomputed");
    assert_eq!(b.kernel_calls("eig_state"), 1, "expensive solve preserved across eviction");
    assert_eq!(b.kernel_calls("dense"), 2, "input leaves preserved across eviction");
}
