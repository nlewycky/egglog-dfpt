//! Content-addressed store + `CpuBackend`.
//!
//! The store realizes D1/D1b: it computes each tensor's identity from provenance
//! (operator symbol + operand ids + representation context + literal bytes),
//! checks the cache, and only invokes a kernel on a miss. It owns the
//! [`ManagedTensor`] guards, so dropping a `CpuBackend` (or a fresh-context
//! re-run discarding its handles) reclaims the arena (the monotone-leak fix).

use crate::ffi::{self, ScalarSummary, SolveReport, SpectralReport};
use crate::proof::{Certificate, ProofNode};
use crate::types::{ArenaOwner, Handle, Kind, Level, ManagedTensor};
use crate::{Backend, BackendError, Result, ScfOpts, TcRegime};
use std::collections::HashMap;
use std::os::raw::{c_int, c_void};
use std::sync::Arc;

struct Entry {
    /// Held for its `Drop` (RAII): keeps the C++ arena tensor live and evicts it
    /// when the entry is dropped. Never read — it owns lifetime, not data. (Per-entry
    /// eviction for a real cache policy is plan-deepening D-E.)
    #[allow(dead_code)]
    guard: Arc<ManagedTensor>,
    kind: Kind,
    level: Level,
}

/// Map a convergence tolerance to a discrete approximation level (D1 layer 3):
/// tighter tol => higher level. A cached result at level `>=` the request is
/// reused. Only sound where convergence is monotone (the toy models are).
fn level_from_tol(tol: f64) -> Level {
    if tol.is_finite() && tol > 0.0 {
        Level((-tol.log10()).round().max(0.0) as u32)
    } else {
        Level(u32::MAX)
    }
}

/// Inverse of [`level_from_tol`]: the tolerance a stored level was converged to
/// (level `n` ↔ `10^-n`). Used only to size the divergence tripwire's slack.
fn tol_of_level(l: Level) -> f64 {
    if l.0 == 0 || l.0 == u32::MAX {
        0.0
    } else {
        10f64.powi(-(l.0 as i32))
    }
}

/// Debug-only write-once tripwire (D1b enforcement #2). When a kernel *recomputes*
/// an id that already holds a cached tensor (a quality upgrade — or, as a bug, a
/// provenance-hash collision), the value must still agree with the cached one to
/// within the *old* achieved tolerance. A larger drift means an impure external
/// function or a hash collision, both of which silently corrupt CSE and the cache.
/// Compares only the cheap scalar summary (Frobenius norm + the (0,0) entry); a
/// no-op in release builds. Skipped when the old level is 0, which for a solve
/// marks a non-converged iterate (no meaningful value to compare against).
fn assert_recompute_consistent(op: &str, old: &ScalarSummary, new: &ScalarSummary, old_tol: f64) {
    if !cfg!(debug_assertions) || old.present != 1 || new.present != 1 {
        return;
    }
    let scale = old.norm.abs().max(1.0);
    let slack = old_tol.max(0.0) * scale * 16.0 + 1e-9;
    let dn = (new.norm - old.norm).abs();
    let dr = (new.real - old.real).abs();
    debug_assert!(
        dn <= slack && dr <= slack,
        "recompute of `{op}` diverged from cache (|Δnorm|={dn}, |Δre|={dr}, slack={slack}): \
         impure kernel or provenance-hash collision (D1b)"
    );
}

/// CPU backend over the C++/Eigen kernels. Holds the per-instance arena (D6:
/// the shared cache is the backend, not the e-graph) and call instrumentation.
pub struct CpuBackend {
    arena: Arc<ArenaOwner>,
    entries: HashMap<u64, Entry>,
    call_counts: HashMap<&'static str, usize>,
    cache_hits: usize,
    /// Representation context bytes (D1 layer 2) folded into every identity.
    repr_ctx: Vec<u8>,
    /// Named leaves (e.g. "chi0") → id, for referencing inputs from egglog.
    named: HashMap<String, u64>,
    /// Last solve report per result id, so D1b predicate facts (converged,
    /// error-bound-below, …) can be queried from the symbolic layer.
    reports: HashMap<u64, SolveReport>,
    /// Spectral reports (Eliashberg eigenvalue inclusion, dyn-stability witness).
    spectral_reports: HashMap<u64, SpectralReport>,
    /// Regime tag per `tc` result id (Phase 7): the D5b clause class it can carry.
    tc_regime: HashMap<u64, TcRegime>,
    /// Provenance per id (D5/§3): the operator symbol and its operand ids — the
    /// forward derivation DAG, retained independently of egglog so the proof-object
    /// walk (Phase 8a) works without the e-graph.
    provenance: HashMap<u64, (&'static str, Vec<u64>)>,
}

impl CpuBackend {
    pub fn new() -> Self {
        let arena = unsafe { ffi::dfpt_arena_new() };
        assert!(!arena.is_null(), "arena allocation failed");
        CpuBackend {
            arena: Arc::new(ArenaOwner(arena)),
            entries: HashMap::new(),
            call_counts: HashMap::new(),
            cache_hits: 0,
            repr_ctx: Vec::new(),
            named: HashMap::new(),
            reports: HashMap::new(),
            spectral_reports: HashMap::new(),
            tc_regime: HashMap::new(),
            provenance: HashMap::new(),
        }
    }

    /// Record a handle's provenance (operator + operand ids). First-writer-wins:
    /// the content hash guarantees the same id always has the same provenance.
    fn record_prov(&mut self, id: u64, op: &'static str, args: &[u64]) {
        self.provenance.entry(id).or_insert_with(|| (op, args.to_vec()));
    }

    /// The proof object (D5) rooted at `id`: the provenance DAG with each node's
    /// value and certificates. `None` if `id` is not in the store.
    pub fn proof_object(&self, id: u64) -> Option<ProofNode> {
        self.entries.contains_key(&id).then(|| self.build_node(id))
    }

    fn build_node(&self, id: u64) -> ProofNode {
        let value = unsafe { ffi::dfpt_value_of(self.raw(), id) };
        let prov = self.provenance.get(&id);
        let op = prov.map(|(o, _)| o.to_string()).unwrap_or_else(|| "input".to_string());
        let args = prov.map(|(_, a)| a.clone()).unwrap_or_default();
        let label = self.named.iter().find(|(_, &v)| v == id).map(|(k, _)| k.clone());

        let mut cert = Certificate::default();
        if let Some(r) = self.reports.get(&id) {
            cert.converged = Some(r.converged());
            cert.error_bound = r.error_bound();
        }
        if let Some(sr) = self.spectral_reports.get(&id) {
            cert.eig_inclusion = sr.inclusion();
        }
        if let Some(reg) = self.tc_regime.get(&id) {
            cert.regime = Some(*reg);
        }

        // Children = operands that are themselves stored handles (no fabricated
        // leaves: an operand id absent from the store is simply not expanded).
        let children = args
            .iter()
            .filter(|a| self.entries.contains_key(a))
            .map(|&a| self.build_node(a))
            .collect();

        ProofNode { id, op, label, value, certificate: cert, children }
    }

    /// Sound monotone inversion of Allen-Dynes (D5b): the critical coupling `λ*`
    /// with `Tc(λ*) = tc_threshold`. Because `Tc(·)` is monotone increasing above
    /// the pole, `Tc < tc_threshold ⟹ λ < λ*` is a *sound* clause in this regime.
    /// Returns `None` if the threshold is unreachable for `λ ∈ (0, 10]`.
    pub fn allen_dynes_lambda_star(
        &self,
        tc_threshold: f64,
        mu_star: f64,
        omega_log: f64,
    ) -> Option<f64> {
        let tc = |lam: f64| -> f64 {
            let denom = lam - mu_star * (1.0 + 0.62 * lam);
            if denom > 0.0 {
                (omega_log / 1.2) * (-1.04 * (1.0 + lam) / denom).exp()
            } else {
                0.0
            }
        };
        let (mut lo, mut hi) = (1e-6_f64, 10.0_f64);
        if tc(hi) < tc_threshold {
            return None;
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if tc(mid) < tc_threshold {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(0.5 * (lo + hi))
    }

    /// Register a named leaf so the symbolic layer can reference an input tensor
    /// (e.g. `chi0`, `H`) by name instead of carrying its data.
    pub fn register_named(&mut self, label: &str, h: &Handle) {
        self.named.insert(label.to_string(), h.id);
    }

    /// Set the representation context (D1 layer 2). Distinct contexts produce
    /// distinct identities — no silent cross-reuse of incompatible physics.
    pub fn with_repr_context(mut self, ctx: &[u8]) -> Self {
        self.repr_ctx = ctx.to_vec();
        self
    }

    fn raw(&self) -> *mut c_void {
        self.arena.0
    }

    /// Read a tensor's full complex data out of the arena (row-major), for disk
    /// persistence (D-E E3). Returns `(rows, cols, re, im)`.
    pub fn read_tensor(&self, h: &Handle) -> Result<(usize, usize, Vec<f64>, Vec<f64>)> {
        let (mut r, mut c) = (0i64, 0i64);
        let st = unsafe { ffi::dfpt_tensor_dims(self.raw(), h.id, &mut r, &mut c) };
        if st != 0 {
            return Err(BackendError::Kernel { op: "tensor_dims", status: st });
        }
        let n = (r * c) as usize;
        let (mut re, mut im) = (vec![0.0; n], vec![0.0; n]);
        let st = unsafe { ffi::dfpt_tensor_read(self.raw(), h.id, re.as_mut_ptr(), im.as_mut_ptr(), n) };
        if st != 0 {
            return Err(BackendError::Kernel { op: "tensor_read", status: st });
        }
        Ok((r as usize, c as usize, re, im))
    }

    /// Inject a tensor under a *known* content id (D-E E3 reload path): write the data
    /// into the arena and register a cache entry, bypassing the kernel and the
    /// provenance-derived id. The id must be the one the tensor was originally
    /// content-addressed under, so a later re-derivation of the same expression is a
    /// cache hit. Idempotent: re-injecting an existing id refreshes its data/level.
    pub fn inject(
        &mut self,
        content_id: u64,
        kind: Kind,
        level: Level,
        rows: usize,
        cols: usize,
        re: &[f64],
        im: &[f64],
    ) -> Handle {
        unsafe {
            ffi::dfpt_make_dense_complex(
                self.raw(),
                content_id,
                rows as i64,
                cols as i64,
                re.as_ptr(),
                im.as_ptr(),
                re.len(),
            );
        }
        let guard = Arc::new(ManagedTensor::new(self.arena.clone(), content_id));
        self.entries.insert(content_id, Entry { guard, kind, level });
        Handle { kind, id: content_id }
    }

    /// D-E E3 eviction policy: drop cache entries that are *cheap to recompute* — pure
    /// derived ops with operands (add, mul, matmul, projections, …) — while preserving
    /// the expensive base solves and the input leaves. Re-deriving an evicted op is a
    /// cache miss that recomputes it; the preserved solves stay cache hits. This keeps
    /// the arena bounded without throwing away the costly work (§7 risk). Returns the
    /// number of entries evicted. Sound because the evicted ops are pure functions of
    /// their (retained or re-derivable) operands.
    pub fn evict_recomputable(&mut self) -> usize {
        const EXPENSIVE: &[&str] = &["scf_linear", "sternheimer", "eliashberg_max_eig", "eig_state"];
        let victims: Vec<u64> = self
            .entries
            .keys()
            .copied()
            .filter(|id| match self.provenance.get(id) {
                // Leaf (input data) or injected (no provenance): not recomputable -> keep.
                None => false,
                Some((op, operands)) => !operands.is_empty() && !EXPENSIVE.contains(op),
            })
            .collect();
        for id in &victims {
            self.entries.remove(id);
        }
        victims.len()
    }

    /// Snapshot a cached value before a recompute overwrites it, so the divergence
    /// tripwire can compare. Only meaningful when the existing entry is a real
    /// (level > 0) result; a level-0 entry is either a pure leaf (never recomputed)
    /// or a non-converged solve iterate (nothing sound to compare against).
    fn recompute_guard(&self, id: u64) -> Option<(Level, ScalarSummary)> {
        self.entries
            .get(&id)
            .filter(|e| e.level.0 > 0)
            .map(|e| (e.level, unsafe { ffi::dfpt_value_of(self.raw(), id) }))
    }

    fn content_id(&self, op: &str, operands: &[u64], extra: &[u8]) -> u64 {
        let mut h = blake3::Hasher::new();
        h.update(op.as_bytes());
        h.update(&[0xff]);
        for o in operands {
            h.update(&o.to_le_bytes());
        }
        h.update(&[0xfe]);
        h.update(&self.repr_ctx);
        h.update(&[0xfd]);
        h.update(extra);
        let bytes = h.finalize();
        u64::from_le_bytes(bytes.as_bytes()[..8].try_into().unwrap())
    }

    /// Core memoization path. Computes the identity, serves a cached result at
    /// `>=` quality, otherwise runs `kernel` (which writes the tensor under the
    /// returned id) and records the guard.
    fn intern<F>(
        &mut self,
        op: &'static str,
        kind: Kind,
        operands: &[u64],
        level: Level,
        extra: &[u8],
        kernel: F,
    ) -> Result<Handle>
    where
        F: FnOnce(*mut c_void, u64) -> i32,
    {
        let id = self.content_id(op, operands, extra);
        self.record_prov(id, op, operands);

        if let Some(e) = self.entries.get(&id) {
            if e.level >= level {
                self.cache_hits += 1;
                return Ok(Handle { kind: e.kind, id });
            }
        }

        // Cache miss (or quality upgrade): run the kernel.
        let pre = self.recompute_guard(id);
        *self.call_counts.entry(op).or_insert(0) += 1;
        let status = kernel(self.raw(), id);
        if status != 0 {
            return Err(BackendError::Kernel { op, status });
        }
        if let Some((lvl, old)) = pre {
            let new = unsafe { ffi::dfpt_value_of(self.raw(), id) };
            assert_recompute_consistent(op, &old, &new, tol_of_level(lvl));
        }

        // Upgrade in place (reuse the existing guard so refcounts stay correct).
        if let Some(e) = self.entries.get_mut(&id) {
            e.level = level;
            return Ok(Handle { kind: e.kind, id });
        }

        let guard = Arc::new(ManagedTensor::new(self.arena.clone(), id));
        self.entries.insert(
            id,
            Entry {
                guard,
                kind,
                level,
            },
        );
        Ok(Handle { kind, id })
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for CpuBackend {
    fn scalar(&mut self, re: f64, im: f64) -> Result<Handle> {
        let mut extra = Vec::with_capacity(16);
        extra.extend_from_slice(&re.to_bits().to_le_bytes());
        extra.extend_from_slice(&im.to_bits().to_le_bytes());
        self.intern("scalar", Kind::Scalar, &[], Level::default(), &extra, |a, id| {
            unsafe { ffi::dfpt_make_scalar(a, id, re, im) };
            0
        })
    }

    fn dense(&mut self, label: &str, rows: usize, cols: usize, data: &[f64]) -> Result<Handle> {
        assert_eq!(data.len(), rows * cols, "data length must equal rows*cols");
        let (r, c) = (rows as i64, cols as i64);
        let ptr = data.as_ptr();
        let n = data.len();
        self.intern(
            "dense",
            Kind::Matrix,
            &[],
            Level::default(),
            label.as_bytes(),
            move |a, id| {
                unsafe { ffi::dfpt_make_dense(a, id, r, c, ptr, n) };
                0
            },
        )
    }

    fn dense_complex(
        &mut self,
        label: &str,
        rows: usize,
        cols: usize,
        re: &[f64],
        im: &[f64],
    ) -> Result<Handle> {
        assert_eq!(re.len(), rows * cols, "re length must equal rows*cols");
        assert_eq!(im.len(), rows * cols, "im length must equal rows*cols");
        let (r, c) = (rows as i64, cols as i64);
        let (rep, imp, n) = (re.as_ptr(), im.as_ptr(), re.len());
        self.intern(
            "dense_complex",
            Kind::Matrix,
            &[],
            Level::default(),
            label.as_bytes(),
            move |a, id| {
                unsafe { ffi::dfpt_make_dense_complex(a, id, r, c, rep, imp, n) };
                0
            },
        )
    }

    fn identity(&mut self, n: usize) -> Result<Handle> {
        let nn = n as i64;
        self.intern(
            "identity",
            Kind::Matrix,
            &[],
            Level::default(),
            &nn.to_le_bytes(),
            move |a, id| unsafe { ffi::dfpt_identity(a, id, nn) },
        )
    }

    fn add(&mut self, a: &Handle, b: &Handle) -> Result<Handle> {
        let (x, y) = (a.id, b.id);
        self.intern("add", a.kind, &[x, y], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_add(ar, id, x, y)
        })
    }

    fn mul(&mut self, a: &Handle, b: &Handle) -> Result<Handle> {
        let (x, y) = (a.id, b.id);
        self.intern("mul", a.kind, &[x, y], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_mul(ar, id, x, y)
        })
    }

    fn matmul(&mut self, a: &Handle, b: &Handle) -> Result<Handle> {
        let (x, y) = (a.id, b.id);
        self.intern("matmul", Kind::Matrix, &[x, y], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_matmul(ar, id, x, y)
        })
    }

    fn lu_solve(&mut self, a: &Handle, b: &Handle) -> Result<Handle> {
        let (x, y) = (a.id, b.id);
        self.intern("lu_solve", b.kind, &[x, y], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_lu_solve(ar, id, x, y)
        })
    }

    fn inverse(&mut self, a: &Handle) -> Result<Handle> {
        let x = a.id;
        self.intern("inverse", Kind::Matrix, &[x], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_inverse(ar, id, x)
        })
    }

    fn axpy(&mut self, alpha: (f64, f64), x: &Handle, y: &Handle) -> Result<Handle> {
        let (xi, yi) = (x.id, y.id);
        let mut extra = Vec::with_capacity(16);
        extra.extend_from_slice(&alpha.0.to_bits().to_le_bytes());
        extra.extend_from_slice(&alpha.1.to_bits().to_le_bytes());
        self.intern("axpy", x.kind, &[xi, yi], Level::default(), &extra, move |ar, id| unsafe {
            ffi::dfpt_axpy(ar, id, alpha.0, alpha.1, xi, yi)
        })
    }

    fn solve_linear_scf(
        &mut self,
        response: &Handle,
        kernel: &Handle,
        v_ext: &Handle,
        opts: ScfOpts,
    ) -> Result<(Handle, SolveReport)> {
        // Identity excludes mix/max_iter (execution config); tol -> level (D1).
        let operands = [response.id, kernel.id, v_ext.id];
        let id = self.content_id("scf_linear", &operands, &[]);
        self.record_prov(id, "scf_linear", &operands);
        let level = level_from_tol(opts.tol);

        if let Some(e) = self.entries.get(&id) {
            if e.level >= level {
                self.cache_hits += 1;
                return Ok((
                    Handle { kind: e.kind, id },
                    SolveReport::cache_hit(),
                ));
            }
        }

        let pre = self.recompute_guard(id);
        *self.call_counts.entry("scf_linear").or_insert(0) += 1;
        let rep = unsafe {
            ffi::dfpt_scf_linear(
                self.raw(),
                id,
                response.id,
                kernel.id,
                v_ext.id,
                opts.mix,
                opts.tol,
                opts.max_iter,
            )
        };
        // Structural problems are hard errors; non-convergence is a reportable
        // outcome the caller must gate on (D2), not a panic.
        if matches!(rep.status, 1 | 2 | 5) {
            return Err(BackendError::Kernel { op: "scf_linear", status: rep.status });
        }
        if rep.status == 0 {
            if let Some((lvl, old)) = pre {
                let new = unsafe { ffi::dfpt_value_of(self.raw(), id) };
                assert_recompute_consistent("scf_linear", &old, &new, tol_of_level(lvl));
            }
        }

        let kind = Kind::Density;
        let handle = if let Some(e) = self.entries.get_mut(&id) {
            if rep.status == 0 {
                e.level = level;
            }
            Handle { kind: e.kind, id }
        } else {
            let guard = Arc::new(ManagedTensor::new(self.arena.clone(), id));
            // Cache a converged result at its quality level; a non-converged
            // iterate at Level(0) so a later proper solve recomputes (upgrade).
            let store_level = if rep.status == 0 { level } else { Level(0) };
            self.entries
                .insert(id, Entry { guard, kind, level: store_level });
            Handle { kind, id }
        };
        self.reports.insert(id, rep);
        Ok((handle, rep))
    }

    fn solve_sternheimer(
        &mut self,
        h: &Handle,
        eps: f64,
        b: &Handle,
        psi_occ: &Handle,
        gap_lower: Option<f64>,
        opts: ScfOpts,
    ) -> Result<(Handle, SolveReport)> {
        // eps identifies which state is perturbed -> semantic operand (in hash).
        // gap_lower only affects the certificate, not the solution -> excluded.
        let operands = [h.id, b.id, psi_occ.id];
        let id = self.content_id("sternheimer", &operands, &eps.to_bits().to_le_bytes());
        self.record_prov(id, "sternheimer", &operands);
        let level = level_from_tol(opts.tol);

        if let Some(e) = self.entries.get(&id) {
            if e.level >= level {
                self.cache_hits += 1;
                return Ok((
                    Handle { kind: e.kind, id },
                    SolveReport::cache_hit(),
                ));
            }
        }

        let pre = self.recompute_guard(id);
        *self.call_counts.entry("sternheimer").or_insert(0) += 1;
        let rep = unsafe {
            ffi::dfpt_sternheimer_solve(
                self.raw(),
                id,
                h.id,
                eps,
                b.id,
                psi_occ.id,
                gap_lower.unwrap_or(-1.0),
                opts.tol,
                opts.max_iter,
            )
        };
        if matches!(rep.status, 1 | 2 | 5) {
            return Err(BackendError::Kernel { op: "sternheimer", status: rep.status });
        }
        if rep.status == 0 {
            if let Some((lvl, old)) = pre {
                let new = unsafe { ffi::dfpt_value_of(self.raw(), id) };
                assert_recompute_consistent("sternheimer", &old, &new, tol_of_level(lvl));
            }
        }

        let kind = Kind::Wavefunction;
        let handle = if let Some(e) = self.entries.get_mut(&id) {
            if rep.status == 0 {
                e.level = level;
            }
            Handle { kind: e.kind, id }
        } else {
            let guard = Arc::new(ManagedTensor::new(self.arena.clone(), id));
            let store_level = if rep.status == 0 { level } else { Level(0) };
            self.entries
                .insert(id, Entry { guard, kind, level: store_level });
            Handle { kind, id }
        };
        self.reports.insert(id, rep);
        Ok((handle, rep))
    }

    fn fft(&mut self, x: &Handle) -> Result<Handle> {
        let xi = x.id;
        self.intern("fft", Kind::Vector, &[xi], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_fft(ar, id, xi, 0)
        })
    }

    fn ifft(&mut self, x: &Handle) -> Result<Handle> {
        let xi = x.id;
        self.intern("ifft", Kind::Vector, &[xi], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_fft(ar, id, xi, 1)
        })
    }

    fn fft3(&mut self, x: &Handle, dims: [usize; 3], inverse: bool) -> Result<Handle> {
        let xi = x.id;
        let (n1, n2, n3) = (dims[0] as i64, dims[1] as i64, dims[2] as i64);
        let inv = i32::from(inverse);
        let mut extra = Vec::with_capacity(25);
        for d in dims {
            extra.extend_from_slice(&(d as u64).to_le_bytes());
        }
        extra.push(inv as u8);
        self.intern("fft3", Kind::Vector, &[xi], Level::default(), &extra, move |ar, id| unsafe {
            ffi::dfpt_fft3(ar, id, xi, n1, n2, n3, inv)
        })
    }

    fn adjoint(&mut self, a: &Handle) -> Result<Handle> {
        let x = a.id;
        self.intern("adjoint", a.kind, &[x], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_adjoint(ar, id, x)
        })
    }

    fn conjugate(&mut self, s: &Handle, o: &Handle) -> Result<Handle> {
        let (si, oi) = (s.id, o.id);
        self.intern("conjugate", o.kind, &[si, oi], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_conjugate(ar, id, si, oi)
        })
    }

    fn apply_symmetry(
        &mut self,
        psi: &Handle,
        s: i32,
        tau: f64,
        k: f64,
        tr: bool,
        g0: i32,
    ) -> Result<Handle> {
        // The Seitz operator and the state are semantic operands; all fold into
        // identity so a partner is content-addressed and deduped (D1/D9).
        let p = psi.id;
        let mut extra = Vec::with_capacity(28);
        extra.extend_from_slice(&s.to_le_bytes());
        extra.extend_from_slice(&tau.to_bits().to_le_bytes());
        extra.extend_from_slice(&k.to_bits().to_le_bytes());
        extra.push(tr as u8);
        extra.extend_from_slice(&g0.to_le_bytes());
        let (sc, trc, g0c) = (s as c_int, tr as c_int, g0 as c_int);
        self.intern(
            "apply_symmetry",
            Kind::Wavefunction,
            &[p],
            Level::default(),
            &extra,
            move |ar, id| unsafe { ffi::dfpt_apply_symmetry(ar, id, p, sc, tau, k, trc, g0c) },
        )
    }

    fn eig_state(&mut self, h: &Handle, band: usize) -> Result<(Handle, SpectralReport)> {
        let hid = h.id;
        // `band` is an exact discrete operand (which eigenstate) -> identity.
        let id = self.content_id("eig_state", &[hid], &(band as u64).to_le_bytes());
        self.record_prov(id, "eig_state", &[hid]);
        if let Some(e) = self.entries.get(&id) {
            self.cache_hits += 1;
            let rep = self.spectral_reports.get(&id).copied().unwrap();
            return Ok((Handle { kind: e.kind, id }, rep));
        }
        *self.call_counts.entry("eig_state").or_insert(0) += 1;
        let rep = unsafe { ffi::dfpt_eig_state(self.raw(), id, hid, band as i64) };
        if rep.status != 0 {
            return Err(BackendError::Kernel { op: "eig_state", status: rep.status });
        }
        let guard = Arc::new(ManagedTensor::new(self.arena.clone(), id));
        self.entries
            .insert(id, Entry { guard, kind: Kind::Wavefunction, level: Level::default() });
        self.spectral_reports.insert(id, rep);
        Ok((Handle { kind: Kind::Wavefunction, id }, rep))
    }

    fn weighted_reduce(&mut self, terms: &[(f64, Handle)]) -> Result<Handle> {
        let ids: Vec<u64> = terms.iter().map(|(_, h)| h.id).collect();
        let weights: Vec<f64> = terms.iter().map(|(w, _)| *w).collect();
        // Weights change the result -> semantic, folded into identity.
        let mut extra = Vec::with_capacity(weights.len() * 8);
        for w in &weights {
            extra.extend_from_slice(&w.to_bits().to_le_bytes());
        }
        let (ids_k, weights_k) = (ids.clone(), weights);
        self.intern("weighted_reduce", Kind::Density, &ids, Level::default(), &extra, move |ar, id| unsafe {
            ffi::dfpt_weighted_reduce(ar, id, weights_k.as_ptr(), ids_k.as_ptr(), ids_k.len())
        })
    }

    fn project_cutoff(&mut self, src: &Handle, keep: usize) -> Result<Handle> {
        let si = src.id;
        let k = keep as i64;
        // `keep` changes the result -> semantic, folded into identity.
        let extra = (keep as u64).to_le_bytes();
        self.intern("project_cutoff", src.kind, &[si], Level::default(), &extra, move |ar, id| unsafe {
            ffi::dfpt_project_cutoff(ar, id, si, k)
        })
    }

    fn diag(&mut self, x: &Handle) -> Result<Handle> {
        let xi = x.id;
        self.intern("diag", Kind::Matrix, &[xi], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_diag(ar, id, xi)
        })
    }

    fn hstack(&mut self, cols: &[Handle]) -> Result<Handle> {
        let ids: Vec<u64> = cols.iter().map(|h| h.id).collect();
        let ids_k = ids.clone();
        self.intern("hstack", Kind::Matrix, &ids, Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_hstack(ar, id, ids_k.as_ptr(), ids_k.len())
        })
    }

    fn block_offdiag_norm(&mut self, a: &Handle, block_sizes: &[usize]) -> Result<Handle> {
        let aid = a.id;
        let sizes: Vec<i64> = block_sizes.iter().map(|&s| s as i64).collect();
        let mut extra = Vec::with_capacity(sizes.len() * 8);
        for s in &sizes {
            extra.extend_from_slice(&s.to_le_bytes());
        }
        let sizes_k = sizes.clone();
        self.intern("block_offdiag_norm", Kind::Scalar, &[aid], Level::default(), &extra, move |ar, id| unsafe {
            ffi::dfpt_block_offdiag_norm(ar, id, aid, sizes_k.as_ptr(), sizes_k.len())
        })
    }

    fn superfluid_weight(&mut self, delta: &Handle) -> Result<Handle> {
        let di = delta.id;
        self.intern("superfluid_weight", Kind::Scalar, &[di], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_superfluid_weight(ar, id, di)
        })
    }

    fn eph_vertex(&mut self, psi_out: &Handle, dv: &Handle, psi_in: &Handle) -> Result<Handle> {
        let (po, d, pi) = (psi_out.id, dv.id, psi_in.id);
        self.intern("eph_vertex", Kind::Scalar, &[po, d, pi], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_eph_vertex(ar, id, po, d, pi)
        })
    }

    fn allen_dynes(&mut self, lambda: f64, mu_star: f64, omega_log: f64) -> Result<Handle> {
        let mut extra = Vec::with_capacity(24);
        for x in [lambda, mu_star, omega_log] {
            extra.extend_from_slice(&x.to_bits().to_le_bytes());
        }
        self.intern("allen_dynes", Kind::Scalar, &[], Level::default(), &extra, move |ar, id| unsafe {
            ffi::dfpt_allen_dynes(ar, id, lambda, mu_star, omega_log)
        })
    }

    fn abs2(&mut self, g: &Handle) -> Result<Handle> {
        let gi = g.id;
        self.intern("abs2", Kind::Scalar, &[gi], Level::default(), &[], move |ar, id| unsafe {
            ffi::dfpt_abs2(ar, id, gi)
        })
    }

    fn lambda_eph(&mut self, terms: &[(f64, Handle)]) -> Result<Handle> {
        // lambda = Σ_i w_i |g_i|^2: square each vertex, then the weighted reduce.
        let mut squared: Vec<(f64, Handle)> = Vec::with_capacity(terms.len());
        for (w, g) in terms {
            squared.push((*w, self.abs2(g)?));
        }
        self.weighted_reduce(&squared)
    }

    fn lambda_eph_bound(&mut self, terms: &[(f64, Handle, f64)]) -> Result<Handle> {
        // Certified upper bound = Σ w|g|^2 (the value) + Σ w·δ (the nonneg-sum slack).
        let vterms: Vec<(f64, Handle)> = terms.iter().map(|&(w, g, _)| (w, g)).collect();
        let lam = self.lambda_eph(&vterms)?;
        let slack: f64 = terms.iter().map(|&(w, _, d)| w * d).sum();
        let slack_h = self.scalar(slack, 0.0)?;
        self.add(&lam, &slack_h)
    }

    fn allen_dynes_h(&mut self, lambda: &Handle, mu_star: f64, omega_log: f64) -> Result<Handle> {
        // tc identity tracks the lambda *handle* (provenance), not its float value.
        let li = lambda.id;
        let mut extra = Vec::with_capacity(16);
        extra.extend_from_slice(&mu_star.to_bits().to_le_bytes());
        extra.extend_from_slice(&omega_log.to_bits().to_le_bytes());
        let h = self.intern("allen_dynes_h", Kind::Scalar, &[li], Level::default(), &extra, move |ar, id| unsafe {
            ffi::dfpt_allen_dynes_h(ar, id, li, mu_star, omega_log)
        })?;
        // Classify the regime from lambda's value (read in the backend, never an
        // egglog float): the Allen-Dynes formula is monotone in lambda exactly where
        // the denominator is positive — there the lambda* inversion is sound (D5b).
        let lam = self.value_of(lambda).real;
        let denom = lam - mu_star * (1.0 + 0.62 * lam);
        let regime = if denom > 0.0 { TcRegime::AllenDynesMonotone } else { TcRegime::NonMonotone };
        self.tc_regime.insert(h.id, regime);
        Ok(h)
    }

    fn eliashberg_max_eig(&mut self, kernel: &Handle) -> Result<(Handle, SpectralReport)> {
        let kid = kernel.id;
        let id = self.content_id("eliashberg_max_eig", &[kid], &[]);
        self.record_prov(id, "eliashberg_max_eig", &[kid]);
        if let Some(e) = self.entries.get(&id) {
            self.cache_hits += 1;
            let rep = self.spectral_reports.get(&id).copied().unwrap();
            return Ok((Handle { kind: e.kind, id }, rep));
        }
        *self.call_counts.entry("eliashberg_max_eig").or_insert(0) += 1;
        let rep = unsafe { ffi::dfpt_eliashberg_max_eig(self.raw(), id, kid) };
        if rep.status != 0 {
            return Err(BackendError::Kernel { op: "eliashberg_max_eig", status: rep.status });
        }
        let guard = Arc::new(ManagedTensor::new(self.arena.clone(), id));
        self.entries.insert(id, Entry { guard, kind: Kind::Wavefunction, level: Level::default() });
        self.spectral_reports.insert(id, rep);
        // D5b certificate gradient (D-B): a rigorously enclosed (isolated) extreme
        // eigenvalue carries a SOUND per-point verdict; a (near-)degenerate top is
        // only conjectural.
        let regime = if rep.is_enclosed() {
            TcRegime::EliashbergEnclosed
        } else {
            TcRegime::EliashbergNumerical
        };
        self.tc_regime.insert(id, regime);
        Ok((Handle { kind: Kind::Wavefunction, id }, rep))
    }

    fn dyn_stability(&mut self, dyn_matrix: &Handle, tol: f64) -> Result<(Handle, SpectralReport)> {
        let did = dyn_matrix.id;
        // tol changes only the `ok` predicate; fold it into identity so a cached
        // report is never reused under a different stability tolerance.
        let id = self.content_id("dyn_stability", &[did], &tol.to_bits().to_le_bytes());
        self.record_prov(id, "dyn_stability", &[did]);
        if let Some(e) = self.entries.get(&id) {
            self.cache_hits += 1;
            let rep = self.spectral_reports.get(&id).copied().unwrap();
            return Ok((Handle { kind: e.kind, id }, rep));
        }
        *self.call_counts.entry("dyn_stability").or_insert(0) += 1;
        let rep = unsafe { ffi::dfpt_dyn_stability(self.raw(), id, did, tol) };
        if rep.status != 0 {
            return Err(BackendError::Kernel { op: "dyn_stability", status: rep.status });
        }
        let guard = Arc::new(ManagedTensor::new(self.arena.clone(), id));
        self.entries.insert(id, Entry { guard, kind: Kind::Wavefunction, level: Level::default() });
        self.spectral_reports.insert(id, rep);
        Ok((Handle { kind: Kind::Wavefunction, id }, rep))
    }

    fn value_of(&self, h: &Handle) -> ScalarSummary {
        unsafe { ffi::dfpt_value_of(self.raw(), h.id) }
    }

    fn handle_of(&self, id: u64) -> Option<Handle> {
        self.entries.get(&id).map(|e| Handle { kind: e.kind, id })
    }

    fn named(&self, label: &str) -> Option<Handle> {
        self.named.get(label).and_then(|id| self.handle_of(*id))
    }

    fn report_of(&self, id: u64) -> Option<SolveReport> {
        self.reports.get(&id).copied()
    }

    fn spectral_report_of(&self, id: u64) -> Option<SpectralReport> {
        self.spectral_reports.get(&id).copied()
    }

    fn tc_regime_of(&self, id: u64) -> Option<TcRegime> {
        self.tc_regime.get(&id).copied()
    }

    /// Backend-owned threshold comparison (D1b): the float compare happens here,
    /// in the backend that produced the scalar — never as an egglog `f64`.
    fn scalar_above(&self, id: u64, thresh: f64) -> Option<bool> {
        let s = unsafe { ffi::dfpt_value_of(self.raw(), id) };
        (s.present == 1).then(|| s.real > thresh)
    }

    /// Mechanism-agnostic superconductivity criterion (D1b): is the pairing
    /// kernel's largest eigenvalue ≥ `thresh`? The glue lives in the kernel; this
    /// does not care which. `None` if `id` has no spectral report.
    fn pairing_eig_above(&self, id: u64, thresh: f64) -> Option<bool> {
        self.spectral_reports.get(&id).map(|r| r.value >= thresh)
    }

    fn kernel_calls(&self, op: &str) -> usize {
        self.call_counts.get(op).copied().unwrap_or(0)
    }

    fn cache_hits(&self) -> usize {
        self.cache_hits
    }

    fn arena_size(&self) -> usize {
        unsafe { ffi::dfpt_arena_size(self.raw()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary(norm: f64, real: f64) -> ScalarSummary {
        ScalarSummary { real, imag: 0.0, norm, rows: 1, cols: 1, present: 1 }
    }

    #[test]
    fn divergence_tripwire_fires_on_impure_recompute() {
        // A consistent recompute (within machine epsilon at level 0) passes; a
        // recompute landing far from the cached value — an impure kernel or a
        // provenance-hash collision — must trip the assertion (debug builds).
        let old = summary(1.0, 1.0);
        assert_recompute_consistent("x", &old, &summary(1.0 + 1e-10, 1.0 + 1e-10), 0.0);

        if cfg!(debug_assertions) {
            let r = std::panic::catch_unwind(|| {
                assert_recompute_consistent("x", &old, &summary(5.0, 5.0), 0.0);
            });
            assert!(r.is_err(), "tripwire must fire on a divergent recompute");
        }
    }

    #[test]
    fn divergence_tripwire_tolerates_quality_upgrade() {
        // A level-2 (tol 1e-2) result refined to a finer level drifts by about the
        // old tolerance; that is a legitimate upgrade and must NOT trip the wire.
        let old = summary(1.6667, 1.6667);
        assert_recompute_consistent("scf_linear", &old, &summary(1.6670, 1.6670), tol_of_level(Level(2)));
    }
}
