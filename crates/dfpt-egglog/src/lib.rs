//! egglog binding for the DFPT numerical kernel backend.
//!
//! - Opaque numerical objects are an egglog **base sort** `Obj` ([`EHandle`] =
//!   `(kind, id)`); egglog never sees tensor contents (D1b). The arena guard
//!   stays in the backend store, so carrying only `(kind, id)` is safe.
//! - Each backend kernel is registered as an egglog **primitive** over a shared
//!   `Arc<Mutex<CpuBackend>>` (captured as the macro's `self.ctx`). Primitives are
//!   pure in egglog's sense: deterministic content-addressed handles out.
//! - Backend scalars never become egglog `f64` in rule premises (D1b): they
//!   surface as **predicate facts** (`dfpt-converged?`, `dfpt-cert-below?`) that
//!   the backend decides and egglog only matches on. `dfpt-value-of` exists for
//!   tests/explanations only.

use std::sync::{Arc, Mutex};

pub mod cdcl;
pub mod learn_persist;
pub mod materials;
pub mod symmetry;
pub mod theory;

use dfpt_backend::{Backend, CpuBackend, Handle, ScfOpts};
use egglog::add_primitive;
use egglog::ast::{GenericAction, GenericCommand, GenericExpr, GenericFact, Literal};
use egglog::prelude::{add_base_sort, BaseSort, RustSpan, Span};
use egglog::sort::{BaseValues, F, OrderedFloat, S};
use egglog::{span, BaseValue, EGraph, TermDag, TermId, Value};

/// Shared, interior-mutable backend handle for callers — the concrete CPU backend
/// (so callers can use its inherent methods: `register_named`,
/// `allen_dynes_lambda_star`, `proof_object`, …). Coerces into [`DynBackend`] when
/// handed to [`new_dfpt_egraph`].
pub type BackendRef = Arc<Mutex<CpuBackend>>;

/// What the symbolic binding actually drives: **any** `Backend` behind a trait
/// object (D7). The primitives call only `Backend` trait methods, so the egglog
/// layer names no concrete backend — a GPU/QE backend slots in unchanged. (A trait
/// object, not a generic, because the `add_primitive!` macro emits a local struct
/// that cannot capture an enclosing fn's generic parameter.)
pub type DynBackend = Arc<Mutex<dyn Backend + Send>>;

/// egglog base value for a numerical object: the typed-handle `(kind, id)` only —
/// no arena guard (the backend store owns that), so it is cheap and `Hash`/`Eq`.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct EHandle {
    pub kind: u8,
    pub id: u64,
}

impl BaseValue for EHandle {}

impl From<&Handle> for EHandle {
    fn from(h: &Handle) -> Self {
        EHandle { kind: h.kind as u8, id: h.id }
    }
}

#[derive(Debug)]
pub struct EHandleSort;

impl BaseSort for EHandleSort {
    type Base = EHandle;

    fn name(&self) -> &str {
        "Obj"
    }

    fn register_primitives(&self, _eg: &mut EGraph) {
        // Primitives are registered together in `register_primitives` so they can
        // all capture the shared backend; nothing sort-local here.
    }

    fn reconstruct_termdag(
        &self,
        base_values: &BaseValues,
        value: Value,
        termdag: &mut TermDag,
    ) -> TermId {
        let h = base_values.unwrap::<EHandle>(value);
        let kind = termdag.lit(Literal::Int(h.kind as i64));
        let id = termdag.lit(Literal::Int(h.id as i64));
        termdag.app("obj".into(), vec![kind, id])
    }
}

/// Build an EGraph with the `Obj` sort and all DFPT kernel primitives wired to
/// `backend`. Leaves are registered into the backend (e.g. `register_named`)
/// before running a program; the program references them via `(named "...")`.
pub fn new_dfpt_egraph(backend: DynBackend) -> EGraph {
    let mut eg = EGraph::default();
    add_base_sort(&mut eg, EHandleSort, span!()).unwrap();
    register_primitives(&mut eg, backend);
    eg
}

/// Primitives that surface a backend **scalar** as an egglog value (`F`), and so
/// must never appear in a rule (D1b). `dfpt-value-of` is the only such leak: it
/// exists for tests/explanations, where the e-graph's equality relation is not in
/// play. Backend numerics reach rules only as predicate facts (`dfpt-converged?`,
/// `dfpt-tc-above?`, …), where the comparison already happened in the backend.
const SCALAR_BACKDOOR_PRIMS: &[&str] = &["dfpt-value-of"];

/// Static lint enforcing D1b's "scalar back-door" rule: no rule body or head may
/// reference a backend scalar (only [`SCALAR_BACKDOOR_PRIMS`] can, and only those
/// matter). Parses `src` and returns the offending `(rule-name, primitive)` pairs;
/// `Ok(())` means the program keeps backend scalars out of egglog's equality
/// relation. Top-level actions (tests/explanations) may use `dfpt-value-of` freely.
pub fn lint_no_scalar_backdoor(src: &str) -> std::result::Result<(), Vec<(String, String)>> {
    // Parsing is purely syntactic, so a throwaway egraph (no `Obj` sort) suffices.
    let mut eg = EGraph::default();
    let cmds = match eg.parse_program(None, src) {
        Ok(c) => c,
        Err(e) => return Err(vec![("<parse>".into(), e.to_string())]),
    };
    let mut bad = Vec::new();
    for cmd in &cmds {
        if let GenericCommand::Rule { rule } = cmd {
            let mut hits = Vec::new();
            for f in &rule.body {
                fact_backdoors(f, &mut hits);
            }
            for a in &rule.head.0 {
                action_backdoors(a, &mut hits);
            }
            for prim in hits {
                bad.push((rule.name.clone(), prim));
            }
        }
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(bad)
    }
}

fn expr_backdoors(e: &GenericExpr<String, String>, out: &mut Vec<String>) {
    if let GenericExpr::Call(_, head, args) = e {
        if SCALAR_BACKDOOR_PRIMS.contains(&head.as_str()) {
            out.push(head.clone());
        }
        for a in args {
            expr_backdoors(a, out);
        }
    }
}

fn fact_backdoors(f: &GenericFact<String, String>, out: &mut Vec<String>) {
    match f {
        GenericFact::Eq(_, a, b) => {
            expr_backdoors(a, out);
            expr_backdoors(b, out);
        }
        GenericFact::Fact(e) => expr_backdoors(e, out),
    }
}

fn action_backdoors(a: &GenericAction<String, String>, out: &mut Vec<String>) {
    match a {
        GenericAction::Let(_, _, e) | GenericAction::Expr(_, e) => expr_backdoors(e, out),
        GenericAction::Set(_, _, args, e) => {
            for x in args {
                expr_backdoors(x, out);
            }
            expr_backdoors(e, out);
        }
        GenericAction::Change(_, _, _, args) => {
            for x in args {
                expr_backdoors(x, out);
            }
        }
        GenericAction::Union(_, a, b) => {
            expr_backdoors(a, out);
            expr_backdoors(b, out);
        }
        GenericAction::Panic(_, _) => {}
    }
}

#[rustfmt::skip]
fn register_primitives(eg: &mut EGraph, backend: DynBackend) {
    // Bodies are wrapped in an extra block `{{ ... }}`: the macro consumes the
    // outer braces and parses the inside as a single expression, so a body with
    // `let` statements must itself be a block expression.

    // ---- leaf reference ----
    add_primitive!(eg, "named" = {backend.clone(): DynBackend} |name: S| -?> EHandle {{
        let bk = self.ctx.lock().unwrap();
        bk.named(name.as_str()).map(|h| EHandle::from(&h))
    }});

    // ---- elementwise / dense linear algebra ----
    add_primitive!(eg, "dfpt-add" = {backend.clone(): DynBackend} |a: EHandle, b: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let (ha, hb) = (bk.handle_of(a.id)?, bk.handle_of(b.id)?);
        bk.add(&ha, &hb).ok().map(|h| EHandle::from(&h))
    }});
    add_primitive!(eg, "dfpt-mul" = {backend.clone(): DynBackend} |a: EHandle, b: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let (ha, hb) = (bk.handle_of(a.id)?, bk.handle_of(b.id)?);
        bk.mul(&ha, &hb).ok().map(|h| EHandle::from(&h))
    }});
    add_primitive!(eg, "dfpt-matmul" = {backend.clone(): DynBackend} |a: EHandle, b: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let (ha, hb) = (bk.handle_of(a.id)?, bk.handle_of(b.id)?);
        bk.matmul(&ha, &hb).ok().map(|h| EHandle::from(&h))
    }});
    add_primitive!(eg, "dfpt-lu-solve" = {backend.clone(): DynBackend} |a: EHandle, b: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let (ha, hb) = (bk.handle_of(a.id)?, bk.handle_of(b.id)?);
        bk.lu_solve(&ha, &hb).ok().map(|h| EHandle::from(&h))
    }});
    add_primitive!(eg, "dfpt-inverse" = {backend.clone(): DynBackend} |a: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let ha = bk.handle_of(a.id)?;
        bk.inverse(&ha).ok().map(|h| EHandle::from(&h))
    }});
    add_primitive!(eg, "dfpt-identity" = {backend.clone(): DynBackend} |n: i64| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        bk.identity(n as usize).ok().map(|h| EHandle::from(&h))
    }});

    // ---- symmetry / morphisms (D4/D9): partners derived by the group action ----
    add_primitive!(eg, "dfpt-adjoint" = {backend.clone(): DynBackend} |a: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let ha = bk.handle_of(a.id)?;
        bk.adjoint(&ha).ok().map(|h| EHandle::from(&h))
    }});
    add_primitive!(eg, "dfpt-conjugate" = {backend.clone(): DynBackend} |s: EHandle, o: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let (hs, ho) = (bk.handle_of(s.id)?, bk.handle_of(o.id)?);
        bk.conjugate(&hs, &ho).ok().map(|h| EHandle::from(&h))
    }});
    // state partner psi' = S psi for a generic unitary matrix S (the group action
    // on a state when the operator is already a matrix on the same basis).
    add_primitive!(eg, "dfpt-apply-sym" = {backend.clone(): DynBackend} |s: EHandle, x: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let (hs, hx) = (bk.handle_of(s.id)?, bk.handle_of(x.id)?);
        bk.matmul(&hs, &hx).ok().map(|h| EHandle::from(&h))
    }});
    // plane-wave Seitz action {S|tau,TR,G0} on a Bloch state (D4): the real
    // group-action partner with the G-dependent fractional-translation phase.
    // s in {-1,+1}, tr in {0,1}. Partner is derived, never re-solved.
    add_primitive!(eg, "dfpt-apply-seitz" = {backend.clone(): DynBackend} |psi: EHandle, s: i64, tau: F, k: F, tr: i64, g0: i64| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let hp = bk.handle_of(psi.id)?;
        bk.apply_symmetry(&hp, s as i32, tau.0.0, k.0.0, tr != 0, g0 as i32).ok().map(|h| EHandle::from(&h))
    }});
    // gauge-fixed band-th eigenstate of a Hermitian H (the irreducible solve whose
    // partners the Seitz action reconstructs). Deterministic global phase (D4/D8).
    add_primitive!(eg, "dfpt-eig-state" = {backend.clone(): DynBackend} |h: EHandle, band: i64| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let hh = bk.handle_of(h.id)?;
        bk.eig_state(&hh, band as usize).ok().map(|(v, _)| EHandle::from(&v))
    }});

    // ---- FFT ----
    add_primitive!(eg, "dfpt-fft" = {backend.clone(): DynBackend} |x: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let hx = bk.handle_of(x.id)?;
        bk.fft(&hx).ok().map(|h| EHandle::from(&h))
    }});
    add_primitive!(eg, "dfpt-ifft" = {backend.clone(): DynBackend} |x: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let hx = bk.handle_of(x.id)?;
        bk.ifft(&hx).ok().map(|h| EHandle::from(&h))
    }});

    // ---- weighted reduction (folded over representatives) + e-ph vertex ----
    // wadd acc' = w*x + acc — the per-representative accumulate the reduction folds.
    add_primitive!(eg, "dfpt-wadd" = {backend.clone(): DynBackend} |w: F, x: EHandle, acc: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let (hx, hacc) = (bk.handle_of(x.id)?, bk.handle_of(acc.id)?);
        bk.axpy((w.0.0, 0.0), &hx, &hacc).ok().map(|h| EHandle::from(&h))
    }});
    add_primitive!(eg, "dfpt-eph-vertex" = {backend.clone(): DynBackend} |po: EHandle, dv: EHandle, pi: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let (hpo, hdv, hpi) = (bk.handle_of(po.id)?, bk.handle_of(dv.id)?, bk.handle_of(pi.id)?);
        bk.eph_vertex(&hpo, &hdv, &hpi).ok().map(|h| EHandle::from(&h))
    }});
    // local potential operator dV = diag(dv) from a DFPT response vector (Phase 6).
    add_primitive!(eg, "dfpt-diag" = {backend.clone(): DynBackend} |x: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let hx = bk.handle_of(x.id)?;
        bk.diag(&hx).ok().map(|h| EHandle::from(&h))
    }});
    // D-G: superfluid stiffness of the pair field — the phase-coherence observable.
    add_primitive!(eg, "dfpt-superfluid-weight" = {backend.clone(): DynBackend} |delta: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let hd = bk.handle_of(delta.id)?;
        bk.superfluid_weight(&hd).ok().map(|h| EHandle::from(&h))
    }});
    // phase-coherent / rigid condensate: stiffness D_s > thresh (the Meissner
    // signature once charged). The compare is the backend's (D1b).
    add_primitive!(eg, "dfpt-stiff?" = {backend.clone(): DynBackend} |ds: EHandle, thresh: F| -?> () {{
        let bk = self.ctx.lock().unwrap();
        bk.scalar_above(ds.id, thresh.0.0).filter(|&s| s).map(|_| ())
    }});

    // ---- backend-owned solves (D2) ----
    add_primitive!(eg, "dfpt-scf" = {backend.clone(): DynBackend} |a: EHandle, k: EHandle, vext: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let (ha, hk, hv) = (bk.handle_of(a.id)?, bk.handle_of(k.id)?, bk.handle_of(vext.id)?);
        bk.solve_linear_scf(&ha, &hk, &hv, ScfOpts::default()).ok().map(|(h, _)| EHandle::from(&h))
    }});
    add_primitive!(eg, "dfpt-sternheimer" = {backend.clone(): DynBackend} |h: EHandle, eps: F, b: EHandle, psi: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let (hh, hb, hp) = (bk.handle_of(h.id)?, bk.handle_of(b.id)?, bk.handle_of(psi.id)?);
        bk.solve_sternheimer(&hh, eps.0.0, &hb, &hp, None, ScfOpts::default()).ok().map(|(x, _)| EHandle::from(&x))
    }});

    // ---- Tc / Eliashberg (Phase 7) ----
    add_primitive!(eg, "dfpt-allen-dynes" = {backend.clone(): DynBackend} |lambda: F, mu: F, wlog: F| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        bk.allen_dynes(lambda.0.0, mu.0.0, wlog.0.0).ok().map(|h| EHandle::from(&h))
    }});
    // |g|^2 of a scalar e-ph vertex (Phase 7 lambda-eph building block).
    add_primitive!(eg, "dfpt-abs2" = {backend.clone(): DynBackend} |g: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let hg = bk.handle_of(g.id)?;
        bk.abs2(&hg).ok().map(|h| EHandle::from(&h))
    }});
    // Allen-Dynes Tc from a lambda HANDLE: the backend-computed coupling never
    // enters egglog as a float (D1b). The result is regime-tagged in the backend.
    add_primitive!(eg, "dfpt-allen-dynes-h" = {backend.clone(): DynBackend} |lambda: EHandle, mu: F, wlog: F| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let hl = bk.handle_of(lambda.id)?;
        bk.allen_dynes_h(&hl, mu.0.0, wlog.0.0).ok().map(|h| EHandle::from(&h))
    }});
    add_primitive!(eg, "dfpt-eliashberg-eig" = {backend.clone(): DynBackend} |k: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let hk = bk.handle_of(k.id)?;
        bk.eliashberg_max_eig(&hk).ok().map(|(h, _)| EHandle::from(&h))
    }});
    add_primitive!(eg, "dfpt-dyn-stability" = {backend.clone(): DynBackend} |d: EHandle| -?> EHandle {{
        let mut bk = self.ctx.lock().unwrap();
        let hd = bk.handle_of(d.id)?;
        bk.dyn_stability(&hd, 1e-9).ok().map(|(h, _)| EHandle::from(&h))
    }});

    // ---- predicate facts (D1b): backend decides the comparison, egglog matches ----
    add_primitive!(eg, "dfpt-converged?" = {backend.clone(): DynBackend} |h: EHandle| -?> () {{
        let bk = self.ctx.lock().unwrap();
        bk.report_of(h.id).filter(|r| r.converged()).map(|_| ())
    }});
    // tc > threshold: the comparison happens in the backend (D1b), never as an
    // egglog f64. `scalar_above` does the float compare inside the backend and
    // returns only a predicate fact; the raw scalar never enters egglog.
    add_primitive!(eg, "dfpt-tc-above?" = {backend.clone(): DynBackend} |tc: EHandle, thresh: F| -?> () {{
        let bk = self.ctx.lock().unwrap();
        bk.scalar_above(tc.id, thresh.0.0).filter(|&above| above).map(|_| ())
    }});
    // dynamically stable iff the dyn-stability solve found no soft mode.
    add_primitive!(eg, "dfpt-dyn-stable?" = {backend.clone(): DynBackend} |w: EHandle| -?> () {{
        let bk = self.ctx.lock().unwrap();
        bk.spectral_report_of(w.id).filter(|r| r.is_ok()).map(|_| ())
    }});
    // tc was produced by a regime that can carry a *sound* D5b clause (Allen-Dynes
    // monotone). Fires only for the sound path; the Eliashberg/non-monotone tc does
    // not match -> any clause through it is conjectural. The regime is a discrete,
    // symbolic-origin tag (not a backend float), so matching it is D1b-clean.
    add_primitive!(eg, "dfpt-tc-sound-regime?" = {backend.clone(): DynBackend} |tc: EHandle| -?> () {{
        let bk = self.ctx.lock().unwrap();
        bk.tc_regime_of(tc.id).filter(|r| r.is_sound()).map(|_| ())
    }});
    // superconducting-pairing instability (mechanism-agnostic): largest eigenvalue
    // of the pairing kernel >= threshold (typically 1) => the linearized gap
    // equation has a nontrivial solution. Electron-phonon, spin-fluctuation, … all
    // enter through the kernel; this criterion does not care which (D1b: the
    // comparison is the backend's).
    add_primitive!(eg, "dfpt-pairing-unstable?" = {backend.clone(): DynBackend} |eig: EHandle, thresh: F| -?> () {{
        let bk = self.ctx.lock().unwrap();
        bk.pairing_eig_above(eig.id, thresh.0.0).filter(|&u| u).map(|_| ())
    }});
    // eigenvalue certified to within `tol` (the inclusion radius gate for soundness).
    add_primitive!(eg, "dfpt-eig-certified?" = {backend.clone(): DynBackend} |e: EHandle, tol: F| -?> () {{
        let bk = self.ctx.lock().unwrap();
        bk.spectral_report_of(e.id).and_then(|r| r.inclusion()).filter(|&b| b < tol.0.0).map(|_| ())
    }});

    // ---- introspection for tests / explanations only (NEVER a rule premise) ----
    add_primitive!(eg, "dfpt-value-of" = {backend.clone(): DynBackend} |h: EHandle| -?> F {{
        let bk = self.ctx.lock().unwrap();
        let hh = bk.handle_of(h.id)?;
        Some(F::new(OrderedFloat(bk.value_of(&hh).norm)))
    }});
}
