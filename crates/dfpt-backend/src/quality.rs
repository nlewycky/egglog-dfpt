//! D-E: the append-only quality relation (D1 layer 3 / D6).
//!
//! A `SemanticId` names *what* is being computed (independent of approximation
//! quality). The cache stores, per semantic id, an **append-only** list of
//! `(Quality, Handle)` rows — coarse results are never overwritten by finer ones, so
//! a cheap coarse screen stays available to answer future coarse demands.
//!
//! A [`demand`](QualityCache::demand) is served by the *directed* [`can_serve`]
//! relation: a tighter-tol or finer-k-mesh row serves directly; a higher-cutoff row
//! serves via the projection morphism. If no single row can serve, a fresh solve is
//! run. Crucially there is **no merge path**: two incomparable rows (one finer on
//! cutoff, the other finer on k-mesh) cannot be combined to fake a result at their
//! join — the phantom-quality guard. That guard is not extra code; it falls out of
//! `can_serve` returning [`Serve::No`] on incomparable qualities.

use crate::types::{can_serve, Quality, Serve};
use crate::{Backend, Handle, Result};
use std::collections::HashMap;

/// What happened when a [`QualityCache::demand`] was served.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServeOutcome {
    /// An existing row met the demand on every knob with matching cutoff — the
    /// handle was reused as-is.
    Reused,
    /// An existing row exceeded the cutoff — served via the projection morphism
    /// (a new, truncated handle).
    Projected,
    /// No row could serve — a fresh solve was run and recorded.
    Solved,
}

/// Append-only `SemanticId -> [(Quality, Handle)]` store realizing the D1-layer-3
/// quality relation with directed, per-knob reuse.
#[derive(Default)]
pub struct QualityCache {
    rows: HashMap<u64, Vec<(Quality, Handle)>>,
}

impl QualityCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// The cached rows for a semantic id (inspection / tests).
    pub fn rows(&self, semantic_id: u64) -> &[(Quality, Handle)] {
        self.rows.get(&semantic_id).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Append a `(quality, handle)` row for a semantic id (append-only; used by the
    /// reload path).
    pub fn insert(&mut self, semantic_id: u64, quality: Quality, handle: Handle) {
        self.rows.entry(semantic_id).or_default().push((quality, handle));
    }

    /// Every `(semantic_id, quality, handle)` row, for persistence/inspection.
    pub fn iter(&self) -> impl Iterator<Item = (u64, Quality, Handle)> + '_ {
        self.rows.iter().flat_map(|(s, v)| v.iter().map(move |(q, h)| (*s, *q, *h)))
    }

    /// Serve a demand for `semantic_id` at `requested` quality. Reuses a cached row
    /// when one [`can_serve`] it (directly, or via the cutoff projection morphism),
    /// otherwise runs `solve` to compute a fresh result at the requested quality and
    /// appends it. `solve` receives the requested quality so the kernel can size its
    /// basis / mesh accordingly.
    pub fn demand<B: Backend>(
        &mut self,
        backend: &mut B,
        semantic_id: u64,
        requested: Quality,
        solve: impl FnOnce(&mut B, Quality) -> Result<Handle>,
    ) -> Result<(Handle, ServeOutcome)> {
        // Prefer a direct reuse; fall back to the cheapest projection candidate.
        let mut project: Option<(Handle, u32)> = None;
        if let Some(rows) = self.rows.get(&semantic_id) {
            for (q, h) in rows {
                match can_serve(requested, *q) {
                    Serve::Direct => return Ok((*h, ServeOutcome::Reused)),
                    Serve::Project { to_cutoff } if project.is_none() => {
                        project = Some((*h, to_cutoff));
                    }
                    _ => {}
                }
            }
        }
        if let Some((h, to_cutoff)) = project {
            let projected = backend.project_cutoff(&h, to_cutoff as usize)?;
            self.rows.entry(semantic_id).or_default().push((requested, projected));
            return Ok((projected, ServeOutcome::Projected));
        }
        let h = solve(backend, requested)?;
        self.rows.entry(semantic_id).or_default().push((requested, h));
        Ok((h, ServeOutcome::Solved))
    }
}
