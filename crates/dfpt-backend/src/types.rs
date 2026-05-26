//! Typed physics-object layer (D8) + handle/lifetime plumbing (D1, cross-FFI RAII).

use crate::ffi;
use std::os::raw::c_void;
use std::sync::Arc;

/// Typed object kinds (D8). Grown only as real consumers arrive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Kind {
    Scalar = 0,
    Density = 1,
    Potential = 2,
    Wavefunction = 3,
    LinearSystem = 4,
    SolveResult = 5,
    Matrix = 6,
    Vector = 7,
}

impl Kind {
    /// Reconstruct a kind from its `#[repr(u8)]` tag (D-E E3 reload).
    pub fn from_u8(v: u8) -> Option<Kind> {
        Some(match v {
            0 => Kind::Scalar,
            1 => Kind::Density,
            2 => Kind::Potential,
            3 => Kind::Wavefunction,
            4 => Kind::LinearSystem,
            5 => Kind::SolveResult,
            6 => Kind::Matrix,
            7 => Kind::Vector,
            _ => return None,
        })
    }
}

/// Approximation level (D1 layer 3): higher = more converged / finer resolution.
/// A cached result at level `>=` a request satisfies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Level(pub u32);

/// Multi-dimensional approximation quality (D1 layer 3 / D6). Higher = finer on
/// every axis, but the order is a **product partial order, NOT total**: two
/// qualities can be *incomparable* (finer on one knob, coarser on another). That
/// incomparability is the phantom-quality trap — see [`can_serve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Quality {
    /// Plane-wave energy cutoff (toy: number of retained plane waves, ascending
    /// |G|). Higher serves lower via the *projection morphism* (truncate the basis),
    /// not by direct reuse.
    pub cutoff: u32,
    /// k-point mesh density (toy: linear mesh dimension `n` for an `n×n×n` mesh).
    /// Finer serves coarser directly (a denser mesh is at least as accurate).
    pub kmesh: u32,
    /// Convergence-tolerance level (tighter tol => higher; same scale as [`Level`]).
    /// Tighter serves looser directly.
    pub tol_level: u32,
}

impl Quality {
    pub fn new(cutoff: u32, kmesh: u32, tol_level: u32) -> Self {
        Quality { cutoff, kmesh, tol_level }
    }
}

/// Product partial order on [`Quality`]: `a <= b` iff `a` is no finer than `b` on
/// *every* knob. Returns `None` when the two are incomparable.
impl PartialOrd for Quality {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        use std::cmp::Ordering::*;
        let (mut le, mut ge) = (true, true);
        for o in [
            self.cutoff.cmp(&other.cutoff),
            self.kmesh.cmp(&other.kmesh),
            self.tol_level.cmp(&other.tol_level),
        ] {
            match o {
                Less => ge = false,
                Greater => le = false,
                Equal => {}
            }
        }
        match (le, ge) {
            (true, true) => Some(Equal),
            (true, false) => Some(Less),
            (false, true) => Some(Greater),
            (false, false) => None,
        }
    }
}

/// How (or whether) an `available` cached quality can serve a `requested` demand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Serve {
    /// `available` is deficient on at least one knob — cannot serve. Two
    /// *incomparable* qualities always land here: this is the phantom-quality guard
    /// (there is no "merge" path that combines a high-cutoff row with a fine-kmesh
    /// row to fake a result that was never computed).
    No,
    /// `available` meets the demand on every knob and matches the cutoff exactly —
    /// reuse the handle as-is.
    Direct,
    /// `available` meets every knob but *exceeds* the cutoff — serve via the
    /// projection morphism, truncating the basis to `to_cutoff` (a NEW handle).
    Project { to_cutoff: u32 },
}

/// Directed, per-knob serving relation (D1 layer 3 / D6). `available` serves
/// `requested` iff it is at least as fine on **every** knob; an excess cutoff is
/// resolved by the projection morphism. The asymmetry is physical: a tighter tol or
/// finer k-mesh is *directly* more accurate, but a higher plane-wave cutoff must be
/// projected down onto the smaller basis to answer a lower-cutoff demand.
pub fn can_serve(requested: Quality, available: Quality) -> Serve {
    if available.tol_level < requested.tol_level
        || available.kmesh < requested.kmesh
        || available.cutoff < requested.cutoff
    {
        return Serve::No;
    }
    if available.cutoff > requested.cutoff {
        Serve::Project { to_cutoff: requested.cutoff }
    } else {
        Serve::Direct
    }
}

/// Owns the C++ `Arena*`. Reference-counted (via `Arc`) and shared into every
/// [`ManagedTensor`], so the arena is freed only after the last tensor guard for
/// it has dropped — never a use-after-free if a handle outlives the backend.
#[derive(Debug)]
pub(crate) struct ArenaOwner(pub(crate) *mut c_void);

// The arena is only ever touched through &-shared FFI calls; we treat it as
// Send/Sync. (Today access is single-threaded; add a C++-side mutex before
// sharing a backend across threads.)
unsafe impl Send for ArenaOwner {}
unsafe impl Sync for ArenaOwner {}

impl Drop for ArenaOwner {
    fn drop(&mut self) {
        unsafe { ffi::dfpt_arena_free(self.0) }
    }
}

/// RAII guard binding a single arena allocation's lifetime to Rust (the
/// monotone-arena-leak fix). When the last [`Handle`] referencing an id drops,
/// this guard's `Drop` evicts the underlying tensor from the C++ arena.
#[derive(Debug)]
pub(crate) struct ManagedTensor {
    arena: Arc<ArenaOwner>,
    pub(crate) id: u64,
}

impl ManagedTensor {
    pub(crate) fn new(arena: Arc<ArenaOwner>, id: u64) -> Self {
        ManagedTensor { arena, id }
    }
}

impl Drop for ManagedTensor {
    fn drop(&mut self) {
        // Runs before the `arena` field drops, so the Arena* is still valid.
        unsafe { ffi::dfpt_drop(self.arena.0, self.id) }
    }
}

/// A handle flowing through the symbolic layer (D7/D8): a backend-agnostic POD name
/// `(kind, id)`. It carries no arena pointer — the backend that produced it owns the
/// tensor's lifetime (the store's `Entry` holds the RAII guard), so a handle is only
/// meaningful while its backend is alive. This decoupling lets any `Backend` impl
/// (CPU, GPU, …) mint handles, not just the CPU arena.
#[derive(Clone, Copy, Debug)]
pub struct Handle {
    pub kind: Kind,
    pub id: u64,
}

impl Handle {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn kind(&self) -> Kind {
        self.kind
    }
}
