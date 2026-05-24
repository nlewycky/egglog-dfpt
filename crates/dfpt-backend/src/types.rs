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

/// Approximation level (D1 layer 3): higher = more converged / finer resolution.
/// A cached result at level `>=` a request satisfies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Level(pub u32);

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
