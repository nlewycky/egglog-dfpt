//! D-C: a pressure-aware materials layer, validated against a frozen literature
//! reference (a stand-in for a live Quantum-ESPRESSO run; the plan allows either).
//!
//! A material's superconductivity has two sides the system must weigh together:
//!   - electron-phonon coupling -> Tc (Allen-Dynes), and
//!   - DYNAMICAL STABILITY, which for the high-Tc hydrides requires pressure: the
//!     soft phonon mode goes imaginary (ω² < 0) below a critical pressure, so the
//!     structure decomposes at low pressure.
//!
//! The end goal of the whole project — a room-temperature **low-pressure**
//! superconductor (usable as wiring / on-chip) — lives at the (high λ, high ω_log,
//! LOW p_critical) corner. That corner is empty today, and this layer lets the
//! constraint search show *why*: room temperature forces a hydrogen network, which
//! is dynamically stable only under high pressure.

/// A candidate material: its electron-phonon parameters and the pressure at which
/// its lattice becomes dynamically stable.
pub struct Material {
    pub name: &'static str,
    pub lambda: f64,
    pub mu: f64,
    pub omega_log: f64,
    /// Critical pressure (GPa) for dynamical stability: the soft mode is imaginary
    /// (ω² < 0) below it. Ambient-stable materials have `p_critical = 0`.
    pub p_critical: f64,
    /// Measured Tc (K) — the frozen reference the model is validated against
    /// (`NaN` for a hypothetical design target with no measurement).
    pub reference_tc: f64,
}

impl Material {
    /// Diagonal phonon spectrum `ω²` at pressure `p` (GPa): the soft mode crosses
    /// zero at `p_critical` (imaginary below, real above); two stiff modes stay
    /// positive. Fed to `dyn_stability` so the *real* backend kernel decides
    /// stability (the smallest eigenvalue is the soft mode).
    pub fn phonon_omega2(&self, p: f64) -> [f64; 3] {
        [p - self.p_critical, 3.0, 5.0]
    }
}

/// Frozen reference: measured electron-phonon parameters, Tc, and synthesis
/// pressures from the literature (Pb, MgB2; H3S Drozdov 2015 ~203 K @ ~155 GPa;
/// LaH10 Somayazulu/Drozdov 2019 ~250 K @ ~150–170 GPa), plus one hypothetical
/// design target (`H-network`) from the room-temperature inversion — NOT a real
/// material; it marks the (room-temp, but still high-pressure) corner.
pub const REFERENCE: &[Material] = &[
    Material { name: "Pb",        lambda: 1.55, mu: 0.10, omega_log: 61.26,  p_critical: 0.0,   reference_tc: 7.2 },
    Material { name: "MgB2",      lambda: 0.87, mu: 0.10, omega_log: 708.0,  p_critical: 0.0,   reference_tc: 39.0 },
    Material { name: "H3S",       lambda: 2.00, mu: 0.10, omega_log: 1412.0, p_critical: 155.0, reference_tc: 203.0 },
    Material { name: "LaH10",     lambda: 2.20, mu: 0.10, omega_log: 1634.0, p_critical: 150.0, reference_tc: 250.0 },
    Material { name: "H-network", lambda: 1.90, mu: 0.10, omega_log: 2500.0, p_critical: 200.0, reference_tc: f64::NAN },
];
