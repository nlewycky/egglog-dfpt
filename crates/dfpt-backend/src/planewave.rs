//! D-C C1/C2: a real plane-wave basis with **QE conventions**.
//!
//! The single most common silent bug at the DFT boundary is the cutoff convention.
//! Quantum ESPRESSO works in **Rydberg atomic units** where ℏ²/2m = 1, so a plane
//! wave's kinetic energy is `|k+G|²` (in Ry, with `k+G` in bohr⁻¹) — **not**
//! `½|k+G|²`. A wavefunction G is kept when `|k+G|² ≤ ecutwfc`; the charge density
//! uses `|G|² ≤ ecutrho = 4·ecutwfc`. Getting the factor of ½ or the 4× wrong gives a
//! basis of the wrong size and a silently wrong answer — so we pin the basis size
//! against a real `pw.x` run (see `tests/planewave_qe.rs`).

/// A plane-wave basis: the reciprocal-lattice vectors `G = Σ nᵢ bᵢ` (with their
/// integer Miller indices) kept under a kinetic-energy cutoff at a given `k`.
#[derive(Clone, Debug)]
pub struct PlaneWaveBasis {
    /// Reciprocal lattice vectors `b₁, b₂, b₃` in bohr⁻¹ (cartesian).
    pub recip: [[f64; 3]; 3],
    /// Integer Miller indices `(n₁, n₂, n₃)` of each kept G.
    pub miller: Vec<[i64; 3]>,
    /// Cartesian `k+G` in bohr⁻¹, aligned with `miller`.
    pub kpg: Vec<[f64; 3]>,
}

fn lin(recip: &[[f64; 3]; 3], n: [i64; 3]) -> [f64; 3] {
    let mut g = [0.0; 3];
    for (i, &ni) in n.iter().enumerate() {
        for d in 0..3 {
            g[d] += ni as f64 * recip[i][d];
        }
    }
    g
}

impl PlaneWaveBasis {
    /// Build the basis of all `G` with `|k+G|² ≤ ecut_ry` (QE Rydberg convention).
    /// `recip` are the reciprocal vectors in bohr⁻¹; `k` is the crystal momentum in
    /// bohr⁻¹ (cartesian).
    pub fn new(recip: [[f64; 3]; 3], k: [f64; 3], ecut_ry: f64) -> Self {
        // Search radius in Miller indices: |n·b| can be as small as the shortest b,
        // so bound n by ecut / shortest-|b|, with slack.
        let bmin = (0..3)
            .map(|i| dot(recip[i], recip[i]).sqrt())
            .fold(f64::INFINITY, f64::min);
        let kmax = (ecut_ry.sqrt() + dot(k, k).sqrt()) / bmin;
        let nb = kmax.ceil() as i64 + 1;

        let mut miller = Vec::new();
        let mut kpg = Vec::new();
        for n1 in -nb..=nb {
            for n2 in -nb..=nb {
                for n3 in -nb..=nb {
                    let g = lin(&recip, [n1, n2, n3]);
                    let kg = [k[0] + g[0], k[1] + g[1], k[2] + g[2]];
                    if dot(kg, kg) <= ecut_ry + 1e-9 {
                        miller.push([n1, n2, n3]);
                        kpg.push(kg);
                    }
                }
            }
        }
        PlaneWaveBasis { recip, miller, kpg }
    }

    pub fn len(&self) -> usize {
        self.miller.len()
    }

    pub fn is_empty(&self) -> bool {
        self.miller.is_empty()
    }

    /// Kinetic energies `|k+G|²` (Ry) of each basis function — the diagonal of the
    /// kinetic operator in the plane-wave basis.
    pub fn kinetic(&self) -> Vec<f64> {
        self.kpg.iter().map(|kg| dot(*kg, *kg)).collect()
    }

    /// The **tight minimal** FFT box that holds every G without aliasing: per axis
    /// `2·max|nᵢ|+1`, rounded up to the next QE-allowed dimension. (QE's `grid_set`
    /// instead estimates the dimension from the cutoff sphere projected onto each axis,
    /// which can pad one element larger for safety — e.g. 16 where the tight minimum is
    /// 15 — but both grids represent the same G-vectors. The convention pinned exactly
    /// against QE is the [`len`](Self::len) G-count, not this heuristic box size.)
    pub fn fft_dims(&self) -> [usize; 3] {
        let mut nmax = [0i64; 3];
        for m in &self.miller {
            for d in 0..3 {
                nmax[d] = nmax[d].max(m[d].abs());
            }
        }
        std::array::from_fn(|d| good_fft_dim((2 * nmax[d] + 1) as usize))
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Smallest QE-allowed FFT dimension ≥ `n`. QE (with FFTW) allows only dimensions
/// whose prime factors are 2, 3, 5 — no 7 or 11 (`fft_support.f90::allowed`).
pub fn good_fft_dim(n: usize) -> usize {
    (n..).find(|&m| is_allowed_fft(m)).unwrap()
}

/// QE's FFTW `allowed`: factors must be drawn only from {2, 3, 5}.
fn is_allowed_fft(mut m: usize) -> bool {
    for p in [2, 3, 5] {
        while m % p == 0 {
            m /= p;
        }
    }
    m == 1
}
