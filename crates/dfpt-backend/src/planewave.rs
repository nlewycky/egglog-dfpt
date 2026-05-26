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

    /// QE's `nl`/`igk` scatter map: the linear index of each basis G in the dense
    /// row-major `(N1,N2,N3)` FFT box, `(n1 mod N1)·N2·N3 + (n2 mod N2)·N3 + (n3 mod N3)`.
    /// Aligned with the basis order. **Injective iff the box is large enough** (each
    /// `Nᵢ ≥ 2·gmaxᵢ+1`); a smaller box folds two distinct G onto the same cell — the
    /// aliasing that silently corrupts a plane-wave calculation, which is exactly why
    /// the density FFT grid must hold the full `4·ecutwfc` sphere.
    pub fn fft_map(&self, dims: [usize; 3]) -> Vec<usize> {
        self.miller
            .iter()
            .map(|m| {
                let c: [usize; 3] = std::array::from_fn(|d| {
                    let nd = dims[d] as i64;
                    (((m[d] % nd) + nd) % nd) as usize
                });
                (c[0] * dims[1] + c[1]) * dims[2] + c[2]
            })
            .collect()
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

impl PlaneWaveBasis {
    /// The Seitz `{S|τ}` symmetry operator (QE `rotate_wfc` gauge) as an `npw×npw`
    /// matrix in this plane-wave basis, returned as `(re, im)` row-major for
    /// `dense_complex`. With `G' = S·G` (point op `S` an integer matrix on Miller
    /// indices) the action on coefficients is `c'(G') = e^{-i(k+G')·τ} c(G)`, i.e.
    ///   `U[j', j] = exp(-i·2π·(k + S·mⱼ)·τ)`   where `m_{j'} = S·mⱼ`,
    /// in the crystallographic convention `G·τ = 2π·(Miller · fractional)` (so `k` is
    /// in fractional/crystal coords and `τ` in fractional lattice units; the phase is
    /// independent of the cartesian reciprocal scaling). The **fractional-translation
    /// phase** is what distinguishes a nonsymmorphic glide/screw from a plain point op
    /// — dropping it (`τ = 0`) is the silent wrong-answer bug the Phase-4 guard catches.
    ///
    /// Requires the basis to be closed under `S` (true for a Γ-/little-group-symmetric
    /// cutoff sphere); any `G` whose image leaves the basis contributes no column.
    pub fn seitz_matrix(&self, s: [[i64; 3]; 3], tau: [f64; 3], k: [f64; 3]) -> (Vec<f64>, Vec<f64>) {
        let n = self.miller.len();
        let (mut re, mut im) = (vec![0.0; n * n], vec![0.0; n * n]);
        let index: std::collections::HashMap<[i64; 3], usize> =
            self.miller.iter().copied().enumerate().map(|(j, m)| (m, j)).collect();
        for (j, m) in self.miller.iter().enumerate() {
            let sm = [
                s[0][0] * m[0] + s[0][1] * m[1] + s[0][2] * m[2],
                s[1][0] * m[0] + s[1][1] * m[1] + s[1][2] * m[2],
                s[2][0] * m[0] + s[2][1] * m[1] + s[2][2] * m[2],
            ];
            if let Some(&jp) = index.get(&sm) {
                let arg = -2.0
                    * std::f64::consts::PI
                    * ((k[0] + sm[0] as f64) * tau[0]
                        + (k[1] + sm[1] as f64) * tau[1]
                        + (k[2] + sm[2] as f64) * tau[2]);
                re[jp * n + j] = arg.cos();
                im[jp * n + j] = arg.sin();
            }
        }
        (re, im)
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
