//! D-E E3: cross-session persistence of the quality cache.
//!
//! The content-addressed store accumulates expensive solve results within a run; this
//! lets that knowledge **survive across runs**. We serialize each cached
//! `(SemanticId, Quality, Handle)` row together with the handle's full tensor data,
//! and on reload re-inject the tensors under their original content ids — so a later
//! session that re-derives the same physics gets a cache hit instead of recomputing.
//! Hand-rolled little-endian binary (no serde dep), matching the crate's style.

use crate::quality::QualityCache;
use crate::types::{Kind, Level, Quality};
use crate::CpuBackend;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"DFPTQC01";

/// Serialize the quality cache (and the tensor data it references) to `path`.
pub fn save_quality_cache(
    cache: &QualityCache,
    backend: &CpuBackend,
    path: impl AsRef<Path>,
) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(MAGIC)?;
    let rows: Vec<_> = cache.iter().collect();
    w.write_all(&(rows.len() as u64).to_le_bytes())?;
    for (sem, q, h) in rows {
        let (r, c, re, im) = backend.read_tensor(&h).map_err(io_err)?;
        w.write_all(&sem.to_le_bytes())?;
        w.write_all(&q.cutoff.to_le_bytes())?;
        w.write_all(&q.kmesh.to_le_bytes())?;
        w.write_all(&q.tol_level.to_le_bytes())?;
        w.write_all(&[h.kind as u8])?;
        w.write_all(&h.id.to_le_bytes())?;
        w.write_all(&(r as u64).to_le_bytes())?;
        w.write_all(&(c as u64).to_le_bytes())?;
        for k in 0..r * c {
            w.write_all(&re[k].to_le_bytes())?;
            w.write_all(&im[k].to_le_bytes())?;
        }
    }
    w.flush()
}

/// Reload a quality cache from `path`, re-injecting every tensor into `backend`'s
/// arena under its original content id. After this, demanding a previously cached
/// `(SemanticId, Quality)` is served from cache with no kernel call.
pub fn load_quality_cache(backend: &mut CpuBackend, path: impl AsRef<Path>) -> io::Result<QualityCache> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a DFPT quality-cache file"));
    }
    let n = read_u64(&mut r)?;
    let mut cache = QualityCache::new();
    for _ in 0..n {
        let sem = read_u64(&mut r)?;
        let cutoff = read_u32(&mut r)?;
        let kmesh = read_u32(&mut r)?;
        let tol = read_u32(&mut r)?;
        let kind = Kind::from_u8(read_u8(&mut r)?)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad kind tag"))?;
        let id = read_u64(&mut r)?;
        let rows = read_u64(&mut r)? as usize;
        let cols = read_u64(&mut r)? as usize;
        let n_el = rows * cols;
        let (mut re, mut im) = (vec![0.0; n_el], vec![0.0; n_el]);
        for k in 0..n_el {
            re[k] = read_f64(&mut r)?;
            im[k] = read_f64(&mut r)?;
        }
        let h = backend.inject(id, kind, Level(tol), rows, cols, &re, &im);
        cache.insert(sem, Quality::new(cutoff, kmesh, tol), h);
    }
    Ok(cache)
}

fn io_err(e: crate::BackendError) -> io::Error {
    io::Error::new(io::ErrorKind::Other, format!("{e:?}"))
}
fn read_n<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    Ok(u64::from_le_bytes(read_n(r)?))
}
fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_le_bytes(read_n(r)?))
}
fn read_u8(r: &mut impl Read) -> io::Result<u8> {
    Ok(read_n::<1>(r)?[0])
}
fn read_f64(r: &mut impl Read) -> io::Result<f64> {
    Ok(f64::from_le_bytes(read_n(r)?))
}
