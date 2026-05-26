//! D-E E3: cross-run learning — persist the **SOUND** learned nogoods so a later
//! search starts already pruned, chipping away at a hard problem across many sessions.
//!
//! Only `CertClass::Sound` clauses are persisted. They prune permanently and provably
//! never over-prune (the search's `sound_clauses_never_over_prune` obligation), so it
//! is safe to trust them in a fresh run without re-deriving them. `Conjectural`
//! clauses are surrogate-based and must be re-validated by CEGAR every run, so they
//! are deliberately NOT persisted as facts — that would let an unverified guess
//! permanently prune a real solution.

use crate::theory::{CertClass, Lit};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"DFPTNG01";

/// Persist the sound clauses from `cores` (e.g. `CdclSearch::nogood_cores()`) to disk.
/// Conjectural clauses are filtered out.
pub fn save_nogoods(cores: &[(Vec<Lit>, CertClass)], path: impl AsRef<Path>) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(MAGIC)?;
    let sound: Vec<&Vec<Lit>> =
        cores.iter().filter(|(_, c)| *c == CertClass::Sound).map(|(core, _)| core).collect();
    w.write_all(&(sound.len() as u64).to_le_bytes())?;
    for core in sound {
        w.write_all(&(core.len() as u64).to_le_bytes())?;
        for l in core {
            w.write_all(&(l.feature as u64).to_le_bytes())?;
            w.write_all(&(l.value as u64).to_le_bytes())?;
        }
    }
    w.flush()
}

/// Load persisted sound nogood cores. Inject each into a fresh `CdclSearch` via
/// `inject_nogood(core, CertClass::Sound)` to start the next search pre-pruned.
pub fn load_nogoods(path: impl AsRef<Path>) -> io::Result<Vec<Vec<Lit>>> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a DFPT nogood file"));
    }
    let n = read_u64(&mut r)?;
    let mut out = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let len = read_u64(&mut r)?;
        let mut core = Vec::with_capacity(len as usize);
        for _ in 0..len {
            let feature = read_u64(&mut r)? as usize;
            let value = read_u64(&mut r)? as usize;
            core.push(Lit { feature, value });
        }
        out.push(core);
    }
    Ok(out)
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
