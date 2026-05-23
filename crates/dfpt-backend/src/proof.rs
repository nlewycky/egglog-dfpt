//! The proof object (D5): a derived quantity *is* its derivation. [`ProofNode`] is
//! the provenance DAG rooted at a handle, each node carrying its value (from the
//! store) and the certificates attached along it (convergence, a-posteriori error
//! bounds, eigenvalue inclusions, the Tc regime tag). This is the machine substrate
//! Phase 8b consumes; the human-readable chain is a thin `format()` *view* of the
//! same object, not separate logic.

use crate::{ScalarSummary, TcRegime};

/// The certificates attached to a node — D5b's certificate gradient made concrete.
/// All optional: a node has only those its kernel produced.
#[derive(Clone, Copy, Debug, Default)]
pub struct Certificate {
    /// A backend-decided convergence fact (SCF / Sternheimer loop).
    pub converged: Option<bool>,
    /// Certified a-posteriori solution-error bound `‖x − x*‖₂` (D5b).
    pub error_bound: Option<f64>,
    /// Certified eigenvalue-inclusion radius `|λ_exact − λ|` (Bauer-Fike).
    pub eig_inclusion: Option<f64>,
    /// The Tc derivation regime → the clause class this value can carry (Phase 7).
    pub regime: Option<TcRegime>,
}

impl Certificate {
    pub fn is_empty(&self) -> bool {
        self.converged.is_none()
            && self.error_bound.is_none()
            && self.eig_inclusion.is_none()
            && self.regime.is_none()
    }
}

/// A node of the provenance DAG: the operator that produced the handle, its value,
/// its certificates, and its operands (children). Rendered as a tree; shared
/// sub-derivations are re-expanded (fine for the small toy DAGs).
#[derive(Clone, Debug)]
pub struct ProofNode {
    pub id: u64,
    /// The kernel/operator symbol (e.g. `allen_dynes_h`, `weighted_reduce`), or the
    /// leaf kernel (`scalar`, `dense`, …).
    pub op: String,
    /// A registered leaf label (e.g. `chi0`), if this handle is a named input.
    pub label: Option<String>,
    pub value: ScalarSummary,
    pub certificate: Certificate,
    pub children: Vec<ProofNode>,
}

impl ProofNode {
    /// The display name: a registered label if present, else the operator symbol.
    pub fn name(&self) -> &str {
        self.label.as_deref().unwrap_or(&self.op)
    }

    fn cert_suffix(&self) -> String {
        let c = &self.certificate;
        let mut s = String::new();
        if let Some(r) = c.regime {
            s.push_str(if r.is_sound() { " [regime: sound]" } else { " [regime: conjectural]" });
        }
        if c.converged == Some(true) {
            s.push_str(" [converged]");
        }
        if let Some(e) = c.error_bound {
            s.push_str(&format!(" [err<={e:.1e}]"));
        }
        if let Some(i) = c.eig_inclusion {
            s.push_str(&format!(" [incl<={i:.1e}]"));
        }
        s
    }

    /// Indented-tree rendering of the whole proof object (the machine view, still
    /// readable by a person).
    pub fn render(&self) -> String {
        let mut s = String::new();
        self.render_into(&mut s, 0);
        s
    }

    fn render_into(&self, s: &mut String, depth: usize) {
        for _ in 0..depth {
            s.push_str("  ");
        }
        s.push_str(&format!("{} = {:.2}{}\n", self.name(), self.value.real, self.cert_suffix()));
        for ch in &self.children {
            ch.render_into(s, depth + 1);
        }
    }

    /// Human "because" chain (D5's "Tc < 40 because λ = … because …" view). A node
    /// with one operand reads as a linear chain; a node with several reads as
    /// `X because (A …, and B …, and C …)` — covering **every** branch rather than
    /// silently following one (which would misrepresent a multi-operand derivation).
    /// Note: this is the *complete* narration, not a salience-ranked one — choosing a
    /// single "most responsible" branch is a focusing heuristic (with a correctness
    /// cost) deferred to the deepening plan; correctness/completeness comes first.
    pub fn because_chain(&self) -> String {
        let mut s = self.head();
        match self.children.as_slice() {
            [] => {}
            [c] => {
                s.push_str(" because ");
                s.push_str(&c.because_chain());
            }
            cs => {
                let inner: Vec<String> = cs.iter().map(|c| c.because_chain()).collect();
                s.push_str(&format!(" because ({})", inner.join(", and ")));
            }
        }
        s
    }

    /// The node's own term: `name = value` plus the regime tag, if any.
    fn head(&self) -> String {
        let mut p = format!("{} = {:.2}", self.name(), self.value.real);
        if let Some(r) = self.certificate.regime {
            p.push_str(if r.is_sound() { " (sound)" } else { " (conjectural)" });
        }
        p
    }
}
