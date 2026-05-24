// Matrix-free Sternheimer solve:  (H - eps) |dpsi> = -P_c |b>,
// solved in the conduction subspace via the deflated operator
//   A = P_c (H - eps) P_c + P_v ,   P_v = psi psi^H ,  P_c = I - P_v.
// A is Hermitian and (for eps = an occupied eigenvalue with the conduction
// block of H-eps positive definite) positive definite, so we use Eigen's
// matrix-free ConjugateGradient. This is the central "linear solving kernel":
// H is applied as an operator (a dense matmul in the toy; an FFT apply in the
// real backend), never inverted.
//
// Eigen's iterative solvers require the operator to be a real EigenBase
// subclass with a specialized internal::traits and a generic_product_impl
// (you cannot pass a lambda) — that boilerplate is below.
#include "arena.h"
#include "dfpt_kernels.h"

#include <Eigen/Eigenvalues>
#include <Eigen/IterativeLinearSolvers>

using namespace dfpt;

namespace {
// The deflated Sternheimer operator applied matrix-free:
//   A x = P_c (H - eps) P_c x + P_v x ,  P_v = psi psi^H,  P_c = I - P_v.
// Shared by the iterative solver, the verified-residual check, and the
// lambda_min materialization for the certificate.
Eigen::VectorXcd applyA(const Mat& H, const Mat& psi, double eps,
                        const Eigen::VectorXcd& x) {
  Eigen::VectorXcd Pv_x = psi * (psi.adjoint() * x);  // P_v x
  Eigen::VectorXcd Pc_x = x - Pv_x;                    // P_c x
  Eigen::VectorXcd t = H * Pc_x - eps * Pc_x;          // (H - eps) P_c x
  Eigen::VectorXcd Pc_t = t - psi * (psi.adjoint() * t);
  return Pc_t + Pv_x;
}
}  // namespace

class SternheimerOp;

namespace Eigen {
namespace internal {
// Borrow the trait shape of a sparse complex matrix; the product is custom.
template <>
struct traits<SternheimerOp>
    : public Eigen::internal::traits<Eigen::SparseMatrix<dfpt::Cd>> {};
}  // namespace internal
}  // namespace Eigen

class SternheimerOp : public Eigen::EigenBase<SternheimerOp> {
 public:
  typedef dfpt::Cd Scalar;
  typedef double RealScalar;
  typedef int StorageIndex;
  enum {
    ColsAtCompileTime = Eigen::Dynamic,
    MaxColsAtCompileTime = Eigen::Dynamic,
    IsRowMajor = false,
  };

  // Bare pointers into the arena: the occupied states (for P_c/P_v) and H must
  // be kept live by Rust (their ManagedTensor guards) for the solve's duration.
  const Mat* H = nullptr;
  const Mat* psi = nullptr;  // n x m orthonormal occupied columns
  double eps = 0.0;
  Eigen::Index n = 0;

  Eigen::Index rows() const { return n; }
  Eigen::Index cols() const { return n; }

  template <typename Rhs>
  Eigen::Product<SternheimerOp, Rhs, Eigen::AliasFreeProduct> operator*(
      const Eigen::MatrixBase<Rhs>& x) const {
    return Eigen::Product<SternheimerOp, Rhs, Eigen::AliasFreeProduct>(*this, x.derived());
  }
};

namespace Eigen {
namespace internal {
template <typename Rhs>
struct generic_product_impl<SternheimerOp, Rhs, SparseShape, DenseShape, GemvProduct>
    : generic_product_impl_base<SternheimerOp, Rhs,
                                generic_product_impl<SternheimerOp, Rhs>> {
  typedef typename Product<SternheimerOp, Rhs>::Scalar Scalar;

  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const SternheimerOp& op, const Rhs& x,
                            const Scalar& alpha) {
    // dst += alpha * (A x), with A = P_c (H - eps) P_c + P_v.
    Eigen::VectorXcd xc = x;
    dst += alpha * applyA(*op.H, *op.psi, op.eps, xc);
  }
};
}  // namespace internal
}  // namespace Eigen

extern "C" {

SolveReport dfpt_sternheimer_solve(void* arena, uint64_t id, uint64_t H_id,
                                   double eps, uint64_t b_id, uint64_t psi_id,
                                   double lambda_min_lower, double tol,
                                   long long max_iter) {
  SolveReport rep{DFPT_NOT_CONVERGED, 0, 0.0, -1.0, -1.0, -1.0};
  Arena* ar = static_cast<Arena*>(arena);
  Mat *H = ar->get(H_id), *b = ar->get(b_id), *psi = ar->get(psi_id);
  if (!H || !b || !psi) {
    rep.status = DFPT_MISSING_OPERAND;
    return rep;
  }
  const Eigen::Index n = H->rows();
  if (H->cols() != n || b->rows() != n || b->cols() != 1 || psi->rows() != n) {
    rep.status = DFPT_DIM_MISMATCH;
    return rep;
  }

  // rhs = -P_c b
  Eigen::VectorXcd bv = b->col(0);
  Eigen::VectorXcd rhs = -(bv - (*psi) * (psi->adjoint() * bv));

  SternheimerOp op;
  op.H = H;
  op.psi = psi;
  op.eps = eps;
  op.n = n;

  Eigen::ConjugateGradient<SternheimerOp, Eigen::Lower | Eigen::Upper,
                           Eigen::IdentityPreconditioner>
      cg;
  cg.setTolerance(tol);
  cg.setMaxIterations(max_iter);
  cg.compute(op);
  Eigen::VectorXcd x = cg.solve(rhs);

  rep.iterations = static_cast<long long>(cg.iterations());
  rep.residual = cg.error();
  rep.status = (cg.info() == Eigen::Success) ? DFPT_OK : DFPT_NOT_CONVERGED;

  // ---- a-posteriori certificate (D5b), fully matrix-free ----
  // Verified residual: r = A x - rhs via one matrix-free A-apply — the operator
  // is never formed. This norm is itself a rigorous quantity.
  Eigen::VectorXcd r = applyA(*H, *psi, eps, x) - rhs;
  rep.residual_verified = r.norm();
  // For SPD A,  ||x - x*|| = ||A^{-1} r|| <= ||r|| / lambda_min(A). A *rigorous*
  // bound needs a rigorous lower bound on lambda_min — physically the spectral gap
  // (conduction floor minus eps).
  double lmin = lambda_min_lower;
  if (lmin <= 0.0) {
    // B1 — SELF-CERTIFY: no caller-supplied gap, so derive lambda_min by forming the
    // deflated operator A = P_c(H-eps)P_c + P_v and taking its smallest eigenvalue.
    // Forming A is an O(n^3) *certificate* cost, separate from the matrix-free solve;
    // for large systems a matrix-free verified-Lanczos lower bound replaces this
    // (the remaining hard step). The bound is now produced without trusting a caller.
    const Eigen::Index n = H->rows();
    const Mat Pv = (*psi) * psi->adjoint();
    const Mat Pc = Mat::Identity(n, n) - Pv;
    const Mat A = Pc * ((*H) - eps * Mat::Identity(n, n)) * Pc + Pv;
    Eigen::SelfAdjointEigenSolver<Mat> es(A);
    if (es.info() == Eigen::Success) lmin = es.eigenvalues()(0);
  }
  if (lmin > 0.0) {  // SPD: a valid a-posteriori bound exists
    rep.lambda_min = lmin;
    rep.error_bound = rep.residual_verified / lmin;
  }

  Mat xm = x;
  ar->put(id, std::move(xm));
  return rep;
}

}  // extern "C"
