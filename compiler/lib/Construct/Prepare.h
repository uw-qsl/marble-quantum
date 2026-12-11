#pragma once

// The state a weighted family prepares. For a family Σ d:Range m. w(d)·p, PREP|0⟩ = S^(−1/2)·Σ_d √|w(d)|·|d⟩ on the
// family's register, S = Σ_d |w(d)|, so that the family is the LCU PREP† (Σ_d |d⟩⟨d| ⊗ p_d) PREP at α = S·α(p). The
// weights that load are a constant c times brackets that cut d to an interval [lo, hi), times at most one geometric
// factor r^d (exp(κ·d), or a closed positive base to the d). Uniform on the interval is U_n and the adder of lo;
// geometric is G_n(r) and the adder, restricted exactly to d < n. An empty interval (n = 0) writes nothing, since
// S = 0 already makes the family the zero matrix.

#include <optional>
#include <vector>

#include "Construct/Construction.h"

namespace marble::construct {

// The most values a band of weights may have to load as a table state, which costs one rotation (an R) per value.
inline constexpr std::uint64_t kMostBandValues = 1024;

struct StatePlan {
  math::XId lo;                   // the interval's first value
  math::XId count;                // n = max(0, hi − lo)
  std::optional<math::XId> ratio; // r of a geometric weight; none for a uniform one
  std::optional<math::XId> phase; // arg c, a global phase
  // A band that is no loading class (such as a convolution's Gaussian): its weights |w_d| for d = lo … lo + n − 1, as
  // closed numbers, since the interval, the extent and the weights read only the consts; its state is a table state
  std::vector<math::XId> table;
  // The forward state's amplitudes sgn(w_d)·√|w_d| where some weight is negative, putting the LCU's sign on one side:
  // PREP_R of them and PREP_L† of √|w_d|, so that ⟨0|PREP_L†·SELECT·PREP_R|0⟩ = Σ_d w_d U_d / S; empty where none is
  std::vector<math::XId> amplitudes;
  math::XId total;       // S
  select::Inventory own; // the prepare, its inverse and the phase; the register among the ancillas
};

// The plan of `weight`, a formula of the closed parameters and the family index `var` over `shape` (one component),
// under the families `env` outside it; nullopt where the weight is no loading class. failure() after a diagnostic.
mlir::FailureOr<std::optional<StatePlan>> loadingClass(MatchContext &cx, const normalize::Env &env, math::ExprId weight,
                                                       const std::string &var, ShapeType shape);

// PREP on `reg` (the family's register, w(m) qubits, |0⟩), or its inverse; the plan's global phase is written once by
// the caller (writePhase).
mlir::LogicalResult prepareState(LowerContext &lx, const StatePlan &plan, llvm::ArrayRef<circuit::Qubit> reg,
                                 bool inverse);

} // namespace marble::construct
