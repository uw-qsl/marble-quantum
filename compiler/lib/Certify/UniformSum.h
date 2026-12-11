#pragma once

#include <array>
#include <optional>

#include "Certify/Failures.h"
#include "Normalize/Queries.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::certify {

// Closed sums of entries that the polynomial witness reader cannot sum.
// For a diagonal, both input indices denote the same coordinate.
class UniformSum {
public:
  UniformSum(math::ExactExprs &exact, normalize::Queries &queries, Failures &failures, const normalize::Term &term,
             const normalize::Env &env, const math::Names &names, std::array<math::XId, 2> extents, bool diagonal)
      : x_(exact), queries_(queries), failures_(failures), term_(term), env_(env), names_(names), extents_(extents),
        diagonal_(diagonal) {}

  std::optional<math::XId> sum(math::ExprId expression);

private:
  [[nodiscard]] std::optional<std::size_t> axis(math::ExprId expression) const;
  std::optional<math::XId> orderMask(const math::Formula &formula);
  std::optional<math::XId> indexSum(const math::Formula &formula);
  std::optional<math::XId> bitSum(math::ExprId expression);
  std::optional<math::XId> tableSum(const math::Formula &formula);
  using Step = TraversalFrame<math::ExprId, std::optional<math::XId>>;
  Step sumStep(math::ExprId expression);

  math::XId copies(std::size_t axis);
  math::XId count();
  math::XId chooseTwo(math::XId n);
  math::XId nonnegative(math::XId n);
  math::XId ones(math::XId extent, math::XId halfPeriod);

  math::ExactExprs &x_;
  normalize::Queries &queries_;
  Failures &failures_;
  const normalize::Term &term_;
  const normalize::Env &env_;
  const math::Names &names_;
  std::array<math::XId, 2> extents_;
  bool diagonal_;
  llvm::DenseMap<std::uint32_t, std::optional<math::XId>> sums_;
};

} // namespace marble::certify
