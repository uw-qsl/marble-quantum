#pragma once

#include "marble/math/Views.h"
#include "llvm/ADT/MapVector.h"

namespace marble::math::detail {

// The factors of a product with their exact multiplicities, in first-seen order.
using ProductFactors = llvm::SmallMapVector<std::uint32_t, Integer, 4>;
struct WrittenFactors {
  std::vector<ExprId> leaves;
  bool expandsSharedSubformula = false;
};
std::expected<ProductFactors, Error> count_product_factors(const Context &ctx, Formulas &formulas, ExprId product,
                                                           WrittenFactors *written = nullptr,
                                                           std::size_t *operandSlots = nullptr);

} // namespace marble::math::detail
