#pragma once

// The paths equal answers by (Canonical.cpp): four fast paths, each exact only where its own representation decides as
// canonical forms do, ahead of the reference, the canonical forms compared. Read by equal's check of its fast paths
// (FastPathChecks.h) and by the differential tests of each path.

#include <cstdint>
#include <expected>
#include <string_view>

#include "marble/math/Context.h"
#include "marble/math/Formula.h"
#include "marble/math/Scope.h"

namespace marble::math::detail {

enum class EqualPath : std::uint8_t {
  same_factors,        // the same factors with the same multiplicities: equal
  point,               // values that differ at a point of the scope (PointValues.h): unequal
  product_past_number, // a product proved past a number by its factors' ranges: unequal
  normal_products,     // equal normal products (FactoredProducts.h): equal
  comparison_products, // comparison products read by their predicates and weights (Reads.cpp): either
  canonical_forms,     // the reference
};
std::string_view path_name(EqualPath path);

// equal's answer and the path that gave it; `cancelled` where the two shared summands that were taken out first.
struct EqualAnswer {
  bool equal = false;
  EqualPath path = EqualPath::canonical_forms;
  bool cancelled = false;
};
// equal without the check of its fast paths, metered as equal is.
std::expected<EqualAnswer, Error> equal_answer(Context &ctx, Formulas &formulas, ExprId a, ExprId b,
                                               const Scope &scope = {});
// The reference alone: the canonical forms of a and b compared, as scalars where their sorts differ, metered.
std::expected<bool, Error> equal_canonical_forms(Context &ctx, Formulas &formulas, ExprId a, ExprId b,
                                                 const Scope &scope = {});

} // namespace marble::math::detail
