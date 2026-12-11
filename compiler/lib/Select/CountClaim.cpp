#include "Select/CountClaim.h"

#include <algorithm>
#include <format>

namespace marble::select {

CountClaim CountClaim::jointly(std::span<const CountClaim> claims) {
  ExactCountWhere where;
  for (const CountClaim &claim : claims) {
    if (claim.boundAtEverySize()) {
      return CountBound{};
    }
    if (const auto *conditional = std::get_if<ExactCountWhere>(&claim.claim_)) {
      for (const math::XId condition : conditional->conditions) {
        if (!std::ranges::contains(where.conditions, condition)) { // a leaf shared by two parts is one condition
          where.conditions.push_back(condition);
        }
      }
    }
  }
  if (where.conditions.empty()) {
    return ExactCount{};
  }
  return where;
}

std::expected<CountClaimAtSize, math::Error> CountClaim::at(math::ExactExprs &x, const math::Names &names) const {
  if (std::holds_alternative<ExactCount>(claim_)) {
    return ExactCount{};
  }
  if (std::holds_alternative<CountBound>(claim_)) {
    return CountBound{};
  }
  for (const math::XId condition : std::get<ExactCountWhere>(claim_).conditions) {
    const std::expected<math::XId, math::Error> value = x.at(condition, names);
    if (!value && math::implementation_fault(value.error().code)) {
      return std::unexpected(value.error());
    }
    // no number at this size (a budget refused its work, or its host function gave nothing): not shown exact
    const std::optional<math::Rational> holds = value ? x.rational(*value) : std::nullopt;
    if (!holds || holds->is_zero()) {
      return CountBound{};
    }
    if (*holds != math::Rational(1)) {
      return math::internal_error(
          std::format("a lemma's condition for exact counts is {} at a size, not 0 or 1", holds->text()));
    }
  }
  return ExactCount{};
}

} // namespace marble::select
