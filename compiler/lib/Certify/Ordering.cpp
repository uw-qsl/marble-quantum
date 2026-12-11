// Orders of polynomials in the parameters (Ordering.h).

#include "Certify/Ordering.h"

#include "Certify/Decided.h"
#include "Certify/Facts.h"
#include "Certify/Ring.h"

namespace marble::certify {

using math::PolyId;
using math::Rational;

std::optional<Thresholds> Ordering::atLeastZero(PolyId diff) {
  if (const std::optional<Rational> v = ctx_.constant_value(diff)) {
    return v->sign() >= 0 ? std::optional(Thresholds{}) : std::nullopt;
  }
  const auto decide = [&]() -> std::optional<Thresholds> {
    const mlir::FailureOr<bool> decided = q_.decidedNonnegative(comp_, env_, diff);
    if (mlir::succeeded(decided) && *decided) {
      return Thresholds{};
    }
    return leastFrom(ctx_, failures_, {diff}, {});
  };
  // kept only where it reads the parameters alone: the same question in every comprehension
  return parametersOnly(ctx_, diff) ? memo_.get(diff.value(), decide) : decide();
}

std::optional<Thresholds> Ordering::positive(PolyId p) {
  const std::optional<PolyId> less = ring_.sub(p, ctx_.constant(Rational(1)));
  return less ? atLeastZero(*less) : std::nullopt;
}

bool Ordering::always(PolyId diff) {
  const auto from = atLeastZero(diff);
  return from && from->empty();
}

std::optional<Span> Ordering::span(PolyId lower, PolyId upper, Thresholds &from) {
  const std::optional<PolyId> width = ring_.sub(upper, lower);
  const std::optional<PolyId> back = ring_.sub(lower, upper);
  if (!width || !back) {
    return std::nullopt;
  }
  if (const auto where = atLeastZero(*width)) {
    from = laterOf(std::move(from), *where);
    return Span::filled;
  }
  if (const auto where = atLeastZero(*back)) {
    from = laterOf(std::move(from), *where);
    return Span::empty;
  }
  return std::nullopt;
}

std::optional<Ordering::Interval> Ordering::intersect(const std::vector<PolyId> &lowers,
                                                      const std::vector<PolyId> &uppers, Thresholds &from) {
  const std::optional<PolyId> lower = extreme(lowers, true, from);
  const std::optional<PolyId> upper = extreme(uppers, false, from);
  const std::optional<Span> kind = lower && upper ? span(*lower, *upper, from) : std::nullopt;
  return kind ? std::optional(Interval{.span = *kind, .lower = *lower, .upper = *upper}) : std::nullopt;
}

std::optional<PolyId> Ordering::extreme(const std::vector<PolyId> &candidates, bool greatest, Thresholds &from) {
  PolyId best = candidates.front();
  for (const PolyId c : candidates) {
    const std::optional<PolyId> diff = greatest ? ring_.sub(c, best) : ring_.sub(best, c);
    const std::optional<PolyId> back = greatest ? ring_.sub(best, c) : ring_.sub(c, best);
    if (!diff || !back) {
      return std::nullopt;
    }
    if (const auto where = atLeastZero(*back)) { // best already beyond c
      from = laterOf(std::move(from), *where);
      continue;
    }
    const auto where = atLeastZero(*diff);
    if (!where) {
      return std::nullopt;
    }
    from = laterOf(std::move(from), *where);
    best = c;
  }
  return best;
}

} // namespace marble::certify
