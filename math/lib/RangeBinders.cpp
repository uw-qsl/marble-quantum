// Range analysis (Interval.h): the rules of the leaves that read the scope and the program's declarations: a
// variable, an index sum over a shape, an index table's lookup. The driver is Ranges.cpp.

#include <algorithm>
#include <array>

#include "CanonicalRequests.h"
#include "Canonicalizer.h"
#include "Predicates.h"

namespace marble::math::detail {

std::expected<std::optional<Interval>, Error> Ranges::variable(const Formula &f) {
  std::span<const PolyId> extents;
  if (f.bound > 0) {
    if (f.bound > binders_.size()) {
      return std::nullopt;
    }
    extents = binders_[binders_.size() - f.bound];
  } else {
    const Scope::Variable *found = scope_.find(f.name);
    if (found == nullptr) {
      return std::nullopt;
    }
    extents = found->extents;
  }
  std::optional<PolyId> extent;
  if (f.path.empty() && extents.size() == 1) {
    extent = extents[0];
  } else if (f.path.size() == 1 && f.path[0] >= 1 && f.path[0] <= extents.size()) {
    extent = extents[f.path[0] - 1];
  }
  if (!extent.has_value()) {
    return std::nullopt;
  }
  return Interval{.lo = PolyId(0), .hi = less_one(*extent)};
}

// An index sum over a shape of |shape| indices: [|shape| lo, |shape| hi], the body's range with its variable bound.
Ranges::Step<Ranges::Range> Ranges::sum(const Formula &f) {
  MARBLE_CO_TRY(shape, (co_await visit(&Ranges::extents, this, std::span<const ExprId>(f.shape))));
  if (!shape.has_value()) {
    co_return std::nullopt;
  }
  PolyId count = ctx_.constant(Rational(1));
  for (const PolyId extent : *shape) {
    MARBLE_CO_ASSIGN_OR_RETURN(count, mul(count, extent));
  }
  enter(*shape);
  std::expected<Range, Error> body = co_await range_of(f.args[0]);
  leave();
  if (!body.has_value() || !body->has_value()) {
    co_return body;
  }
  MARBLE_CO_TRY(lo, mul(count, (*body)->lo));
  MARBLE_CO_TRY(hi, mul(count, (*body)->hi));
  const Form counted = poly_form(count);
  co_return Interval{.lo = lo,
                     .hi = hi,
                     .lo_form = join(FormulaOp::mul, {counted, end_form(**body, false)}),
                     .hi_form = join(FormulaOp::mul, {counted, end_form(**body, true)})};
}

// An index table's lookup: the least and greatest of its entries, widened to include 0 when the index's range
// reaches outside the table's shape (a lookup outside is 0). Unknown for a table the Context does not declare.
Ranges::Step<Ranges::Range> Ranges::lookup(const Formula &f) {
  const Table *table = find_table(ctx_, f.name);
  if (table == nullptr || table->sort != Sort::index || table->shape.size() != f.args.size()) {
    co_return std::nullopt;
  }
  std::optional<PolyId> lo = extreme(table->entries, End::least);
  std::optional<PolyId> hi = extreme(table->entries, End::greatest);
  if (!lo.has_value() || !hi.has_value()) {
    co_return std::nullopt;
  }
  bool inside = true;
  for (std::size_t i = 0; i < f.args.size() && inside; ++i) {
    MARBLE_CO_TRY(r, (co_await range_of(f.args[i])));
    inside =
        r.has_value() && nonneg(r->lo) == Tri::true_ && nonneg(minus(less_one(table->shape[i]), r->hi)) == Tri::true_;
  }
  if (!inside) {
    const std::array lows = {*lo, PolyId(0)};
    const std::array highs = {*hi, PolyId(0)};
    lo = extreme(lows, End::least);
    hi = extreme(highs, End::greatest);
    if (!lo.has_value() || !hi.has_value()) {
      co_return std::nullopt;
    }
  }
  co_return Interval{.lo = *lo, .hi = *hi};
}

} // namespace marble::math::detail
