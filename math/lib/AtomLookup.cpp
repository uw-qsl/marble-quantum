// The atom table's entry for lookups (AtomTable.cpp has the table): between the least and the greatest of the table's
// entries, all constants, and 0 too unless every index is decided inside the table's shape (a lookup outside is 0).

#include <algorithm>
#include <utility>

#include "AtomEntries.h"
#include "Predicates.h"
#include "Store.h"

namespace marble::math::detail {
namespace {

// The least and the greatest of a table's entries, when there are some and all are constants. Computed and charged
// once per Context, so that each lookup's bound does not read every entry again.
std::expected<std::optional<std::pair<Rational, Rational>>, Error> table_extremes(Context &ctx, const Table &table,
                                                                                  Meter &meter) {
  auto &memo = ctx.store().table_extremes;
  if (const auto found = memo.find(table.name); found != memo.end()) {
    return found->second;
  }
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(table.entries.size()) * kIdInsertOps, "a table's entries"));
  std::optional<std::pair<Rational, Rational>> out;
  for (const PolyId entry : table.entries) {
    const std::optional<Rational> value = ctx.constant_value(entry);
    if (!value.has_value()) {
      out.reset();
      break;
    }
    out = out.has_value() ? std::pair(std::min(out->first, *value), std::max(out->second, *value))
                          : std::pair(*value, *value);
  }
  memo.memoize(table.name, out);
  return out;
}

} // namespace

// The least or greatest constant entry of t's table, widened to 0 unless every index is decided inside the shape.
Step<std::optional<PolyId>> lookup_end(const Asking &a, const Symbol &t, End end) {
  const Table *table = find_table(a.ctx, t.name);
  if (table == nullptr || table->shape.size() != t.args.size()) {
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(range, table_extremes(a.ctx, *table, a.meter));
  if (!range.has_value()) {
    co_return std::nullopt;
  }
  Rational extreme = end == End::low ? range->first : range->second;
  for (std::size_t k = 0; k < t.args.size(); ++k) {
    MARBLE_CO_TRY(last, sub_within(a.ctx, table->shape[k], constant(a.ctx, 1), &a.meter));
    MARBLE_CO_TRY(above, (co_await at_least(a, t.args[k], kZero)));
    bool below = false;
    if (above) {
      MARBLE_CO_ASSIGN_OR_RETURN(below, (co_await at_least(a, last, t.args[k])));
    }
    if (!below) { // a lookup outside is 0
      extreme = end == End::low ? std::min(extreme, Rational(0)) : std::max(extreme, Rational(0));
      break;
    }
  }
  co_return a.ctx.constant(extreme);
}

} // namespace marble::math::detail
