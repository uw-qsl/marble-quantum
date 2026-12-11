// find_point (Points.h): the points of the witness box where a caller's test holds, on the box of WitnessBox.h.

#include "marble/math/TraversalFrame.h"

#include "marble/math/Points.h"
#include "marble/math/Sorting.h"

#include <algorithm>

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"

#include "Evaluator.h"
#include "Predicates.h"
#include "WitnessBox.h"
#include <ankerl/unordered_dense.h>

namespace marble::math {
namespace {

// Whether the evaluator can give p a value at any point: no atom it has none for (has_value, Evaluator.h). Decided
// from the polynomial, not point by point: a site that reads one has no point to visit. A binder's body is not read:
// its range may be empty at a point of the box (Σ over Range (m n) at m = 0), where the evaluator never reaches the
// body; where it does, the evaluator's refusal marks the search unevaluable (below).
bool evaluable(const Context &ctx, PolyId p, ankerl::unordered_dense::set<std::uint32_t> &seen) {
  using Walk = TraversalFrame<PolyId, bool>;
  return Walk::run(p, [&](PolyId value) -> Walk {
    if (!seen.insert(value.value()).second) {
      co_return true;
    }
    for (const Term &term : ctx.terms(value)) {
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const Symbol &data = ctx.data(factor.symbol);
        if (data.kind != SymbolKind::opaque && data.kind != SymbolKind::power) {
          continue;
        }
        if (data.kind == SymbolKind::opaque && !detail::has_value(data.op)) {
          co_return false;
        }
        const bool binder = data.kind == SymbolKind::opaque && is_binder(data.op);
        for (std::size_t i = 0; i + (binder ? 1 : 0) < data.args.size(); ++i) {
          if (!(co_await data.args[i])) {
            co_return false;
          }
        }
      }
    }
    co_return true;
  });
}

} // namespace

// The variables of every polynomial, merged: the parameters in the order of their names, then the variables.
std::expected<PointSearch, Error> find_point(Context &ctx, std::span<const PolyId> polys, const Scope &scope,
                                             const PointOptions &options, PointTest accept) {
  return detail::metered(ctx, [&]() -> std::expected<PointSearch, Error> {
    PointSearch out;
    ankerl::unordered_dense::set<std::uint32_t> seen;
    const auto valued = [&](std::size_t index) {
      return (!options.exact.empty() || !options.exactTest.empty()) && index < options.valued.size() &&
             options.valued[index];
    };
    for (std::size_t index = 0; index < polys.size(); ++index) {
      if (!valued(index) && !evaluable(ctx, polys[index], seen)) {
        out.unevaluable = true; // by construction: no point to visit (and the caller has no exact value for it)
        return out;
      }
    }
    detail::Meter &meter = detail::meter_of(ctx);
    MARBLE_TRY(sized, detail::index_scope(ctx, scope, meter));
    detail::LocalVariables variables;
    std::vector<SymbolId> params;
    std::vector<SymbolId> free;
    std::uint64_t terms = 0;
    for (const PolyId p : polys) {
      MARBLE_TRY(one, detail::local_variables_of(ctx, p, *sized));
      params.insert(params.end(), one.params.begin(), one.params.begin() + static_cast<std::ptrdiff_t>(one.parameters));
      free.insert(free.end(), one.params.begin() + static_cast<std::ptrdiff_t>(one.parameters), one.params.end());
      terms += ctx.terms(p).size();
    }
    const auto unique = [&](std::vector<SymbolId> &ids) {
      marble::sort(ids, [&](SymbolId a, SymbolId b) { return ctx.compare(a, b) < 0; });
      ids.erase(std::ranges::unique(ids).begin(), ids.end());
    };
    unique(params);
    unique(free);
    variables.params = params;
    variables.parameters = params.size();
    variables.params.insert(variables.params.end(), free.begin(), free.end());
    const detail::Box box = detail::make_box(ctx, std::move(variables), terms, options.extra, options.fixed, true);
    out.searched = box.searched;
    if (!box.searched) {
      return out;
    }
    const auto visit = [&](const Assignment &at) -> std::expected<bool, Error> {
      if (const std::expected<void, Error> spent = meter.spend(1, "a witness point"); !spent.has_value()) {
        return meter.refuse(spent.error()); // a point is a step: the work budget bounds the points tried
      }
      detail::Probe probe(meter); // a value past a budget at one point says nothing of the box's other points
      const auto lookup = [&](std::string_view name, std::span<const Integer> index) {
        return detail::declared_lookup(ctx, at, probe.meter(), name, index);
      };
      const auto test = [&]() -> std::expected<std::optional<bool>, Error> {
        auto &metering = *ctx.store().metering;
        detail::Meter *previous = std::exchange(metering.scope, &probe.meter());
        const auto restore = llvm::scope_exit([&] { metering.scope = previous; });
        llvm::SmallVector<Rational, 8> values;
        llvm::SmallVector<std::size_t, 4> missing;
        for (std::size_t index = 0; index < polys.size(); ++index) {
          detail::Evaluator evaluator(&ctx, &at, lookup, &probe.meter());
          auto value = evaluator.poly(polys[index]);
          if (value.has_value()) {
            values.push_back(*std::move(value));
            continue;
          }
          if (implementation_fault(value.error().code)) {
            return std::unexpected(std::move(value).error());
          }
          if (!valued(index) || value.error().code == ErrorCode::budget_exceeded) {
            return std::nullopt; // a rational evaluation past its bits budget says nothing at this point
          }
          if (!options.exact.empty()) {
            MARBLE_TRY(exact, options.exact(index, at));
            if (exact.has_value()) {
              values.push_back(*exact);
              continue;
            }
          }
          if (options.exactTest.empty()) {
            return std::nullopt;
          }
          missing.push_back(index);
        }
        if (missing.empty()) {
          return accept(values);
        }
        llvm::SmallVector<std::optional<Rational>, 8> readings(polys.size());
        std::size_t absent = 0;
        std::size_t present = 0;
        for (std::size_t index = 0; index < readings.size(); ++index) {
          if (absent < missing.size() && index == missing[absent]) {
            ++absent;
          } else {
            readings[index] = std::move(values[present++]);
          }
        }
        return options.exactTest(readings, at);
      }();
      MARBLE_RETURN_IF_ERROR(probe.charge(meter, "a witness point"));
      if (!test.has_value()) {
        return std::unexpected(test.error());
      }
      if (!test->has_value()) {
        out.unevaluable = true;
      } else if (**test) {
        out.point = at;
        return true;
      }
      return false;
    };
    MARBLE_TRY(walked, detail::walk_points(ctx, box, scope, meter, visit));
    out.abandoned = walked == detail::Walk::abandoned;
    return out;
  });
}

} // namespace marble::math
