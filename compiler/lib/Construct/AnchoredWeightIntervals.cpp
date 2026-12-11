// The intervals of a weight on one index. In the canonical form a product of brackets restricts one summand to
// their intersection. Its remaining factors enter the weight at the lower end and leave at the upper end.
// Combining the summands before taking magnitudes preserves cancellations such as 1 − [p == 3].

#include "Construct/AnchoredWeight.h"
#include "Construct/IntervalBounds.h"
#include "marble/Support/Check.h"
#include <algorithm>
#include <iterator>
#include <map>

#include "marble/math/Canonical.h"

namespace marble::construct {
namespace {

using math::PolyId;

// In [p >= a][p < b](p-1), the comparisons restrict the summand to [a,b).
// Its remaining value can still vanish inside that interval.
struct GuardedSummand {
  std::vector<PolyId> lower;
  std::vector<PolyId> upper;
  PolyId value;
};

// Merge two already ordered runs, declining as soon as neither order of their next endpoints is proved.
// Equal endpoints can coincide at only some sizes. The span between them then contributes zero there.
// NOLINTNEXTLINE(misc-no-recursion): halves the endpoints at each level: at most 64 levels for a std::size_t count
mlir::FailureOr<bool> sortBoundariesIfOrderDecidable(normalize::Queries &queries, const normalize::Term &comp,
                                                     const normalize::Env &env, llvm::MutableArrayRef<PolyId> ends) {
  if (ends.size() < 2) {
    return true;
  }
  auto [left, right] = std::pair(ends.take_front(ends.size() / 2), ends.drop_front(ends.size() / 2));
  for (const auto run : {left, right}) {
    MARBLE_CHECK(ordered, sortBoundariesIfOrderDecidable(queries, comp, env, run));
    if (!*ordered) {
      return false;
    }
  }
  math::Context &ctx = queries.context();
  std::vector<PolyId> merged;
  merged.reserve(ends.size());
  while (!left.empty() && !right.empty()) {
    MARBLE_CHECK(gap, queries.answered(ctx.sub(right.front(), left.front())));
    MARBLE_CHECK(inOrder, queries.decidedNonnegative(comp, env, *gap));
    if (*inOrder) {
      merged.push_back(left.front());
      left = left.drop_front();
    } else {
      MARBLE_CHECK(reverseGap, queries.answered(ctx.neg(*gap)));
      MARBLE_CHECK(reversed, queries.decidedNonnegative(comp, env, *reverseGap));
      if (!*reversed) {
        return false;
      }
      merged.push_back(right.front());
      right = right.drop_front();
    }
  }
  merged.insert(merged.end(), left.begin(), left.end());
  merged.insert(merged.end(), right.begin(), right.end());
  std::ranges::copy(merged, ends.begin());
  return true;
}

} // namespace

mlir::FailureOr<std::optional<std::vector<WeightInterval>>>
weightIntervals(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, math::ExprId weight,
                std::string_view index) {
  using Out = std::optional<std::vector<WeightInterval>>;
  normalize::Queries &queries = cx.queries;
  math::Context &ctx = queries.context();
  const math::Axis axis{.name = std::string(index), .path = {}};
  // Keep the other factors as written. Canonicalizing a table's index p mod m writes it as
  // p − m (p div m), hiding the period from the prefix sum.
  const math::Formula &top = math::node(queries.formulas(), weight);
  std::vector<math::ExprId> guarded;
  std::vector<math::ExprId> other;
  for (const math::ExprId factor : top.op == math::FormulaOp::mul ? top.args : std::vector{weight}) {
    MARBLE_CHECK(poly, queries.answered(math::canonical(ctx, queries.formulas(), factor)));
    const bool hasBracket = std::ranges::any_of(ctx.terms(*poly), [&](const math::Term &t) {
      return std::ranges::any_of(ctx.factors(t.monomial), [&](const math::Factor &f) {
        const math::Symbol &s = ctx.data(f.symbol);
        return s.kind == math::SymbolKind::opaque && (s.op == math::OpaqueOp::eq || s.op == math::OpaqueOp::lt);
      });
    });
    (hasBracket ? guarded : other).push_back(factor);
  }
  if (guarded.empty()) {
    return Out();
  }
  MARBLE_CHECK(common, cx.build.product(other));
  MARBLE_CHECK(guards, cx.build.product(guarded));
  MARBLE_CHECK(form, queries.answered(math::canonical(ctx, queries.formulas(), *guards)));
  std::vector<PolyId> ends;
  std::map<std::uint32_t, std::size_t> ranks;
  const auto remember = [&](PolyId end) {
    if (ranks.try_emplace(end.value()).second) {
      ends.push_back(end);
    }
  };
  std::vector<GuardedSummand> summands;
  for (const math::Term &term : ctx.terms(*form)) {
    GuardedSummand summand{.value = ctx.constant(term.coefficient)};
    for (const math::Factor &factor : ctx.factors(term.monomial)) {
      const math::Symbol &symbol = ctx.data(factor.symbol);
      if (symbol.kind == math::SymbolKind::opaque &&
          (symbol.op == math::OpaqueOp::eq || symbol.op == math::OpaqueOp::lt)) {
        const math::FormulaOp op = symbol.op == math::OpaqueOp::eq ? math::FormulaOp::eq : math::FormulaOp::lt;
        MARBLE_CHECK(bound, bracketOnAxis(queries, axis, symbol.args.front(), op));
        const auto literal = bound->has_value() ? ctx.constant_value((*bound)->tau) : std::nullopt;
        if (bound->has_value() &&
            (ctx.sort((*bound)->tau) == math::Sort::index || (literal && literal->is_integer()))) {
          // The weight reads only this index. Removing it leaves a closed integer expression.
          const PolyId threshold = literal ? ctx.constant(*literal) : (*bound)->tau;
          if ((*bound)->kind != Bracket::Kind::below) {
            summand.lower.push_back(threshold);
            remember(threshold);
          }
          if ((*bound)->kind != Bracket::Kind::atLeast) {
            PolyId past = threshold;
            if ((*bound)->kind == Bracket::Kind::equal) {
              MARBLE_CHECK(end, queries.answered(ctx.add(threshold, ctx.constant(math::Rational(1)))));
              past = *end;
            }
            summand.upper.push_back(past);
            remember(past);
          }
          continue;
        }
      }
      MARBLE_CHECK(power, queries.answered(ctx.pow(ctx.symbol(factor.symbol), factor.exponent)));
      MARBLE_CHECK(product, queries.answered(ctx.mul(summand.value, *power)));
      summand.value = *product;
    }
    summands.push_back(std::move(summand));
  }
  if (ranks.empty()) {
    return Out();
  }
  MARBLE_CHECK(ordered, sortBoundariesIfOrderDecidable(queries, comp, env, ends));
  if (!*ordered) {
    return Out();
  }
  for (std::size_t i = 0; i < ends.size(); ++i) {
    ranks.at(ends[i].value()) = i + 1;
  }
  // Piece 0 starts at minus infinity. Piece i+1 starts at ends[i].
  std::vector<std::vector<PolyId>> changes(ends.size() + 1);
  for (const GuardedSummand &summand : summands) {
    std::size_t first = 0;
    std::size_t past = changes.size();
    for (const PolyId end : summand.lower) {
      first = std::max(first, ranks.at(end.value()));
    }
    for (const PolyId end : summand.upper) {
      past = std::min(past, ranks.at(end.value()));
    }
    if (first < past) {
      changes[first].push_back(summand.value);
      if (past < changes.size()) {
        MARBLE_CHECK(negative, queries.answered(ctx.neg(summand.value)));
        changes[past].push_back(*negative);
      }
    }
  }
  std::vector<WeightInterval> pieces;
  PolyId active = ctx.constant(math::Rational(0));
  for (std::size_t i = 0; i < changes.size(); ++i) {
    changes[i].push_back(active);
    MARBLE_CHECK(sum, queries.answered(ctx.sum(changes[i])));
    active = *sum;
    if (ctx.constant_value(active) != math::Rational(0)) {
      MARBLE_CHECK(multiplier, queries.answered(math::formula_of(ctx, queries.formulas(), active, ctx.budget())));
      MARBLE_CHECK(value, cx.build.product({*multiplier, *common}));
      pieces.push_back({.first = i == 0 ? std::nullopt : std::optional(ends[i - 1]),
                        .past = i == ends.size() ? std::nullopt : std::optional(ends[i]),
                        .value = *value});
    }
  }
  return Out(std::move(pieces));
}

} // namespace marble::construct
