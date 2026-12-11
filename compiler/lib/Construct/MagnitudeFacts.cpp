// Bounder's facts (Bounder.h): the brackets of a product assumed, and the index ranges they narrow.

#include "Construct/Bounder.h"
#include "marble/Support/Check.h"
#include "marble/math/CompactViews.h"
#include "marble/math/GuardSupport.h"

namespace marble::construct {

using math::FormulaOp;
using math::PolyId;
using math::XId;

mlir::LogicalResult Bounder::assumeFactors(math::ExprId e, const normalize::Env &env) {
  std::optional<std::vector<math::ExprId>> factors =
      cx_.queries.answered(math::compact_factors(cx_.queries.context(), cx_.queries.formulas(), e));
  if (!factors) {
    return mlir::failure();
  }
  for (const math::ExprId f : *factors) {
    MARBLE_CHECK_OK(assume(f, env, true));
  }
  return mlir::success();
}

mlir::LogicalResult Bounder::assume(math::ExprId condition, const normalize::Env &env, bool holds) {
  auto &formulas = cx_.queries.formulas();
  const auto guard = math::as_guard_support(formulas, condition, !holds);
  if (!guard || !guard->comparison) {
    return mlir::success();
  }
  const auto comparison = *guard->comparison;
  const FormulaOp op = comparison.op;
  const bool order =
      op == FormulaOp::lt || op == FormulaOp::le || op == FormulaOp::gt || op == FormulaOp::ge || op == FormulaOp::eq;
  if (!order || math::sort(formulas, comparison.left) != math::Sort::index ||
      math::sort(formulas, comparison.right) != math::Sort::index) {
    return mlir::success();
  }
  std::optional<PolyId> a = cx_.queries.canonicalIn(comp_, env, comparison.left);
  std::optional<PolyId> b = cx_.queries.canonicalIn(comp_, env, comparison.right);
  if (!a || !b) {
    return mlir::failure();
  }
  Comparison c{.a = *a,
               .b = *b,
               .up = op == FormulaOp::lt || op == FormulaOp::le || op == FormulaOp::eq,
               .down = op == FormulaOp::gt || op == FormulaOp::ge || op == FormulaOp::eq,
               .strict = op == FormulaOp::lt || op == FormulaOp::gt ? 1 : 0,
               .symbols = {},
               .facts = std::nullopt};
  const math::Context &ctx = cx_.queries.context();
  for (const PolyId side : {*a, *b}) {
    for (const math::Term &term : ctx.terms(side)) {
      for (const math::Factor &factor : ctx.factors(term.monomial)) {
        if (!llvm::is_contained(c.symbols, factor.symbol.value())) {
          c.symbols.push_back(factor.symbol.value());
        }
      }
    }
  }
  for (const std::uint32_t symbol : c.symbols) {
    comparisonsBySymbol_[symbol].push_back(comparisons_.size());
  }
  comparisons_.push_back(std::move(c));
  return mlir::success();
}

void Bounder::dropComparisonsFrom(std::size_t count) {
  while (comparisons_.size() > count) {
    for (const std::uint32_t symbol : comparisons_.back().symbols) {
      comparisonsBySymbol_[symbol].pop_back(); // the last comparison is the last of each of its symbols'
    }
    comparisons_.pop_back();
  }
}

mlir::FailureOr<llvm::ArrayRef<PolyId>> Bounder::factsOf(Comparison &c) {
  if (c.facts) {
    return llvm::ArrayRef<PolyId>(*c.facts);
  }
  math::Context &ctx = cx_.queries.context();
  std::vector<PolyId> facts;
  // g ≥ 0: high − low − strict
  const auto fact = [&](PolyId high, PolyId low) -> mlir::LogicalResult {
    std::optional<PolyId> gap = cx_.queries.answered(ctx.sub(high, low));
    std::optional<PolyId> g = !gap ? gap : cx_.queries.answered(ctx.sub(*gap, ctx.constant(math::Rational(c.strict))));
    if (!g) {
      return mlir::failure();
    }
    facts.push_back(*g);
    // A comparison of multiples also bounds their common factor: 2(i − j) ≥ 1 gives i − j ≥ 1/2.
    const math::Rational content = ctx.content(*gap);
    if (content > math::Rational(1)) {
      MARBLE_CHECK(reduced, cx_.queries.answered(ctx.scale(*g, *math::divide(math::Rational(1), content))));
      facts.push_back(*reduced);
    }
    return mlir::success();
  };
  if ((c.up && mlir::failed(fact(c.b, c.a))) || (c.down && mlir::failed(fact(c.a, c.b)))) {
    return mlir::failure();
  }
  c.facts = std::move(facts);
  return llvm::ArrayRef<PolyId>(*c.facts);
}

mlir::FailureOr<std::optional<IndexRange>> Bounder::indexRange(math::ExprId e, const normalize::Env &env) {
  std::optional<std::optional<math::Interval>> r = cx_.queries.range(comp_, env, e);
  std::optional<PolyId> p = cx_.queries.canonicalIn(comp_, env, e);
  if (!r || !p) {
    return mlir::failure();
  }
  if (!r->has_value()) {
    return std::optional<IndexRange>();
  }
  math::Context &ctx = cx_.queries.context();
  IndexRange out{.p = *p, .interval = **r, .above = std::nullopt, .below = std::nullopt};
  // e = g + c is at least c; e = c − g at most c. Either needs g to read every symbol p reads, so only the comparisons
  // of the symbol of p's that has the fewest are read (every one where p is a constant).
  const std::vector<std::size_t> none;
  const std::vector<std::size_t> *readers = nullptr;
  for (const math::Term &term : ctx.terms(*p)) {
    for (const math::Factor &factor : ctx.factors(term.monomial)) {
      const auto found = comparisonsBySymbol_.find(factor.symbol.value());
      const std::vector<std::size_t> &these = found == comparisonsBySymbol_.end() ? none : found->second;
      if (readers == nullptr || these.size() < readers->size()) {
        readers = &these;
      }
    }
  }
  const auto narrow = [&](Comparison &comparison) -> mlir::LogicalResult {
    MARBLE_CHECK(facts, factsOf(comparison));
    for (const PolyId g : *facts) {
      std::optional<PolyId> minus = cx_.queries.answered(ctx.sub(*p, g));
      std::optional<PolyId> plus = cx_.queries.answered(ctx.add(*p, g));
      if (!minus || !plus) {
        return mlir::failure();
      }
      if (const std::optional<math::Rational> at = ctx.constant_value(*minus); at && (!out.above || *out.above < *at)) {
        out.above = at;
      }
      if (const std::optional<math::Rational> at = ctx.constant_value(*plus); at && (!out.below || *at < *out.below)) {
        out.below = at;
      }
    }
    return mlir::success();
  };
  if (readers == nullptr) {
    for (Comparison &c : comparisons_) {
      MARBLE_CHECK_OK(narrow(c));
    }
  } else {
    for (const std::size_t at : *readers) {
      MARBLE_CHECK_OK(narrow(comparisons_[at]));
    }
  }
  return std::optional(out);
}

mlir::FailureOr<bool> Bounder::atLeast(const normalize::Env &env, const IndexRange &r, std::int64_t k) {
  if (r.above.has_value() && *r.above >= math::Rational(k)) {
    return true;
  }
  math::Context &ctx = cx_.queries.context();
  std::optional<PolyId> d = cx_.queries.answered(ctx.sub(r.p, ctx.constant(math::Rational(k))));
  if (!d) {
    return mlir::failure();
  }
  return cx_.queries.decidedNonnegative(comp_, env, *d);
}

XId Bounder::lo(const IndexRange &r) {
  if (r.above && r.above == r.below) {
    return x_.number(*r.above);
  }
  const XId end = x_.size(r.interval.lo);
  return r.above.has_value() ? x_.max(end, x_.number(*r.above)) : end;
}

XId Bounder::hi(const IndexRange &r) {
  if (r.below && r.above == r.below) {
    return x_.number(*r.below);
  }
  const XId end = x_.size(r.interval.hi);
  return r.below.has_value() ? x_.neg(x_.max(x_.neg(end), x_.number(-*r.below))) : end;
}

} // namespace marble::construct
