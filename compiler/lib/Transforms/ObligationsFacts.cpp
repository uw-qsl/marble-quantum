// The facts that prove a site apart from its path: a Value denominator is nonzero from a few structural
// facts, a position is inside its operand's width, a lookup inside its table.

#include "ObligationsAnalyzer.h"

#include "marble/math/BudgetCuts.h"

#include <algorithm>
#include <vector>

namespace marble::obligations {

using math::ExprId;
using math::FormulaOp;
using math::PolyId;

// e != 0 for a Value from a few facts, else, for a closed number, by its exact value, else unknown; `data` where a
// const's value or a scalar table's entries decide.
std::expected<Analyzer::Nonzero, math::Error> Analyzer::nonzero(const Site &site, ExprId e) {
  using Facts = Traversal<std::expected<Nonzero, math::Error>>;
  MARBLE_TRY(fact, Facts::run(marble::visit(&Analyzer::nonzeroStep, this, site, e)));
  return fact == Nonzero::unknown && closedNumber(e) ? exactlyNonzero(e) : fact;
}

// A closed value is the same at every point, so marble_math's exact decision settles it, as it settles a const's: the
// normal forms make exp(log(3)) - 3 and phase(1, 2) + 1 zero, and an enclosure shows exp(1) - 2 is positive. An
// unknown that the meter's refusal cut short is that refusal.
std::expected<Analyzer::Exactly, math::Error> Analyzer::exactly(ExprId closed) {
  MARBLE_TRY(withValues, data(closed));
  if (const auto known = exactly_.find(withValues.value()); known != exactly_.end()) {
    return known->second;
  }
  if (exact_ == nullptr) {
    exact_ = std::make_unique<math::ExactExprs>(*ctx_, *formulas_);
  }
  const math::BudgetCuts cuts(*ctx_);
  const math::XId value = exact_->scalar(withValues);
  Exactly out = Exactly::undecided;
  if (const math::Truth zero = exact_->is_zero(value); zero == math::Truth::yes) {
    out = Exactly::zero;
  } else if (zero == math::Truth::no) {
    out = Exactly::nonzero;
    if (const math::Truth real = exact_->is_real(value); real == math::Truth::no) {
      out = Exactly::nonreal;
    } else if (real == math::Truth::yes) {
      const math::XId nought = exact_->number(math::Rational(0));
      const math::Truth below = exact_->less(value, nought);
      out = below == math::Truth::yes ? Exactly::negative : below == math::Truth::no ? Exactly::positive : out;
    }
  }
  if (auto error = cuts.refusal(); error.has_value()) {
    return std::unexpected(*std::move(error));
  }
  exactly_.emplace(withValues.value(), out);
  return out;
}

bool Analyzer::closedNumber(ExprId e, bool parameters) {
  const auto isAvailableLeaf = [&](const math::Formula &f) {
    return (f.op == FormulaOp::constant && options_.consts.contains(f.name)) ||
           (parameters && (f.op == FormulaOp::param || f.op == FormulaOp::variable));
  };
  const auto value = readClosedNumber(*formulas_, e, parameters ? closedAtPoint_ : closed_, isAvailableLeaf);
  return value.has_value() && value->has_value();
}

std::expected<Analyzer::Nonzero, math::Error> Analyzer::exactlyNonzero(ExprId closed) {
  MARBLE_TRY(value, exactly(closed));
  return value == Exactly::zero ? Nonzero::no : value == Exactly::undecided ? Nonzero::unknown : Nonzero::yes;
}

std::expected<std::optional<Site>, math::Error> Analyzer::reachedByValue(const Site &site) {
  const auto literal = [&](std::int64_t k) {
    return made(math::Formula{.op = FormulaOp::integer, .number = math::Rational(k)});
  };
  const auto is = [&](ExprId e, Exactly wanted) -> std::expected<bool, math::Error> {
    if (!closedNumber(e)) {
      return false;
    }
    MARBLE_TRY(value, exactly(e));
    return value == wanted;
  };
  Site probe = site;
  MARBLE_TRY(zeroOperand, is(site.operands[0], Exactly::zero));
  if (mustNotBeZero(site.convention) && zeroOperand) {
    MARBLE_TRY(zero, literal(0));
    probe.operands[0] = zero;
    return probe;
  }
  if (site.convention == Convention::zeroBasePower) { // 0 ^ e with e a negative real: e's sign is what reaches it
    MARBLE_TRY(zeroBase, is(site.operands[1], Exactly::zero));
    MARBLE_TRY(negativeExponent, is(site.operands[0], Exactly::negative));
    if (zeroBase && negativeExponent) {
      MARBLE_TRY(negative, literal(-1));
      MARBLE_TRY(zero, literal(0));
      probe.operands = {negative, zero};
      return probe;
    }
  }
  return std::optional<Site>();
}

Traversal<std::expected<Analyzer::Nonzero, math::Error>> Analyzer::nonzeroStep(const Site &site, ExprId e) {
  const math::Formula f = math::node(*formulas_, e);
  if (f.op == FormulaOp::pow && math::sort(*formulas_, e) == math::Sort::index) {
    // an Index power of a nonzero base is 0 only below 0, its own obligation
    MARBLE_CO_TRY(base, (co_await marble::visit(&Analyzer::nonzeroStep, this, site, f.args[0])));
    if (base == Nonzero::yes) {
      MARBLE_CO_TRY(natural, provedNonneg(site, f.args[1]));
      if (natural || isUnit(*formulas_, f.args[0])) {
        co_return Nonzero::yes;
      }
    }
  }
  if (math::integral(*formulas_, e)) { // an integer by its form (1 + [i < 2]), by range analysis
    MARBLE_CO_TRY(range, rangeOf(site, e));
    if (!range.has_value()) {
      co_return Nonzero::unknown;
    }
    MARBLE_CO_TRY(above, ctx_->sub(range->lo, ctx_->constant(math::Rational(1))));
    MARBLE_CO_TRY(low, math::nonneg(*ctx_, above, site.scope));
    if (low == math::Tri::true_) {
      co_return Nonzero::yes;
    }
    MARBLE_CO_TRY(negated, ctx_->neg(range->hi));
    MARBLE_CO_TRY(below, ctx_->sub(negated, ctx_->constant(math::Rational(1))));
    MARBLE_CO_TRY(high, math::nonneg(*ctx_, below, site.scope));
    co_return high == math::Tri::true_ ? Nonzero::yes : Nonzero::unknown;
  }
  const FormulaOp op = f.op;
  if (op == FormulaOp::integer || op == FormulaOp::rational) {
    co_return f.number.is_zero() ? Nonzero::no : Nonzero::yes;
  }
  if (op == FormulaOp::im || op == FormulaOp::pi || op == FormulaOp::exp || op == FormulaOp::phase) {
    co_return Nonzero::yes;
  }
  if (op == FormulaOp::neg || op == FormulaOp::conj || op == FormulaOp::sqrt) {
    co_return co_await marble::visit(&Analyzer::nonzeroStep, this, site, f.args[0]); // sqrt(z) is 0 only where z is
  }
  if (op == FormulaOp::pow) {
    if (math::sort(*formulas_, f.args[0]) != math::Sort::index) {
      MARBLE_CO_TRY(base, (co_await marble::visit(&Analyzer::nonzeroStep, this, site, f.args[0])));
      co_return base == Nonzero::yes ? Nonzero::yes : Nonzero::unknown;
    }
    co_return Nonzero::unknown;
  }
  if (op == FormulaOp::mul || op == FormulaOp::quotient) { // s/d is 0 where s is and where d is (s/0 = 0), so a
                                                           // quotient is nonzero only where both operands are
    bool all = true;
    bool dependent = false;
    for (const ExprId arg : f.args) {
      MARBLE_CO_TRY(factor, (co_await marble::visit(&Analyzer::nonzeroStep, this, site, arg)));
      if (factor == Nonzero::no) {
        co_return Nonzero::no;
      }
      all = all && factor == Nonzero::yes;
      dependent = dependent || factor == Nonzero::data;
    }
    co_return all ? Nonzero::yes : dependent ? Nonzero::data : Nonzero::unknown;
  }
  if (op == FormulaOp::constant) {
    const auto value = options_.consts.find(f.name);
    if (value == options_.consts.end()) {
      co_return Nonzero::data;
    }
    co_return exactlyNonzero(value->second);
  }
  if (op == FormulaOp::scalar_lookup) { // at eval, nonzero when every entry is a nonzero literal
    const auto table = tables_.find(f.name);
    if (!options_.data || table == tables_.end()) {
      co_return Nonzero::data;
    }
    for (const mlir::Attribute entry : mlir::cast<TableOp>(table->second).getEntries()) {
      const math::Formula &literal = math::node(*formulas_, mlir::cast<ScalarAttr>(entry).getId());
      if ((literal.op != FormulaOp::integer && literal.op != FormulaOp::rational) || literal.number.is_zero()) {
        co_return Nonzero::unknown;
      }
    }
    // a lookup outside its table is 0: nonzero only where every index is a value of the table's type
    const math::Table *shape = math::find_table(*ctx_, f.name);
    if (shape == nullptr) {
      co_return Nonzero::unknown;
    }
    MARBLE_CO_TRY(inside, indicesInside(site, *shape, f.args));
    co_return inside ? Nonzero::yes : Nonzero::unknown;
  }
  co_return Nonzero::unknown;
}

std::expected<bool, math::Error> Analyzer::provedNonzero(const Site &site, ExprId e) {
  // a product's nonzero literals aside: c·x is 0 where x is, so 1.0 * i (a number power's base) is i's question, and
  // so on down, however deep such products nest
  for (;;) {
    const math::Formula f = math::node(*formulas_, e);
    if (f.op != FormulaOp::mul) {
      break;
    }
    std::vector<ExprId> rest;
    for (const ExprId arg : f.args) {
      const math::Formula &a = math::node(*formulas_, arg);
      if ((a.op != FormulaOp::integer && a.op != FormulaOp::rational) || a.number.is_zero()) {
        rest.push_back(arg);
      }
    }
    if (rest.size() != 1) {
      break;
    }
    e = rest.front();
  }
  if (guardedBy(site, e)) {
    return true;
  }
  MARBLE_TRY(fact, nonzero(site, e));
  if (fact == Nonzero::yes) {
    return true;
  }
  if (math::sort(*formulas_, e) != math::Sort::index) {
    return false;
  }
  // d >= a + 1 or -d >= a + 1 for an assumption a >= 0 of the path: d is not 0 there
  MARBLE_TRY(d, canon(site, e));
  MARBLE_TRY(minus, ctx_->neg(d));
  for (const PolyId q : {d, minus}) {
    MARBLE_TRY(above, ctx_->sub(q, ctx_->constant(math::Rational(1))));
    MARBLE_TRY(follows, followsFromThePath(site, above));
    if (follows) {
      return true;
    }
  }
  return false;
}

// e < bound at every point of the site: by the range of e, else by the path condition.
std::expected<bool, math::Error> Analyzer::fitsBelow(const Site &site, PolyId bound, ExprId e) {
  MARBLE_TRY(range, rangeOf(site, e));
  if (range.has_value()) {
    MARBLE_TRY(room, ctx_->sub(bound, range->hi));
    MARBLE_TRY(slack, ctx_->sub(room, ctx_->constant(math::Rational(1))));
    MARBLE_TRY(verdict, math::nonneg(*ctx_, slack, site.scope));
    if (verdict == math::Tri::true_) {
      return true;
    }
  }
  MARBLE_TRY(index, canon(site, e));
  MARBLE_TRY(room, ctx_->sub(bound, index));
  MARBLE_TRY(slack, ctx_->sub(room, ctx_->constant(math::Rational(1))));
  return followsFromThePath(site, slack);
}

// 0 <= k < the width of e's range. Where the range of e is unknown or its width is symbolic, the site is not proved.
std::expected<bool, math::Error> Analyzer::provedPosition(const Site &site) {
  MARBLE_TRY(nonneg, provedNonneg(site, site.operands[0]));
  if (!nonneg) {
    return false;
  }
  MARBLE_TRY(operand, rangeOf(site, site.operands[1]));
  if (!operand.has_value()) {
    return false;
  }
  MARBLE_TRY(width, math::width(*ctx_, *operand));
  return width.has_value() ? fitsBelow(site, *width, site.operands[0]) : std::expected<bool, math::Error>(false);
}

// Each index of tbl[e, ...] is 0 <= e_r < the table's r-th size.
std::expected<bool, math::Error> Analyzer::indicesInside(const Site &site, const math::Table &table,
                                                         std::span<const ExprId> indices) {
  if (table.shape.size() != indices.size()) {
    return false;
  }
  for (std::size_t r = 0; r < indices.size(); ++r) {
    MARBLE_TRY(nonneg, provedNonneg(site, indices[r]));
    if (!nonneg) {
      return false;
    }
    MARBLE_TRY(below, fitsBelow(site, table.shape[r], indices[r]));
    if (!below) {
      return false;
    }
  }
  return true;
}

std::expected<bool, math::Error> Analyzer::provedLookup(const Site &site) {
  const math::Table *table = math::find_table(*ctx_, site.table);
  return table != nullptr ? indicesInside(site, *table, site.operands) : std::expected<bool, math::Error>(false);
}

} // namespace marble::obligations
