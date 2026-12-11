// Bounder's ranges and realness (Bounder.h; its facts in MagnitudeFacts.cpp).

#include <array>

#include "Construct/Bounder.h"
#include "marble/Support/Check.h"
#include "marble/math/FactorMultiplicities.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {

using math::FormulaOp;
using math::XId;

namespace {

// The range of s^k for s in `base` and a natural k: an odd power is monotone, so its ends are the ends' powers; an even
// power is the k-th power of |s|, which is least at the point of the range nearest 0 (0 where the range straddles 0:
// (i − j)² ≥ 0) and largest at an end.
RealRange naturalPowerRange(math::ExactExprs &x, RealRange base, const math::Rational &exponent) {
  const XId k = x.number(exponent);
  if (math::bit(exponent.numerator(), 0)) {
    return {.lo = x.pow_open(base.lo, k), .hi = x.pow_open(base.hi, k)};
  }
  const XId nearest = x.max(std::array{x.number(math::Rational(0)), base.lo, x.neg(base.hi)});
  return {.lo = x.pow_open(nearest, k), .hi = x.pow_open(x.max(x.abs(base.lo), x.abs(base.hi)), k)};
}

XId minimum(math::ExactExprs &x, llvm::ArrayRef<XId> values) {
  std::vector<XId> negated;
  for (const XId value : values) {
    negated.push_back(x.neg(value));
  }
  return x.neg(x.max(negated));
}

} // namespace

// Range analysis can lose the sign of an expanded square. Ask the scoped decider when the interval crosses zero.
mlir::FailureOr<RealRange> Bounder::signedIndexRange(const IndexRange &r, const normalize::Env &env) {
  RealRange out{.lo = lo(r), .hi = hi(r)};
  if (x_.positive_form(out.lo) || x_.positive_form(x_.neg(out.hi))) {
    return out;
  }
  const XId zero = x_.number(math::Rational(0));
  MARBLE_CHECK(nonnegative, cx_.queries.decidedNonnegative(comp_, env, r.p));
  if (*nonnegative) {
    out.lo = x_.max(zero, out.lo);
  } else {
    MARBLE_CHECK(opposite, cx_.queries.answered(cx_.queries.context().neg(r.p)));
    MARBLE_CHECK(nonpositive, cx_.queries.decidedNonnegative(comp_, env, *opposite));
    if (*nonpositive) {
      out.hi = minimum(x_, {zero, out.hi});
    }
  }
  return out;
}

Traversal<mlir::FailureOr<std::optional<RealRange>>> Bounder::productRangeStep(math::ExprId e,
                                                                               const normalize::Env &env) {
  const Assumed assumed(*this);
  MARBLE_CO_CHECK_OK(assumeFactors(e, env));
  std::optional<RealRange> product;
  for (const auto &[factor, count] : math::factor_multiplicities(math::node(cx_.queries.formulas(), e).args)) {
    MARBLE_CO_CHECK(r, (co_await marble::visit(&Bounder::rangeStep, this, factor, env)));
    if (!r->has_value()) {
      co_return std::optional<RealRange>();
    }
    const RealRange power = count == 1 ? **r : naturalPowerRange(x_, **r, math::Rational(count));
    if (product) {
      const std::array corners = {x_.mul(product->lo, power.lo), x_.mul(product->lo, power.hi),
                                  x_.mul(product->hi, power.lo), x_.mul(product->hi, power.hi)};
      product = RealRange{.lo = minimum(x_, corners), .hi = x_.max(corners)};
    } else {
      product = power;
    }
  }
  co_return product;
}

// log(0) = 0. A positive integer has log ≥ 0 even when the polynomial lower endpoint is looser.
mlir::FailureOr<std::optional<RealRange>> Bounder::logRange(math::ExprId argument, const normalize::Env &env) {
  if (math::sort(cx_.queries.formulas(), argument) != math::Sort::index) {
    return std::optional<RealRange>();
  }
  std::optional<std::optional<IndexRange>> r = indexRange(argument, env);
  if (!r || !r->has_value()) {
    return !r ? mlir::FailureOr<std::optional<RealRange>>(mlir::failure()) : std::optional<RealRange>();
  }
  std::optional<bool> positive = atLeast(env, **r, 1);
  std::optional<bool> natural = atLeast(env, **r, 0);
  if (!positive || !natural) {
    return mlir::failure();
  }
  if (!*natural) {
    return std::optional<RealRange>(); // log of a negative is off the real line
  }
  const XId top = x_.log(x_.max(x_.number(math::Rational(1)), hi(**r)));
  return std::optional(
      RealRange{.lo = *positive ? x_.log(x_.max(x_.number(math::Rational(1)), lo(**r))) : x_.number(math::Rational(0)),
                .hi = top});
}

Traversal<mlir::FailureOr<std::optional<RealRange>>> Bounder::conditionalRangeStep(const math::Formula &f,
                                                                                   const normalize::Env &env) {
  const auto branch = [&](math::ExprId value, bool holds) -> Traversal<mlir::FailureOr<std::optional<RealRange>>> {
    const Assumed assumed(*this);
    MARBLE_CO_CHECK_OK(assume(f.args[0], env, holds));
    co_return co_await marble::visit(&Bounder::rangeStep, this, value, env);
  };
  MARBLE_CO_CHECK(yes, co_await [&] { return branch(f.args[1], true); });
  MARBLE_CO_CHECK(no, co_await [&] { return branch(f.args[2], false); });
  if (!yes->has_value() || !no->has_value()) {
    co_return std::optional<RealRange>();
  }
  RealRange hull{.lo = minimum(x_, {(*yes)->lo, (*no)->lo}), .hi = x_.max((*yes)->hi, (*no)->hi)};

  // If the comparison chooses its lesser operand, either operand's unconditional upper end is a bound
  // on the result. For the greater operand, either lower end is a bound.
  const math::Formula &condition = math::node(cx_.queries.formulas(), f.args[0]);
  const bool less = condition.op == FormulaOp::lt || condition.op == FormulaOp::le;
  const bool greater = condition.op == FormulaOp::gt || condition.op == FormulaOp::ge;
  if (less || greater) {
    const bool inOrder = condition.args[0] == f.args[1] && condition.args[1] == f.args[2];
    const bool reversed = condition.args[0] == f.args[2] && condition.args[1] == f.args[1];
    if (inOrder || reversed) {
      for (const math::ExprId operand : condition.args) {
        MARBLE_CO_CHECK(interval, cx_.queries.range(comp_, env, operand));
        if (interval->has_value()) {
          if ((less && inOrder) || (greater && reversed)) {
            hull.hi = minimum(x_, {hull.hi, x_.size((*interval)->hi)});
          } else {
            hull.lo = x_.max(hull.lo, x_.size((*interval)->lo));
          }
        }
      }
    }
  }
  co_return std::optional(hull);
}

// A real formula's range: a lower and an upper end, each with its sign, true wherever the brackets in force hold
// (exp(s) ≤ exp(upper end of s) needs the sign: −(i − j)²/16 is at most 0, while |−(i − j)²/16| is not). Index
// formulas by range analysis and the facts, their sign decided where the ends cross 0 (signedIndexRange), and where
// range analysis does not know one, by its structure as below; values fixed at each target size; brackets in [0, 1];
// −, + and a quotient by a value fixed at each size, end by end; a product by the four corners of each two factors,
// a repeated factor as its natural power (under the product's brackets); natural powers, an even one at least 0;
// a conditional as the hull of its branches, each under its condition, and min or max where it chooses an operand of
// its comparison; exp and log (of an index at least 0) by monotony. nullopt for any other formula, and wherever a
// part may be off the real line (im, a complex value, a phase): a bound then falls back to |s|.
mlir::FailureOr<std::optional<RealRange>> Bounder::range(math::ExprId e, const normalize::Env &env) {
  return Traversal<mlir::FailureOr<std::optional<RealRange>>>::run(marble::visit(&Bounder::rangeStep, this, e, env));
}

Traversal<mlir::FailureOr<std::optional<RealRange>>> Bounder::rangeStep(math::ExprId e, const normalize::Env &env) {
  const math::Formulas &formulas = cx_.queries.formulas();
  if (math::index_up_to_conj(formulas, e)) { // an Index, its conjugates kept (conj(i) − conj(j))
    std::optional<std::optional<IndexRange>> r = indexRange(e, env);
    if (!r) {
      co_return mlir::failure();
    }
    if (r->has_value()) {
      co_return signedIndexRange(**r, env);
    }
  }
  const math::Formula &f = math::node(formulas, e);
  if (math::is_bracket(f.op)) {
    co_return std::optional(RealRange{.lo = x_.number(math::Rational(0)), .hi = x_.number(math::Rational(1))});
  }
  if (closed(e) && written(e)) {
    std::optional<bool> c = (co_await marble::visit(&Bounder::complexStep, this, e, env));
    if (!c) {
      co_return mlir::failure();
    }
    const XId v = x_.scalar(e);
    co_return *c ? std::optional<RealRange>() : std::optional(RealRange{.lo = v, .hi = v});
  }
  if (f.op == FormulaOp::log) {
    co_return logRange(f.args[0], env);
  }
  if (f.op == FormulaOp::pow) {
    const math::Formula &exponent = math::node(formulas, f.args[1]);
    const bool literal = exponent.op == FormulaOp::integer || exponent.op == FormulaOp::rational;
    if (!literal || !exponent.number.is_integer() || exponent.number.sign() < 0) {
      co_return std::optional<RealRange>();
    }
    MARBLE_CO_CHECK(base, (co_await marble::visit(&Bounder::rangeStep, this, f.args[0], env)));
    co_return base->transform([&](RealRange r) { return naturalPowerRange(x_, r, exponent.number); });
  }
  if (f.op == FormulaOp::mul) {
    co_return (co_await marble::visit(&Bounder::productRangeStep, this, e, env));
  }
  if (f.op == FormulaOp::conditional) {
    co_return (co_await marble::visit(&Bounder::conditionalRangeStep, this, f, env));
  }
  if (f.op != FormulaOp::add && f.op != FormulaOp::sub && f.op != FormulaOp::neg && f.op != FormulaOp::exp &&
      f.op != FormulaOp::quotient) {
    co_return std::optional<RealRange>();
  }
  std::vector<RealRange> parts;
  for (const math::ExprId operand : f.args) {
    MARBLE_CO_CHECK(r, (co_await marble::visit(&Bounder::rangeStep, this, operand, env)));
    if (!r->has_value()) {
      co_return std::optional<RealRange>();
    }
    parts.push_back(**r);
  }
  if (f.op == FormulaOp::quotient) {
    if (parts[1].lo != parts[1].hi) {
      co_return std::optional<RealRange>();
    }
    // At each target the divisor is fixed. Its sign orders these two values; at zero both are zero.
    const XId a = x_.quotient(parts[0].lo, parts[1].lo);
    const XId b = x_.quotient(parts[0].hi, parts[1].lo);
    co_return std::optional(RealRange{.lo = minimum(x_, {a, b}), .hi = x_.max(a, b)});
  }
  const auto negate = [&](RealRange r) { return RealRange{.lo = x_.neg(r.hi), .hi = x_.neg(r.lo)}; };
  if (f.op == FormulaOp::neg) {
    co_return std::optional(negate(parts[0]));
  }
  if (f.op == FormulaOp::exp) {
    co_return std::optional(RealRange{.lo = x_.exp(parts[0].lo), .hi = x_.exp(parts[0].hi)});
  }
  RealRange out = parts[0];
  for (std::size_t k = 1; k < parts.size(); ++k) {
    const RealRange b = f.op == FormulaOp::sub ? negate(parts[k]) : parts[k];
    out = RealRange{.lo = x_.add(out.lo, b.lo), .hi = x_.add(out.hi, b.hi)};
  }
  co_return std::optional(out);
}

// Whether e may be off the real line (mayBeComplex).
mlir::FailureOr<bool> Bounder::complex(math::ExprId e, const normalize::Env &env) {
  return Traversal<mlir::FailureOr<bool>>::run(marble::visit(&Bounder::complexStep, this, e, env));
}

Traversal<mlir::FailureOr<bool>> Bounder::complexStep(math::ExprId e, const normalize::Env &env) {
  const math::Formulas &formulas = cx_.queries.formulas();
  if (math::sort(formulas, e) == math::Sort::index) {
    co_return false;
  }
  const math::Formula &f = math::node(formulas, e);
  if (f.op == FormulaOp::im || f.op == FormulaOp::phase) {
    co_return true;
  }
  if (f.op == FormulaOp::log || f.op == FormulaOp::sqrt) { // real where the operand is at least 0
    if (math::sort(formulas, f.args[0]) == math::Sort::index) {
      std::optional<std::optional<IndexRange>> r = indexRange(f.args[0], env);
      if (!r || !r->has_value()) {
        co_return !r ? mlir::FailureOr<bool>(mlir::failure()) : true;
      }
      std::optional<bool> natural = atLeast(env, **r, 0);
      co_return !natural ? mlir::FailureOr<bool>(mlir::failure()) : !*natural;
    }
    std::optional<std::optional<RealRange>> r = (co_await marble::visit(&Bounder::rangeStep, this, f.args[0], env));
    if (!r) {
      co_return mlir::failure();
    }
    co_return !r->has_value() || f.op == FormulaOp::log ||
        x_.less((*r)->lo, x_.number(math::Rational(0))) != math::Truth::no;
  }
  if (f.op == FormulaOp::pow) { // to an index power: real where the base is
    if (math::sort(formulas, f.args[1]) != math::Sort::index) {
      co_return true;
    }
    co_return (co_await marble::visit(&Bounder::complexStep, this, f.args[0], env));
  }
  if (f.op == FormulaOp::constant) {
    co_return false; // consts are given real (Compile.h)
  }
  if (f.op == FormulaOp::scalar_lookup) { // complex where an entry may be (im, pi, consts, Value operations)
    for (const math::ExprId entry : entriesOf(f.name)) {
      std::optional<bool> c = (co_await marble::visit(&Bounder::complexStep, this, entry, env));
      if (!c) {
        co_return mlir::failure();
      }
      if (*c) {
        co_return true;
      }
    }
    co_return false;
  }
  if (f.op == FormulaOp::sum || f.op == FormulaOp::prod) {
    std::optional<normalize::Queries::Opened> opened = cx_.queries.opened(e, env);
    if (!opened) {
      co_return mlir::failure();
    }
    co_return (co_await marble::visit(&Bounder::complexStep, this, opened->body, opened->env));
  }
  const Assumed assumed(*this); // a product is 0, so real, where a bracket of it fails
  if (f.op == FormulaOp::mul && mlir::failed(assumeFactors(e, env))) {
    co_return mlir::failure();
  }
  for (std::size_t k = 0; k < f.args.size(); ++k) {
    const Assumed branch(*this);
    if (f.op == FormulaOp::conditional && k > 0 && mlir::failed(assume(f.args[0], env, k == 1))) {
      co_return mlir::failure();
    }
    std::optional<bool> c = (co_await marble::visit(&Bounder::complexStep, this, f.args[k], env));
    if (!c) {
      co_return mlir::failure();
    }
    if (*c) {
      co_return true;
    }
  }
  co_return false;
}

} // namespace marble::construct
