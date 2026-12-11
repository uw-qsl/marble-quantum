// A polynomial cleared to its least common denominator (LeastCommonDenominator.h).

#include "Normalize/LeastCommonDenominator.h"

#include <algorithm>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "marble/Support/Check.h"
#include "marble/math/Canonical.h"

namespace marble::normalize {
namespace {

using math::ExprId;
using math::Formula;
using math::FormulaOp;
using math::Rational;

bool isIndex(const math::Formulas &formulas, ExprId e) { return math::sort(formulas, e) == math::Sort::index; }

// Whether p >= 0 is decided everywhere in comp's scope: a constant by its value, else by the decider.
mlir::FailureOr<bool> decidedAtLeastZero(const Build &build, const Term &comp, const Env &env, math::PolyId p) {
  if (const std::optional<Rational> value = build.queries().context().constant_value(p)) {
    return value->sign() >= 0;
  }
  return build.queries().decidedNonnegative(comp, env, p);
}

// A polynomial whose terms have integer coefficients and, as factors, index symbols (variables, parameters, index
// operations) and powers b^x of a prime or a parameter with x >= 0 decided, written as an index formula: 2·i + 2^n
// as 2·i + 2^n, not as the scalar 2.0·i + 2^n that formula_of writes for a polynomial of the scalar sort. nullopt for
// any other polynomial. Where no term has a power, the index polynomial is written by formula_of at once.
mlir::FailureOr<std::optional<ExprId>> indexFormulaOf(Build &build, const Term &comp, const Env &env, math::PolyId p) {
  using Out = std::optional<ExprId>;
  math::Context &ctx = build.queries().context();
  math::Formulas &formulas = build.queries().formulas();
  const auto written = [&](math::PolyId index) {
    return build.queries().answered(math::formula_of(ctx, formulas, index, build.queries().dialect().getBudget()));
  };
  if (ctx.sort(p) == math::Sort::index) {
    MARBLE_CHECK(whole, written(p));
    return Out(*whole);
  }
  math::PolyId whole = ctx.constant(Rational(0), math::Sort::index);
  std::vector<ExprId> summands;
  bool powers = false;
  for (const math::Term &t : ctx.terms(p)) {
    if (!t.coefficient.is_integer()) {
      return Out();
    }
    math::PolyId index = ctx.constant(t.coefficient, math::Sort::index);
    std::vector<ExprId> factors;
    for (const math::Factor &f : ctx.factors(t.monomial)) {
      const math::Symbol &data = ctx.data(f.symbol);
      const math::PolyId symbol = ctx.symbol(f.symbol);
      if (ctx.sort(symbol) == math::Sort::index) {
        MARBLE_CHECK(power, build.queries().answered(ctx.pow(symbol, f.exponent)));
        MARBLE_CHECK(product, build.queries().answered(ctx.mul(index, *power)));
        index = *product;
        continue;
      }
      if (data.kind != math::SymbolKind::power) {
        return Out();
      }
      MARBLE_CHECK(exponent, build.queries().answered(ctx.scale(data.args.front(), Rational(f.exponent))));
      MARBLE_CHECK(nonnegative, decidedAtLeastZero(build, comp, env, *exponent));
      if (!*nonnegative) {
        return Out();
      }
      MARBLE_CHECK(base, data.name.empty()
                             ? build.formula(Formula{.op = FormulaOp::integer, .number = Rational(data.prime)})
                             : build.formula(Formula{.op = FormulaOp::param, .name = data.name}));
      MARBLE_CHECK(power, written(*exponent));
      MARBLE_CHECK(raised, build.formula(Formula{.op = FormulaOp::pow, .args = {*base, *power}}));
      factors.push_back(*raised);
      powers = true;
    }
    MARBLE_CHECK(sum, build.queries().answered(ctx.add(whole, index)));
    whole = *sum;
    MARBLE_CHECK(coefficientAndIndices, written(index));
    factors.insert(factors.begin(), *coefficientAndIndices);
    MARBLE_CHECK(term, build.product(factors));
    summands.push_back(*term);
  }
  if (!powers) {
    MARBLE_CHECK(all, written(whole));
    return isIndex(formulas, *all) ? Out(*all) : Out();
  }
  MARBLE_CHECK(all, build.sum(summands));
  return isIndex(formulas, *all) ? Out(*all) : Out();
}

} // namespace

mlir::FailureOr<std::optional<IndexFraction>> overLeastCommonDenominator(Build &build, const Term &comp, const Env &env,
                                                                         math::PolyId p) {
  using Out = std::optional<IndexFraction>;
  math::Context &ctx = build.queries().context();
  math::Formulas &formulas = build.queries().formulas();
  const std::span<const math::Term> terms = ctx.terms(p);
  // A refusal is reported as any question's refusal is (Queries::answered).
  MARBLE_CHECK_OK(build.queries().answered(
      ctx.spend_ops(math::SaturatingCount(terms.size()) * math::kStepOps, "clearing a phase's denominators")
          .transform([] { return true; })));
  // The powers and the inverses p's terms divide by, each base or inverse once.
  struct Power {
    math::PowerBase base;
    math::PolyId least;
  };
  struct Inverse {
    math::PolyId y;
    std::uint32_t largest = 0;
    std::size_t terms = 0;
  };
  std::vector<Power> powers;
  std::vector<Inverse> inverses;
  std::map<std::pair<std::string, math::Integer>, std::size_t> powerAt; // by the base's name, or its prime
  std::map<std::uint32_t, std::size_t> inverseAt;                       // by the symbol of 1/y
  math::Integer d(1);
  for (const math::Term &t : terms) {
    d = math::lcm(d, t.coefficient.denominator());
    for (const math::Factor &f : ctx.factors(t.monomial)) {
      const math::Symbol &data = ctx.data(f.symbol);
      if (ctx.sort(ctx.symbol(f.symbol)) == math::Sort::index) {
        continue;
      }
      if (data.kind == math::SymbolKind::power) {
        math::PowerBase base = data.prime;
        if (!data.name.empty()) {
          MARBLE_CHECK(parameter, build.queries().answered(ctx.param(data.name)));
          base = *parameter;
        }
        MARBLE_CHECK(exponent, build.queries().answered(ctx.scale(data.args.front(), Rational(f.exponent))));
        const auto [at, added] = powerAt.try_emplace(std::pair(data.name, data.prime), powers.size());
        if (added) {
          powers.push_back(Power{.base = base, .least = ctx.constant(Rational(0), math::Sort::index)});
        }
        math::PolyId &least = powers[at->second].least;
        MARBLE_CHECK(gap, build.queries().answered(ctx.sub(*exponent, least)));
        MARBLE_CHECK(atLeast, decidedAtLeastZero(build, comp, env, *gap));
        if (!*atLeast) {
          MARBLE_CHECK(below, build.queries().answered(ctx.neg(*gap)));
          MARBLE_CHECK(atMost, decidedAtLeastZero(build, comp, env, *below));
          if (!*atMost) {
            return Out();
          }
          least = *exponent;
        }
        continue;
      }
      if (data.kind != math::SymbolKind::opaque || data.op != math::OpaqueOp::inv) {
        return Out();
      }
      const auto [at, added] = inverseAt.try_emplace(f.symbol.value(), inverses.size());
      if (added) {
        inverses.push_back(Inverse{.y = data.args.front()});
      }
      Inverse &inverse = inverses[at->second];
      inverse.largest = std::max(inverse.largest, f.exponent);
      ++inverse.terms;
    }
  }
  if (powers.empty() && inverses.empty()) {
    // Only index symbols: D·p rebuilt term by term in the index sort, since p has the scalar sort and formula_of would
    // write it as a scalar (5.0·i).
    math::PolyId index = ctx.constant(Rational(0), math::Sort::index);
    for (const math::Term &t : terms) {
      math::PolyId term = ctx.constant(t.coefficient * Rational(d), math::Sort::index);
      for (const math::Factor &f : ctx.factors(t.monomial)) {
        MARBLE_CHECK(power, build.queries().answered(ctx.pow(ctx.symbol(f.symbol), f.exponent)));
        MARBLE_CHECK(product, build.queries().answered(ctx.mul(term, *power)));
        term = *product;
      }
      MARBLE_CHECK(sum, build.queries().answered(ctx.add(index, term)));
      index = *sum;
    }
    MARBLE_CHECK(
        a, build.queries().answered(math::formula_of(ctx, formulas, index, build.queries().dialect().getBudget())));
    MARBLE_CHECK(denominator, build.formula(Formula{.op = FormulaOp::integer, .number = Rational(d)}));
    return isIndex(formulas, *a) ? Out(IndexFraction{.numerator = *a, .denominator = *denominator}) : Out();
  }
  // D: the coefficients' denominator, each power of a negative least exponent, each inverse's y to its largest power.
  math::PolyId laurent = ctx.constant(Rational(d));
  for (const Power &power : powers) {
    MARBLE_CHECK(raised, build.queries().answered(ctx.neg(power.least)));
    MARBLE_CHECK(factor, build.queries().answered(ctx.power(power.base, *raised)));
    MARBLE_CHECK(product, build.queries().answered(ctx.mul(laurent, *factor)));
    laurent = *product;
  }
  std::vector<ExprId> denominator;
  MARBLE_CHECK(numberAndPowers, indexFormulaOf(build, comp, env, laurent));
  if (!numberAndPowers->has_value()) {
    return Out();
  }
  denominator.push_back(**numberAndPowers);
  std::vector<ExprId> ys;
  for (const Inverse &inverse : inverses) {
    MARBLE_CHECK(y, indexFormulaOf(build, comp, env, inverse.y));
    MARBLE_CHECK(nonnegative, decidedAtLeastZero(build, comp, env, inverse.y));
    if (!y->has_value() || !*nonnegative) {
      return Out();
    }
    if (inverse.terms != terms.size()) {
      MARBLE_CHECK(belowOne, build.queries().answered(ctx.sub(inverse.y, ctx.constant(Rational(1)))));
      MARBLE_CHECK(positive, decidedAtLeastZero(build, comp, env, *belowOne));
      if (!*positive) {
        return Out();
      }
    }
    ys.push_back(**y);
    MARBLE_CHECK(largest, build.integer(math::Integer(inverse.largest)));
    MARBLE_CHECK(raised, build.formula(Formula{.op = FormulaOp::pow, .args = {**y, *largest}}));
    denominator.push_back(inverse.largest == 1 ? **y : *raised);
  }
  // D·p, term by term: the term's coefficient and powers times D's number and powers, and each y to its largest power
  // less the term's own.
  std::vector<ExprId> numerator;
  for (const math::Term &t : terms) {
    std::vector<ExprId> factors;
    std::vector<std::uint32_t> own(inverses.size(), 0);
    MARBLE_CHECK(scaled, build.queries().answered(ctx.scale(ctx.to_scalar(laurent), t.coefficient)));
    math::PolyId part = *scaled;
    for (const math::Factor &f : ctx.factors(t.monomial)) {
      if (const auto found = inverseAt.find(f.symbol.value()); found != inverseAt.end()) {
        own[found->second] = f.exponent;
        continue;
      }
      MARBLE_CHECK(power, build.queries().answered(ctx.pow(ctx.symbol(f.symbol), f.exponent)));
      MARBLE_CHECK(product, build.queries().answered(ctx.mul(part, *power)));
      part = *product;
    }
    MARBLE_CHECK(written, indexFormulaOf(build, comp, env, part));
    if (!written->has_value()) {
      return Out();
    }
    factors.push_back(**written);
    for (std::size_t k = 0; k < inverses.size(); ++k) {
      const std::uint32_t left = inverses[k].largest - own[k];
      if (left == 0) {
        continue;
      }
      MARBLE_CHECK(times, build.integer(math::Integer(left)));
      MARBLE_CHECK(raised, build.formula(Formula{.op = FormulaOp::pow, .args = {ys[k], *times}}));
      factors.push_back(left == 1 ? ys[k] : *raised);
    }
    MARBLE_CHECK(term, build.product(factors));
    numerator.push_back(*term);
  }
  MARBLE_CHECK(a, build.sum(numerator));
  MARBLE_CHECK(modulus, build.product(denominator));
  return isIndex(formulas, *a) && isIndex(formulas, *modulus)
             ? Out(IndexFraction{.numerator = *a, .denominator = *modulus})
             : Out();
}

} // namespace marble::normalize
