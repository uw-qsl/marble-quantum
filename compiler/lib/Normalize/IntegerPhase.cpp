// The one reading of a phase (IntegerPhase.h), in three steps that each read the value and stop at the first that
// reads the factor: its arguments as written (phase(e, m), a sign); the arguments with π and im cancelled between them,
// the other factors kept as written (phase(π·e, π·m), exp(2·π·im·e / m)); and the turn of its canonical form. Each
// moves every denominator into the modulus, phase(a / d, m) = phase(a, d·m).

#include "Normalize/IntegerPhase.h"
#include "Normalize/LeastCommonDenominator.h"

#include <algorithm>
#include <span>
#include <utility>
#include <vector>

#include "marble/Support/Check.h"
#include "marble/math/Canonical.h"
#include "marble/math/Views.h"

namespace marble::normalize {
namespace {

using math::ExprId;
using math::Formula;
using math::FormulaOp;
using math::Rational;

bool isIndex(const math::Formulas &formulas, ExprId e) { return math::sort(formulas, e) == math::Sort::index; }

// A factor f written as a / d with d an index formula: a quotient a / d, a fraction p/q, or a power (p/q)^x of a
// positive fraction with an index x decided at least 0 (p^x over q^x) or at most 0 (q^(−x) over p^(−x)), so both
// powers are integers; nullopt for any other factor.
struct Over {
  ExprId a;
  ExprId d;
};

mlir::FailureOr<std::optional<Over>> over(Build &build, const Term &comp, const Env &env, ExprId f) {
  using Out = std::optional<Over>;
  const math::Formulas &formulas = build.queries().formulas();
  const Formula n = math::node(formulas, f);
  const auto integer = [&](const math::Integer &k) {
    return build.formula(Formula{.op = FormulaOp::integer, .number = Rational(k)});
  };
  if (n.op == FormulaOp::quotient && isIndex(formulas, n.args[1])) {
    return Out(Over{.a = n.args[0], .d = n.args[1]});
  }
  if (n.op == FormulaOp::rational) {
    mlir::FailureOr<ExprId> p = integer(n.number.numerator());
    mlir::FailureOr<ExprId> q = integer(n.number.denominator());
    if (mlir::failed(p) || mlir::failed(q)) {
      return mlir::failure();
    }
    return Out(Over{.a = *p, .d = *q});
  }
  if (n.op != FormulaOp::pow || !isIndex(formulas, n.args[1])) {
    return Out();
  }
  const Formula &base = math::node(formulas, n.args[0]);
  if ((base.op != FormulaOp::integer && base.op != FormulaOp::rational) || base.number.sign() <= 0) {
    return Out();
  }
  MARBLE_CHECK(minus, build.formula(Formula{.op = FormulaOp::neg, .args = {n.args[1]}}));
  mlir::FailureOr<bool> up = build.queries().atLeastZero(comp, env, n.args[1]);
  MARBLE_CHECK(down, mlir::failed(up) || *up ? up : build.queries().atLeastZero(comp, env, *minus));
  if (!*up && !*down) {
    return Out();
  }
  const ExprId x = *up ? n.args[1] : *minus;
  mlir::FailureOr<ExprId> p = integer(base.number.numerator());
  mlir::FailureOr<ExprId> q = integer(base.number.denominator());
  if (mlir::failed(p) || mlir::failed(q)) {
    return mlir::failure();
  }
  mlir::FailureOr<ExprId> top = build.formula(Formula{.op = FormulaOp::pow, .args = {*up ? *p : *q, x}});
  mlir::FailureOr<ExprId> bottom = build.formula(Formula{.op = FormulaOp::pow, .args = {*up ? *q : *p, x}});
  if (mlir::failed(top) || mlir::failed(bottom)) {
    return mlir::failure();
  }
  return Out(Over{.a = *top, .d = *bottom});
}

// The turn t of a factor f whose factors (the factors view, Views.h) each have a canonical form c·Π exp(π·im·u)·
// Π (−1)^v, the c multiplying to 1 or −1: f = exp(2πi·t) for t the sum of the u / 2 and v / 2 (and 1 / 2 more for −1),
// as a polynomial. phase(e, m) unfolds to exp(2·π·im·e / m) and an exp of a sum to the product of its terms'
// (Canonical.h), so its turn is e / m: exp(2·π·im·i·j / 2^n) and phase(π·i·j, π·2^n) both have the turn i·j·2^(−n).
// Each factor's canonical form is made on its own, so that a product of sums is never multiplied out, and the first
// factor that is no such product ends the reading. nullopt for any other f, such as an exp with a term of its exponent
// not π·im times something free of π and im: a real exponent (exp(−i)), or an irrational turn (exp(im·i),
// exp(π²·im·i)).
mlir::FailureOr<std::optional<math::PolyId>> turnOf(const Build &build, const Term &comp, const Env &env, ExprId f) {
  using Out = std::optional<math::PolyId>;
  math::Context &ctx = build.queries().context();
  math::Formulas &formulas = build.queries().formulas();
  MARBLE_CHECK(scope, build.queries().scopeOf(comp, env));
  MARBLE_CHECK(factors, build.queries().answered(math::factors(formulas, f)));
  const auto is = [&](math::SymbolId s, math::OpaqueOp op) {
    return ctx.data(s).kind == math::SymbolKind::opaque && ctx.data(s).op == op;
  };
  std::vector<math::PolyId> parts;
  Rational coefficient(1);
  for (const ExprId g : *factors) {
    MARBLE_CHECK(value, build.queries().answered(math::canonical(ctx, formulas, g, *scope)));
    const std::span<const math::Term> product = ctx.terms(*value);
    if (product.size() != 1) {
      return Out();
    }
    coefficient = coefficient * product.front().coefficient;
    for (const math::Factor &factor : ctx.factors(product.front().monomial)) {
      const math::Symbol &data = ctx.data(factor.symbol);
      const Rational half = *Rational::fraction(math::Integer(factor.exponent), math::Integer(2));
      if (data.kind == math::SymbolKind::opaque &&
          (data.op == math::OpaqueOp::pow || data.op == math::OpaqueOp::spow) && data.args.size() == 2 &&
          ctx.constant_value(data.args.front()) == Rational(-1)) {
        MARBLE_CHECK(part, build.queries().answered(ctx.scale(ctx.to_scalar(data.args.back()), half)));
        parts.push_back(*part);
        continue;
      }
      if (data.kind != math::SymbolKind::opaque || data.op != math::OpaqueOp::exp) {
        return Out();
      }
      const std::span<const math::Term> exponent = ctx.terms(data.args.front());
      // A refusal is reported as any question's refusal is (Queries::answered).
      MARBLE_CHECK_OK(build.queries().answered(
          ctx.spend_ops(math::SaturatingCount(exponent.size()) * math::kStepOps, "reading a phase's turn")
              .transform([] { return true; })));
      for (const math::Term &t : exponent) {
        math::PolyId part = ctx.constant(t.coefficient * half);
        std::size_t ims = 0;
        std::size_t pis = 0;
        for (const math::Factor &termFactor : ctx.factors(t.monomial)) {
          if (termFactor.exponent == 1 && is(termFactor.symbol, math::OpaqueOp::im)) {
            ++ims;
            continue;
          }
          if (termFactor.exponent == 1 && is(termFactor.symbol, math::OpaqueOp::pi)) {
            ++pis;
            continue;
          }
          MARBLE_CHECK(power, build.queries().answered(ctx.pow(ctx.symbol(termFactor.symbol), termFactor.exponent)));
          MARBLE_CHECK(next, build.queries().answered(ctx.mul(part, *power)));
          part = *next;
        }
        if (ims != 1 || pis != 1) {
          return Out();
        }
        parts.push_back(part);
      }
    }
  }
  if (coefficient != Rational(1) && coefficient != Rational(-1)) {
    return Out();
  }
  if (coefficient == Rational(-1)) {
    parts.push_back(ctx.constant(*Rational::fraction(math::Integer(1), math::Integer(2))));
  }
  MARBLE_CHECK(turn, build.queries().answered(ctx.sum(parts)));
  return Out(*turn);
}

// The factors of one side of a fraction that read no variable and have a canonical form c·π^a·im^b (c a rational
// number), multiplied into c·π^a·im^b, and the others, kept as written.
struct ConstantFactors {
  Rational coefficient{1};
  std::uint64_t pis = 0;
  std::uint64_t ims = 0;
  std::vector<ExprId> others;
};

mlir::FailureOr<ConstantFactors> constantFactorsOf(const Build &build, const Term &comp, const Env &env, ExprId side) {
  math::Context &ctx = build.queries().context();
  math::Formulas &formulas = build.queries().formulas();
  MARBLE_CHECK(scope, build.queries().scopeOf(comp, env));
  MARBLE_CHECK(factors, build.queries().answered(math::factors(formulas, side)));
  ConstantFactors out;
  for (const ExprId g : *factors) {
    if (math::reads_free(formulas, g)) {
      out.others.push_back(g);
      continue;
    }
    MARBLE_CHECK(value, build.queries().answered(math::canonical(ctx, formulas, g, *scope)));
    const std::span<const math::Term> product = ctx.terms(*value);
    const bool constant =
        product.size() == 1 && std::ranges::all_of(ctx.factors(product.front().monomial), [&](const math::Factor &f) {
          const math::Symbol &data = ctx.data(f.symbol);
          return data.kind == math::SymbolKind::opaque &&
                 (data.op == math::OpaqueOp::pi || data.op == math::OpaqueOp::im);
        });
    if (!constant) {
      out.others.push_back(g);
      continue;
    }
    out.coefficient = out.coefficient * product.front().coefficient;
    for (const math::Factor &f : ctx.factors(product.front().monomial)) {
      (ctx.data(f.symbol).op == math::OpaqueOp::pi ? out.pis : out.ims) += f.exponent;
    }
  }
  return out;
}

// e / m with the constant factors of both sides cancelled by value (constantFactorsOf): e' / m' with e' and m' the
// other factors as written, times the numerator and the denominator of the rational number the constants leave, where
// the π cancel and the im leave an even power (im^2 = −1). phase(π·i, 2·π) is phase(i, 2), and exp(w), which is
// phase(w, 2·π·im) for every w, gives exp(2·π·im·(i + 1)·(i + 2) / 2^n) as phase((i + 1)·(i + 2)·(1 / 2^n), 1): its
// factors as the program wrote them, a product of sums not multiplied out. nullopt where π or an odd power of im is
// left.
mlir::FailureOr<std::optional<std::pair<ExprId, ExprId>>>
withConstantsCancelled(Build &build, const ConstantFactors &top, const ConstantFactors &bottom) {
  using Out = std::optional<std::pair<ExprId, ExprId>>;
  if (top.pis != bottom.pis || top.ims % 2 != bottom.ims % 2) {
    return Out();
  }
  const std::uint64_t ims = top.ims > bottom.ims ? top.ims - bottom.ims : bottom.ims - top.ims;
  const Rational sign = ims % 4 == 0 ? Rational(1) : Rational(-1); // im^(±2k) = (−1)^k
  MARBLE_CHECK(constant, build.queries().answered(math::divide(top.coefficient * sign, bottom.coefficient)));
  MARBLE_CHECK(numerator, build.integer(constant->numerator()));
  MARBLE_CHECK(denominator, build.integer(constant->denominator()));
  std::vector<ExprId> e{*numerator};
  e.insert(e.end(), top.others.begin(), top.others.end());
  std::vector<ExprId> m{*denominator};
  m.insert(m.end(), bottom.others.begin(), bottom.others.end());
  MARBLE_CHECK(a, build.product(e));
  MARBLE_CHECK(d, build.product(m));
  return Out(std::pair(*a, *d));
}

// −m where m is written negative: −x is x, 0 − x is x, a negative literal its magnitude, a product with one the
// product with its magnitude; nullopt for any other m.
mlir::FailureOr<std::optional<ExprId>> unsignedModulus(Build &build, ExprId m) {
  using Out = std::optional<ExprId>;
  const math::Formulas &formulas = build.queries().formulas();
  const Formula n = math::node(formulas, m);
  const auto negativeLiteral = [&](ExprId f) {
    const Formula &g = math::node(formulas, f);
    return g.op == FormulaOp::integer && g.number.sign() < 0;
  };
  if (n.op == FormulaOp::neg) {
    return Out(n.args.front());
  }
  if (n.op == FormulaOp::sub && math::node(formulas, n.args[0]).op == FormulaOp::integer &&
      math::node(formulas, n.args[0]).number.is_zero()) {
    return Out(n.args[1]);
  }
  if (n.op == FormulaOp::integer && n.number.sign() < 0) {
    const mlir::FailureOr<ExprId> magnitude = build.formula(Formula{.op = FormulaOp::integer, .number = -n.number});
    return mlir::failed(magnitude) ? mlir::FailureOr<Out>() : Out(magnitude);
  }
  if (n.op != FormulaOp::mul || std::ranges::count_if(n.args, negativeLiteral) != 1) {
    return Out();
  }
  std::vector<ExprId> factors = n.args;
  for (ExprId &f : factors) {
    if (negativeLiteral(f)) {
      mlir::FailureOr<ExprId> magnitude =
          build.formula(Formula{.op = FormulaOp::integer, .number = -math::node(formulas, f).number});
      MARBLE_CHECK_OK(magnitude);
      f = *magnitude;
    }
  }
  const mlir::FailureOr<ExprId> product = build.product(factors);
  return mlir::failed(product) ? mlir::FailureOr<Out>() : Out(product);
}

// phase(e, m), m an index formula, from its arguments: each round clears one quotient, fraction or power of e, or e's
// canonical form at once, moving its denominator into the modulus; nullopt where e does not clear.
mlir::FailureOr<std::optional<IntegerPhase>> writtenPhaseOf(Build &build, const Term &comp, const Env &env, ExprId e,
                                                            ExprId m) {
  using Out = std::optional<IntegerPhase>;
  const math::Formulas &formulas = build.queries().formulas();
  bool negated = false;
  // Each round replaces one non-index factor by its numerator, a smaller formula, and multiplies the modulus by its
  // denominator, so the loop ends within as many rounds as e has nodes.
  while (!isIndex(formulas, e)) {
    if (const Formula &n = math::node(formulas, e); n.op == FormulaOp::neg) {
      negated = !negated;
      e = n.args.front();
      continue;
    }
    const Formula n = math::node(formulas, e);
    std::vector<ExprId> factors = n.op == FormulaOp::mul ? n.args : std::vector<ExprId>{e};
    auto at = std::ranges::find_if(factors, [&](ExprId f) { return !isIndex(formulas, f); });
    MARBLE_CHECK(split, over(build, comp, env, *at));
    if (!split->has_value()) { // no factor is a quotient: clear the fractions of e as a whole
      MARBLE_CHECK(scope, build.queries().scopeOf(comp, env));
      MARBLE_CHECK(canonical, build.queries().answered(
                                  math::canonical(build.queries().context(), build.queries().formulas(), e, *scope)));
      MARBLE_CHECK(whole, overLeastCommonDenominator(build, comp, env, *canonical));
      if (!whole->has_value()) {
        return Out();
      }
      split = std::optional(Over{.a = (*whole)->numerator, .d = (*whole)->denominator});
      factors = {e};
      at = factors.begin();
    }
    *at = (*split)->a;
    mlir::FailureOr<ExprId> numerator = build.product(factors);
    mlir::FailureOr<ExprId> modulus = build.product({(*split)->d, m});
    if (mlir::failed(numerator) || mlir::failed(modulus)) {
      return mlir::failure();
    }
    e = *numerator;
    m = *modulus;
  }
  // phase(e, −m) = phase(−e, m), both 1 at m = 0, and the classes read a modulus at least 0, so a modulus written
  // negative (−x, 0 − x, a negative literal, or a product with one) moves its sign onto e.
  MARBLE_CHECK(positive, unsignedModulus(build, m));
  if (positive->has_value()) {
    negated = !negated;
    m = **positive;
  }
  if (negated) {
    MARBLE_CHECK(minus, build.formula(Formula{.op = FormulaOp::neg, .args = {e}}));
    e = *minus;
  }
  return Out(IntegerPhase{.e = e, .m = m});
}

} // namespace

mlir::FailureOr<std::optional<IntegerPhase>> integerPhaseOf(Build &build, const Term &comp, const Env &env, ExprId f) {
  using Out = std::optional<IntegerPhase>;
  const math::Formulas &formulas = build.queries().formulas();
  // The arguments as written first: phase(e, m) with m an index formula, and (−1)^e = exp(iπ·e) = phase(e, 2) for
  // every e, a non-integer power being the principal one, so that (−1)^((i + 1)·(j + 1) / 2) is phase((i + 1)·(j + 1),
  // 4). They keep e as the program wrote it, which a reading of its factors may need ((x + 1)·(x + 2)).
  const Formula &n = math::node(formulas, f);
  std::optional<std::pair<ExprId, ExprId>> written;
  if (n.op == FormulaOp::phase && n.args.size() == 2 && isIndex(formulas, n.args[1])) {
    written.emplace(n.args[0], n.args[1]);
  } else if (const std::optional<ExprId> e =
                 n.op == FormulaOp::pow ? math::unimodular_exponent(formulas, f) : std::nullopt) {
    MARBLE_CHECK(two, build.formula(Formula{.number = Rational(2)}));
    written.emplace(*e, *two);
  }
  if (written) {
    MARBLE_CHECK(read, writtenPhaseOf(build, comp, env, written->first, written->second));
    if (read->has_value()) {
      return *read;
    }
  }
  // A factor real by its form (Formula.h, real_by_form) has a real value, so it is a phase only where it is 1 or −1,
  // which a sign spells and the arguments above read: it is turned away before a canonical form is made for it (a sum
  // of indices, a real exponential such as exp(i + j)), which a header's phase pattern would ask of every factor.
  if (math::real_by_form(formulas, f)) {
    return Out();
  }
  // Else π and im cancelled by value between the arguments, the others kept as written: phase(e, m), and exp(w) as
  // phase(w, 2·π·im).
  std::optional<std::pair<ConstantFactors, ConstantFactors>> sides;
  if (n.op == FormulaOp::phase && n.args.size() == 2) {
    MARBLE_CHECK(top, constantFactorsOf(build, comp, env, n.args[0]));
    MARBLE_CHECK(bottom, constantFactorsOf(build, comp, env, n.args[1]));
    sides.emplace(*std::move(top), *std::move(bottom));
  } else if (n.op == FormulaOp::exp && n.args.size() == 1) {
    MARBLE_CHECK(top, constantFactorsOf(build, comp, env, n.args[0]));
    sides.emplace(*std::move(top), ConstantFactors{.coefficient = Rational(2), .pis = 1, .ims = 1, .others = {}});
  }
  if (sides) {
    MARBLE_CHECK(fraction, withConstantsCancelled(build, sides->first, sides->second));
    if (fraction->has_value() && isIndex(formulas, (*fraction)->second)) {
      MARBLE_CHECK(read, writtenPhaseOf(build, comp, env, (*fraction)->first, (*fraction)->second));
      if (read->has_value()) {
        return *read;
      }
    }
  }
  // Else the value: the turn of f's canonical form, factor by factor, cleared to its least common denominator.
  MARBLE_CHECK(turn, turnOf(build, comp, env, f));
  if (!turn->has_value()) {
    return Out();
  }
  MARBLE_CHECK(fraction, overLeastCommonDenominator(build, comp, env, **turn));
  if (!fraction->has_value()) {
    return Out();
  }
  return Out(IntegerPhase{.e = (*fraction)->numerator, .m = (*fraction)->denominator});
}

} // namespace marble::normalize
