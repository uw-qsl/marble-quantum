// Prices an anchored family's weight (AnchoredWeight.h): the totals Σ_idx |w| and #{w < 0} as exact expressions of a
// few terms whatever the sizes, for ordered pairs, constant extents, a periodic weight, a polynomial with nonnegative
// coefficients (Faulhaber's formula), or a weight that is in each index it reads periodic from a threshold on (a sign
// (−1)^(x + y), an indicator [x == 0]). Comparisons restrict one-index factors to intervals.

#include "marble/math/PolynomialSum.h"

#include "Construct/AnchoredWeight.h"
#include "Construct/AnchoredWeightForms.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <cstdint>
#include <map>

#include "Certify/Decided.h"
#include "Certify/PolySums.h"
#include "Construct/Registers.h"
#include "marble/math/Canonical.h"
#include "marble/math/Rewrite.h"
#include "marble/math/Sorting.h"

namespace marble::construct {

using math::ExprId;
using math::FormulaOp;
using math::Integer;
using math::PolyId;
using math::XId;

namespace {

using weight_forms::Behaviour;
using weight_forms::Eventually;
using weight_forms::Make;
using weight_forms::Pattern;

enum class CountSign : std::uint8_t { negative, positive };

// Σ |w| and the count of weights of the requested sign. For (-1,0,2) the magnitude sum is 3.
struct WeightTotals {
  XId absoluteSum;
  XId signCount;
};

class Totals {
public:
  Totals(MatchContext &cx, const normalize::Env &env, const normalize::Term &comp, const Weight &weight,
         llvm::ArrayRef<PolyId> extents, llvm::ArrayRef<ExprId> sizes)
      : cx_(cx), env_(env), comp_(comp), w_(weight), extents_(extents), sizes_(sizes), make_(cx),
        budget_(cx.queries.dialect().getBudget()) {}

  // none: the weighted leaf is not made (the total would cost more than a few terms, or a formula was refused)
  // NOLINTNEXTLINE(misc-no-recursion): two levels at most: independentProduct's totals have one variable each
  mlir::FailureOr<std::optional<WeightTotals>> sum(CountSign sign) {
    const std::optional<ExprId> magnitude = magnitudeFormula(w_.formula);
    const std::optional<ExprId> selected = signFormula(w_.formula, magnitude, sign);
    if (!magnitude || !selected) {
      return std::optional<WeightTotals>();
    }
    std::optional<WeightTotals> sums;
    if (const std::optional<XId> pairs = orderedPairs()) { // [k < l] over two indices of one extent
      sums = WeightTotals{.absoluteSum = *pairs,
                          .signCount = sign == CountSign::positive ? *pairs : cx_.exact.number(math::Rational(0))};
    } else if (constantExtents()) {
      const std::optional<XId> total = nested(*magnitude);
      const std::optional<XId> count = nested(*selected);
      if (total && count) {
        sums = WeightTotals{.absoluteSum = *total, .signCount = *count};
      }
    }
    if (!sums) {
      MARBLE_CHECK(priced, sumIfFormRecognized(w_.formula, *magnitude, *selected, extents_, sizes_, sign));
      sums = *priced;
    }
    if (sums) {
      return sums;
    }
    if (w_.vars.size() == 1) {
      return sumOnIntervalsIfPossible(sign);
    }
    return independentProduct(sign);
  }

private:
  mlir::FailureOr<std::optional<WeightTotals>> sumIfFormRecognized(ExprId weight, ExprId magnitude, ExprId selected,
                                                                   llvm::ArrayRef<math::PolyId> extents,
                                                                   llvm::ArrayRef<ExprId> sizes, CountSign sign) {
    if (w_.vars.size() == 1) {
      const auto &[name, slot] = w_.vars.front();
      const std::optional<Integer> period =
          Behaviour(cx_.queries.formulas(), name, budget_.construction_plan_size).period(magnitude);
      if (period && *period > Integer(1)) {
        const std::optional<XId> total = periodic(magnitude, *period, sizes[slot]);
        const std::optional<XId> count = periodic(selected, *period, sizes[slot]);
        if (total && count) {
          return std::optional(WeightTotals{.absoluteSum = *total, .signCount = *count});
        }
      } else {
        MARBLE_CHECK(polynomial, polynomialTotals(weight, extents[slot], sign));
        if (polynomial->has_value()) {
          return *polynomial;
        }
      }
    }
    return eventuallyPeriodic(magnitude, selected, sizes);
  }

  // A singleton needs only the value at its index and the test that the index belongs to the range.
  mlir::FailureOr<WeightTotals> singleton(ExprId value, PolyId first, CountSign sign) {
    const auto &[name, slot] = w_.vars.front();
    const math::Context &ctx = cx_.queries.context();
    math::Formulas &fs = cx_.queries.formulas();
    MARBLE_CHECK(at, cx_.queries.answered(math::formula_of(ctx, fs, first, budget_)));
    const math::Substitution sub{.name = name, .path = {}, .image = *at};
    MARBLE_CHECK(closed, cx_.queries.answered(math::substitute(fs, value, {&sub, 1}, budget_)));
    auto &x = cx_.exact;
    const XId w = x.scalar(*closed);
    const XId magnitude = x.abs(w);
    const XId selected = x.quotient(sign == CountSign::negative ? x.sub(magnitude, w) : x.add(magnitude, w),
                                    x.add(magnitude, magnitude));
    const XId t = x.size(first);
    const XId inside = unreadTimes(
        x.mul(x.positive(x.add(t, x.number(math::Rational(1)))), x.positive(x.sub(x.size(extents_[slot]), t))));
    return WeightTotals{.absoluteSum = x.mul(inside, magnitude), .signCount = x.mul(inside, selected)};
  }

  // A prefix ends at max(0,t). For either nonnegative total F, the upper clip is min(F(E), F(max(0,t))).
  mlir::FailureOr<std::optional<WeightTotals>>
  clippedPrefix(PolyId end, ExprId value, ExprId magnitude, ExprId selected, const WeightTotals &full, CountSign sign) {
    auto &q = cx_.queries;
    auto &ctx = q.context();
    auto &x = cx_.exact;
    const XId zero = x.number(math::Rational(0));
    if (const auto literal = ctx.constant_value(end); literal && literal->sign() <= 0) {
      return std::optional(WeightTotals{.absoluteSum = zero, .signCount = zero});
    }
    MARBLE_CHECK(written, q.answered(math::formula_of(ctx, q.formulas(), end, budget_)));
    ExprId size = *written;
    MARBLE_CHECK(nonnegative, q.decidedNonnegative(comp_, env_, end));
    if (!*nonnegative) {
      MARBLE_CHECK(z, cx_.build.integer(0));
      MARBLE_CHECK(one, cx_.build.integer(1));
      MARBLE_CHECK(below, cx_.build.formula(math::Formula{.op = FormulaOp::lt, .args = {size, *z}}));
      MARBLE_CHECK(clipped, cx_.build.formula(math::Formula{.op = FormulaOp::conditional, .args = {*below, *z, size}}));
      // A conditional is scalar-sorted. Its integer value div 1 is a legal sum extent.
      MARBLE_CHECK(index, cx_.build.formula(math::Formula{.op = FormulaOp::div, .args = {*clipped, *one}}));
      size = *index;
      MARBLE_CHECK(poly, q.answered(math::canonical(ctx, q.formulas(), size)));
      end = *poly;
    }
    std::vector<PolyId> extents(extents_.begin(), extents_.end());
    std::vector<ExprId> sizes(sizes_.begin(), sizes_.end());
    const auto slot = w_.vars.front().second;
    extents[slot] = end;
    sizes[slot] = size;
    MARBLE_CHECK(part, sumIfFormRecognized(value, magnitude, selected, extents, sizes, sign));
    if (!part->has_value()) {
      return std::optional<WeightTotals>();
    }
    const auto minimum = [&](XId a, XId b) { return x.neg(x.max(x.neg(a), x.neg(b))); };
    return std::optional(WeightTotals{.absoluteSum = minimum((*part)->absoluteSum, full.absoluteSum),
                                      .signCount = minimum((*part)->signCount, full.signCount)});
  }

  mlir::FailureOr<std::optional<WeightTotals>> sumOnIntervalsIfPossible(CountSign sign) {
    using Out = std::optional<WeightTotals>;
    MARBLE_CHECK(pieces, weightIntervals(cx_, comp_, env_, w_.formula, w_.vars.front().first));
    if (!pieces->has_value()) {
      return Out();
    }
    auto &x = cx_.exact;
    const XId zero = x.number(math::Rational(0));
    const Out empty(WeightTotals{.absoluteSum = zero, .signCount = zero});
    std::vector<XId> totals;
    std::vector<XId> counts;
    for (const WeightInterval &piece : **pieces) {
      auto &ctx = cx_.queries.context();
      const PolyId first = piece.first.value_or(ctx.constant(math::Rational(0)));
      const PolyId past = piece.past.value_or(extents_[w_.vars.front().second]);
      MARBLE_CHECK(width, cx_.queries.answered(ctx.sub(past, first)));
      if (ctx.constant_value(*width) == math::Rational(1)) {
        MARBLE_CHECK(one, singleton(piece.value, first, sign));
        totals.push_back(one->absoluteSum);
        counts.push_back(one->signCount);
        continue;
      }
      const std::optional<ExprId> magnitude = magnitudeFormula(piece.value);
      const std::optional<ExprId> selected = signFormula(piece.value, magnitude, sign);
      if (!magnitude || !selected) {
        return Out();
      }
      MARBLE_CHECK(full, sumIfFormRecognized(piece.value, *magnitude, *selected, extents_, sizes_, sign));
      if (!full->has_value()) {
        return Out();
      }
      const auto prefix = [&](PolyId end) {
        return clippedPrefix(end, piece.value, *magnitude, *selected, **full, sign);
      };
      MARBLE_CHECK(low, piece.first ? prefix(*piece.first) : mlir::FailureOr<Out>(empty));
      MARBLE_CHECK(high, piece.past ? prefix(*piece.past) : full);
      if (!low->has_value() || !high->has_value()) {
        return Out();
      }
      totals.push_back(x.sub((*high)->absoluteSum, (*low)->absoluteSum));
      counts.push_back(x.sub((*high)->signCount, (*low)->signCount));
    }
    return Out(WeightTotals{.absoluteSum = x.add(totals), .signCount = x.add(counts)});
  }

  // For independent factors magnitudes multiply. A negative product has exactly one negative side and a
  // positive other side. Keeping both sign counts excludes zero weights whichever side they occur on.
  // Each axis's totals are a Totals of one variable, whose sum() does not come back here: one level of recursion.
  // NOLINTNEXTLINE(misc-no-recursion): two levels at most: the totals it asks for have one variable each
  mlir::FailureOr<std::optional<WeightTotals>> independentProduct(CountSign sign) {
    using Out = std::optional<WeightTotals>;
    const auto &fs = cx_.queries.formulas();
    const auto &top = math::node(fs, w_.formula);
    if (w_.vars.size() < 2 || top.op != FormulaOp::mul) {
      return Out();
    }
    std::map<std::string, std::vector<ExprId>> factors;
    for (const ExprId f : top.args) {
      const auto names = math::free_variables(fs, f);
      if (names.size() > 1) {
        return Out();
      }
      // Closed factors can be multiplied into any one index's weight.
      factors[names.empty() ? w_.vars.front().first : names.front()].push_back(f);
    }
    auto &x = cx_.exact;
    const XId one = x.number(math::Rational(1));
    XId magnitude = one;
    XId positive = one;
    XId negative = x.number(math::Rational(0));
    for (const auto &[name, slot] : w_.vars) {
      MARBLE_CHECK(product, cx_.build.product(factors.at(name)));
      const Weight local{.formula = *product, .vars = {{name, 0}}};
      Totals axis(cx_, env_, comp_, local, extents_.slice(slot, 1), sizes_.slice(slot, 1));
      MARBLE_CHECK(below, axis.sum(CountSign::negative));
      MARBLE_CHECK(above, axis.sum(CountSign::positive));
      if (!below->has_value() || !above->has_value()) {
        return Out();
      }
      const XId p = (*above)->signCount;
      const XId n = (*below)->signCount;
      const XId nextNegative = x.add(x.mul(negative, p), x.mul(positive, n));
      positive = x.add(x.mul(positive, p), x.mul(negative, n));
      negative = nextNegative;
      magnitude = x.mul(magnitude, (*below)->absoluteSum);
    }
    return Out(WeightTotals{.absoluteSum = unreadTimes(magnitude),
                            .signCount = unreadTimes(sign == CountSign::negative ? negative : positive)});
  }

  // |w| = √(w·w)
  std::optional<ExprId> magnitudeFormula(ExprId weight) {
    const std::optional<ExprId> square = make_.binary(FormulaOp::mul, weight, weight);
    return square ? make_.node(math::Formula{.op = FormulaOp::sqrt, .args = {*square}}) : std::nullopt;
  }
  // [w < 0] = (|w| − w)/(2|w|), [w > 0] = (|w| + w)/(2|w|). Both are zero at w = 0.
  std::optional<ExprId> signFormula(ExprId weight, std::optional<ExprId> magnitude, CountSign sign) {
    if (!magnitude) {
      return std::nullopt;
    }
    const std::optional<ExprId> two = make_.integer(2);
    const std::optional<ExprId> doubled = two ? make_.binary(FormulaOp::mul, *two, *magnitude) : std::nullopt;
    const std::optional<ExprId> numerator =
        make_.binary(sign == CountSign::negative ? FormulaOp::sub : FormulaOp::add, *magnitude, weight);
    return doubled && numerator ? make_.binary(FormulaOp::quotient, *numerator, *doubled) : std::nullopt;
  }

  // The weight [k < l] alone over two indices of one extent E: E(E − 1)/2 pairs, times the extents of the slots it does
  // not read (none: the weight is a bracket of two variables, the group's other slots are unread).
  std::optional<XId> orderedPairs() {
    const math::Formulas &fs = cx_.queries.formulas();
    const math::Formula &f = math::node(fs, w_.formula);
    if (f.op != FormulaOp::lt || f.args.size() != 2 || w_.vars.size() != 2 || w_.below.size() != 1) {
      return std::nullopt;
    }
    const std::size_t first = w_.below.front().first;
    const std::size_t second = w_.below.front().second;
    math::Context &ctx = cx_.queries.context();
    if (!(extents_[first] == extents_[second])) {
      return std::nullopt;
    }
    const math::PolyId e = extents_[first];
    const std::expected<math::PolyId, math::Error> squared = ctx.mul(e, e);
    const std::expected<math::PolyId, math::Error> pairs = squared ? ctx.sub(*squared, e) : squared;
    const std::expected<math::PolyId, math::Error> half =
        pairs ? ctx.scale(*pairs, *math::Rational::fraction(Integer(1), Integer(2))) : pairs;
    return half ? std::optional(unreadTimes(cx_.exact.size(*half))) : std::nullopt;
  }

  // Whether the slots the weight reads have constant extents whose product is within Budget::construction_plan_size
  [[nodiscard]] bool constantExtents() const {
    math::SaturatingCount tuples(1);
    for (const auto &[name, slot] : w_.vars) {
      const std::optional<math::Rational> e = cx_.queries.context().constant_value(extents_[slot]);
      if (!e || !e->is_integer() || e->sign() <= 0) {
        return false;
      }
      tuples = tuples * math::count_of(e->numerator());
      if (tuples.exceeds(budget_.construction_plan_size)) {
        return false;
      }
    }
    return true;
  }

  // the extents of the slots the weight does not read, a factor of every sum
  [[nodiscard]] XId unreadTimes(XId read) const {
    std::vector<XId> factors{read};
    for (std::size_t slot = 0; slot < extents_.size(); ++slot) {
      if (std::ranges::none_of(w_.vars, [&](const auto &v) { return v.second == slot; })) {
        factors.push_back(cx_.exact.size(extents_[slot]));
      }
    }
    return cx_.exact.mul(factors);
  }

  // Σ over every slot the weight reads of `body`, the innermost first
  std::optional<XId> nested(ExprId body) {
    std::optional<ExprId> current = body;
    std::vector<std::pair<std::string, std::size_t>> vars = w_.vars;
    marble::sort(vars, [](const auto &a, const auto &b) { return a.second > b.second; });
    for (const auto &[name, slot] : vars) {
      current = make_.sum(*current, name, sizes_[slot]);
      if (!current) {
        return std::nullopt;
      }
    }
    return unreadTimes(cx_.exact.scalar(*current));
  }

  // (E div M)·(the sum over one period) + the sum over the E mod M index values left: M terms whatever E is
  std::optional<XId> periodic(ExprId body, const Integer &period, ExprId size) {
    const std::string &name = w_.vars.front().first;
    const std::optional<ExprId> modulus = make_.integer(period);
    const std::optional<ExprId> whole = modulus ? make_.binary(FormulaOp::div, size, *modulus) : std::nullopt;
    const std::optional<ExprId> left = modulus ? make_.binary(FormulaOp::mod, size, *modulus) : std::nullopt;
    const std::optional<ExprId> one = modulus ? make_.sum(body, name, *modulus) : std::nullopt;
    const std::optional<ExprId> rest = left ? make_.sum(body, name, *left) : std::nullopt;
    const std::optional<ExprId> times = whole && one ? make_.binary(FormulaOp::mul, *whole, *one) : std::nullopt;
    const std::optional<ExprId> both = times && rest ? make_.binary(FormulaOp::add, *times, *rest) : std::nullopt;
    return both ? std::optional(unreadTimes(cx_.exact.scalar(*both))) : std::nullopt;
  }

  // A weight that in each index v it reads is periodic with a literal period p_v from a literal threshold T_v on
  // (weight_forms::Eventually). Then the values of v in [0, E_v) fall in K_v = min(T_v + p_v, E_v) classes, each with a
  // representative r: below T_v the value r alone, from T_v on the values r, r + p_v, … below E_v,
  // (E_v − r + p_v − 1) div p_v of them. A total is Σ_r w(r) · Π_v count_v(r_v), written once as nested sums over the
  // classes, so the compile builds one formula whatever the literals, and its value at a size visits Π K_v classes: no
  // more than the index values there, nor than the literals give. Example: (−1)^(x + y) over Range L twice has
  // min(2, L) classes each way, |w| = 1 everywhere: L·L.
  std::optional<WeightTotals> eventuallyPeriodic(ExprId magnitude, ExprId selected, llvm::ArrayRef<ExprId> sizes) {
    std::vector<std::pair<ExprId, ExprId>> counts; // each index read: its count by class, the number of its classes
    // The classes at the largest sizes, Π (T_v + p_v), fit in the plan just as every total's terms do.
    math::SaturatingCount tuples(1);
    for (const auto &[name, slot] : w_.vars) {
      Eventually form(cx_.queries.formulas(), name, budget_.construction_plan_size);
      const std::optional<Pattern> a = form.pattern(magnitude);
      const std::optional<Pattern> b = form.pattern(selected);
      if (!a || !b) {
        return std::nullopt;
      }
      const Integer threshold = a->threshold < b->threshold ? b->threshold : a->threshold;
      const Integer period = math::lcm(a->period, b->period);
      tuples = tuples * (math::count_of(threshold) + math::count_of(period));
      if (tuples.exceeds(budget_.construction_plan_size)) {
        return std::nullopt;
      }
      const std::optional<std::pair<ExprId, ExprId>> count = classes(name, sizes[slot], threshold, period);
      if (!count) {
        return std::nullopt;
      }
      counts.push_back(*count);
    }
    const std::optional<XId> total = overClasses(magnitude, counts);
    const std::optional<XId> count = overClasses(selected, counts);
    return total && count ? std::optional(WeightTotals{.absoluteSum = *total, .signCount = *count}) : std::nullopt;
  }

  // (the number of values of the index `name` that its class stands for, a formula of the index: [v < T] +
  // [T ≤ v]·((E − v + p − 1) div p); the number of its classes, min(T + p, E) =
  // E − (E − (T + p))·(1 − 1 div (E div (T + p) + 1)), in the integer operations a shape is evaluated in)
  std::optional<std::pair<ExprId, ExprId>> classes(const std::string &name, ExprId extent, const Integer &threshold,
                                                   const Integer &period) {
    const std::optional<ExprId> v = make_.node(math::Formula{.op = FormulaOp::variable, .name = name});
    const std::optional<ExprId> literalT = make_.integer(threshold);
    const std::optional<ExprId> literalP = make_.integer(period);
    const std::optional<ExprId> literalK = make_.integer(threshold + period);
    const std::optional<ExprId> one = make_.integer(1);
    if (!v || !literalT || !literalP || !literalK || !one) {
      return std::nullopt;
    }
    const auto bin = [&](FormulaOp op, std::optional<ExprId> a, std::optional<ExprId> b) {
      return a && b ? make_.binary(op, *a, *b) : std::optional<ExprId>();
    };
    const std::optional<ExprId> below = bin(FormulaOp::lt, v, literalT);
    const std::optional<ExprId> from = bin(FormulaOp::le, literalT, v);
    const std::optional<ExprId> many =
        bin(FormulaOp::div, bin(FormulaOp::sub, bin(FormulaOp::add, extent, literalP), bin(FormulaOp::add, v, one)),
            literalP);
    const std::optional<ExprId> count = bin(FormulaOp::add, below, bin(FormulaOp::mul, from, many));
    const std::optional<ExprId> reached = bin(
        FormulaOp::sub, one, bin(FormulaOp::div, one, bin(FormulaOp::add, bin(FormulaOp::div, extent, literalK), one)));
    const std::optional<ExprId> least =
        bin(FormulaOp::sub, extent, bin(FormulaOp::mul, bin(FormulaOp::sub, extent, literalK), reached));
    return count && least ? std::optional(std::pair(*count, *least)) : std::nullopt;
  }

  // Σ over the classes of every index read (the innermost the last) of `body` times the classes' counts, times the
  // unread extents: one formula, its sums built once
  std::optional<XId> overClasses(ExprId body, const std::vector<std::pair<ExprId, ExprId>> &counts) {
    std::optional<ExprId> current = body;
    for (const auto &[count, least] : counts) {
      current = current ? make_.binary(FormulaOp::mul, *current, count) : std::nullopt;
    }
    for (std::size_t v = counts.size(); v-- > 0;) {
      current = current ? make_.sum(*current, w_.vars[v].first, counts[v].second) : std::nullopt;
    }
    return current ? std::optional(unreadTimes(cx_.exact.scalar(*current))) : std::nullopt;
  }

  // A polynomial weight in the one index, every coefficient decided nonnegative: Σ_(p < E) w(p) by Faulhaber's formula
  // (certify::sumOver), no sign changes, no negatives. none: not of that form.
  mlir::FailureOr<std::optional<WeightTotals>> polynomialTotals(ExprId weight, math::PolyId extent, CountSign sign) {
    math::Context &ctx = cx_.queries.context();
    const std::string &name = w_.vars.front().first;
    const std::expected<math::PolyId, math::Error> poly = math::canonical(ctx, cx_.queries.formulas(), weight);
    if (!poly) {
      return std::optional<WeightTotals>();
    }
    certify::IndexPoly coefficients; // by the exponent of the index
    for (const math::Term &t : ctx.terms(*poly)) {
      std::uint32_t exponent = 0;
      std::expected<math::PolyId, math::Error> part = ctx.constant(t.coefficient);
      for (const math::Factor &f : ctx.factors(t.monomial)) {
        const math::Symbol &s = ctx.data(f.symbol);
        if (s.kind == math::SymbolKind::var && s.name == name && s.path.empty()) {
          exponent = f.exponent;
        } else if (s.kind == math::SymbolKind::param ||
                   (s.kind == math::SymbolKind::power &&
                    std::ranges::all_of(s.args, [&](math::PolyId a) { return certify::parametersOnly(ctx, a); }))) {
          const std::expected<math::PolyId, math::Error> power = ctx.pow(ctx.symbol(f.symbol), f.exponent);
          part = power && part ? ctx.mul(*part, *power) : std::unexpected(power ? part.error() : power.error());
        } else {
          return std::optional<WeightTotals>(); // another kind of factor: a lookup, a div
        }
      }
      if (!part) {
        return std::optional<WeightTotals>();
      }
      if (coefficients.size() <= exponent) {
        coefficients.resize(exponent + 1, ctx.constant(math::Rational(0)));
      }
      const std::expected<math::PolyId, math::Error> sum = ctx.add(coefficients[exponent], *part);
      if (!sum) {
        return std::optional<WeightTotals>();
      }
      coefficients[exponent] = *sum;
    }
    for (const math::PolyId c : coefficients) {
      MARBLE_CHECK(nonnegative, cx_.queries.decidedNonnegative(comp_, env_, c));
      if (!*nonnegative) {
        return std::optional<WeightTotals>();
      }
    }
    const std::expected<math::PolyId, math::Error> total =
        math::sum_polynomial_over_interval(ctx, coefficients, ctx.constant(math::Rational(0)), extent);
    if (!total) {
      return std::optional<WeightTotals>();
    }
    auto &x = cx_.exact;
    XId count = x.number(math::Rational(0));
    if (sign == CountSign::positive && !coefficients.empty()) {
      // At zero only the constant contributes. At every positive index a polynomial with nonnegative
      // coefficients is positive exactly when its value at one is nonzero (v/v is [v != 0]).
      MARBLE_CHECK(atOne, cx_.queries.answered(ctx.sum(coefficients)));
      const XId c = x.size(coefficients.front());
      const XId v = x.size(*atOne);
      const XId e = x.size(extent);
      const XId first = x.positive(e);
      count = unreadTimes(x.add(x.mul(first, x.quotient(c, c)), x.mul(x.sub(e, first), x.quotient(v, v))));
    }
    return std::optional(WeightTotals{.absoluteSum = unreadTimes(x.size(*total)), .signCount = count});
  }

  MatchContext &cx_;
  const normalize::Env &env_;
  const normalize::Term &comp_;
  const Weight &w_;
  llvm::ArrayRef<PolyId> extents_;
  llvm::ArrayRef<ExprId> sizes_;
  Make make_;
  const math::Budget &budget_;
};

} // namespace

mlir::FailureOr<std::optional<IndexWeight>> planWeight(MatchContext &cx, const normalize::Env &env,
                                                       const FamilyGroup &g) {
  if (!g.weight) {
    return std::optional<IndexWeight>();
  }
  // a weight table (2^W entries on the indices' W qubits) past the budget is no leaf, where the sizes are constants
  std::uint64_t bits = 0;
  bool constants = true;
  for (const math::PolyId e : g.extents) {
    const std::optional<math::Rational> v = cx.queries.context().constant_value(e);
    if (!v || !v->is_integer() || v->sign() <= 0) {
      constants = false;
      break;
    }
    bits += (v->numerator() - Integer(1)).bits(); // w(e) qubits
  }
  if (constants &&
      (bits >= 63 || cx.queries.dialect().getBudget().construction_plan_size < (std::uint64_t{1} << bits))) {
    return std::optional<IndexWeight>();
  }
  const auto &comp = cx.queries.terms().at(g.monomials.front().comp);
  MARBLE_CHECK(sums, Totals(cx, env, comp, *g.weight, g.extents, g.sizes).sum(CountSign::negative));
  if (!sums->has_value()) {
    return std::optional<IndexWeight>();
  }
  return std::optional(
      IndexWeight{.weight = *g.weight, .total = (*sums)->absoluteSum, .negatives = (*sums)->signCount});
}

mlir::FailureOr<XId> weightAt(LowerContext &lx, const IndexWeight &w, llvm::ArrayRef<std::uint64_t> at) {
  normalize::FormulaBuilder build(lx.queries);
  std::vector<math::Substitution> subs;
  for (const auto &[name, slot] : w.weight.vars) {
    MARBLE_CHECK(image, build.integer(static_cast<std::int64_t>(at[slot])));
    subs.push_back(math::Substitution{.name = name, .path = {}, .image = *image});
  }
  const std::optional<ExprId> closed = lx.queries.answered(
      math::substitute(lx.queries.formulas(), w.weight.formula, subs, lx.queries.dialect().getBudget()));
  if (!closed) {
    return mlir::failure();
  }
  return valueAt(lx, lx.exact.scalar(*closed), "an anchored family's weight");
}

} // namespace marble::construct
