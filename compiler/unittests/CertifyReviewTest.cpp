// The unit
// tests of what the soundness suite (tests/test_certificate_review_c.py) reaches through programs.

#include "marble/math/PolynomialSum.h"

#include <gtest/gtest.h>

#include "Certify/PolySums.h"
#include "Certify/RationalFunction.h"
#include "Certify/Ritz.h"
#include "Certify/Thresholds.h"
#include "Certify/Tight.h"
#include "Certify/Verdicts.h"

namespace marble::certify {
namespace {

using math::Integer;
using math::PolyId;
using math::Rational;
using math::XId;

struct World {
  math::Context ctx{*math::Domain::parse("N >= 1")};
  math::Formulas formulas;
  math::ExactExprs x{ctx, formulas};
  PolyId n = ctx.symbol(*ctx.param("N"));
  Failures failures;
  PolyId constant(std::int64_t v) { return ctx.constant(Rational(v)); }
  // Σ_(i < N) i^power
  PolyId moment(std::size_t power) {
    IndexPoly poly(power + 1, constant(0));
    poly[power] = constant(1);
    return *math::sum_polynomial_over_interval(ctx, poly, constant(0), n);
  }
};

// An error of the algebra is a refusal (a budget's, an undecided answer's) and leaves the candidate unbuilt, or it is
// the compiler's own and is kept to be reported (10): neither is swallowed as a
// decline. A starved context's sum is the first kind.
TEST(FailuresTest, OnlyARefusalLeavesACandidateUnbuiltInSilence) {
  Failures failures;
  EXPECT_EQ(failures.keep(std::expected<int, math::Error>(5)), std::optional<int>(5));
  EXPECT_FALSE(failures.first().has_value());
  EXPECT_FALSE(
      failures.keep(std::expected<int, math::Error>(math::over_resource("test.site", "work", 12, 10, "a budget"))));
  EXPECT_FALSE(failures.keep(std::expected<int, math::Error>(math::refuse_undecided("test.site", "undecided"))));
  EXPECT_FALSE(failures.first().has_value()) << "a budget's and an undecided refusal are not faults";
  EXPECT_FALSE(failures.keep(std::expected<int, math::Error>(math::fail(math::ErrorCode::misuse, "first"))));
  EXPECT_FALSE(failures.keep(std::expected<int, math::Error>(math::fail(math::ErrorCode::internal, "second"))));
  ASSERT_TRUE(failures.first().has_value());
  EXPECT_EQ(failures.first()->message, "first") << "the first fault stays";

  math::Budget tight;
  tight.compilation_steps = 1;
  math::Context starved{*math::Domain::parse("N >= 1"), tight};
  const PolyId n = starved.symbol(*starved.param("N"));
  const IndexPoly poly(40, starved.constant(Rational(1)));
  Failures sums;
  std::expected<PolyId, math::Error> sum =
      math::sum_polynomial_over_interval(starved, poly, starved.constant(Rational(0)), n);
  EXPECT_FALSE(sums.keep(std::move(sum)).has_value()) << "the sum is refused by the meter";
  EXPECT_FALSE(sums.first().has_value()) << "and that is a refusal";
}

// Two vectors 1 and i of Range N are independent from N = 2 (det G = N²(N² − 1)/12 is 0 at N = 1, where i is the zero
// vector): the Gram minors' thresholds are the bound's, and the fault ritz-rank-unchecked (the minors dropped) leaves
// no threshold at all. The three-vector test cannot tell: there the discriminant's threshold N ≥ 3 is the minors' too.
TEST(RitzReviewTest, TwoVectorsAreIndependentFromTwoSizes) {
  World w;
  std::vector<std::vector<PolyId>> gram(2);
  std::vector<std::vector<PolyId>> b(2);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      gram[i].push_back(w.moment(i + j));
      b[i].push_back(w.moment(i + j + 1)); // any symmetric entries
    }
  }
  const std::optional<RitzBound> r = ritz(w.x, w.failures, gram, b);
  ASSERT_TRUE(r.has_value());
  ASSERT_TRUE(r->from.contains("N")) << "the minors N > 0 and N·Σi² − (Σi)² > 0 are thresholds";
  EXPECT_EQ(r->from.at("N"), Integer(2));
}

// The growth of 2^((2^70 + 1)·n) against 2^(2^70·n) is the difference of two exponents a double cannot tell apart:
// α/hi is unbounded, and α/lo is no limit (not tight with a constant).
TEST(TightReviewTest, ExponentsThatDifferBeyondADoubleAreTold) {
  math::Context cn{*math::Domain::parse("n >= 1")};
  math::Formulas formulas;
  math::ExactExprs x{cn, formulas};
  Failures failures;
  const PolyId n = cn.symbol(*cn.param("n"));
  const auto power2 = [&](const Integer &slope) {
    const PolyId exponent = *cn.scale(n, Rational(slope));
    return x.size(*cn.power(math::PowerBase(Integer(2)), exponent));
  };
  const Integer big = math::power2(70);
  const XId alpha = power2(big + Integer(1));
  const XId below = power2(big);
  math::Names names;
  names.params["n"] = Integer(3);
  EXPECT_TRUE(ratioUnbounded(x, failures, alpha, below, names));
  EXPECT_FALSE(ratioUnbounded(x, failures, below, alpha, names));
  EXPECT_FALSE(tightByLimit(x, failures, alpha, below, names).has_value()) << "α/lo = 2^n grows: no constant";
  FractionReader reader(x, failures);
  const std::optional<Fraction> a = reader.read(alpha);
  const std::optional<Fraction> l = reader.read(below);
  ASSERT_TRUE(a && l);
  const std::optional<math::Term> da = reader.dominant(a->num);
  const std::optional<math::Term> dl = reader.dominant(l->num);
  ASSERT_TRUE(da && dl);
  const std::optional<Weight> wa = reader.weight(*da);
  const std::optional<Weight> wl = reader.weight(*dl);
  ASSERT_TRUE(wa && wl);
  EXPECT_TRUE(*wl < *wa);
  EXPECT_FALSE(*wa == *wl);
}

// A table's entry that reads the size has no one value: read as a polynomial it is none, whatever sizes the Names
// hold, so no bound freezes it at one size (3 − 2n read at n = 1 as the constant 1 gave lo = 9 at n = 3, where σ₁ is
// 5). An entry that is a number is that number, and a sum with the size reads as it did.
TEST(FractionReaderTest, ATableEntryThatReadsTheSizeIsNoConstant) {
  math::Context cn{*math::Domain::parse("n >= 1")};
  math::Formulas formulas;
  math::ExactExprs x{cn, formulas};
  Failures failures;
  const PolyId n = cn.symbol(*cn.param("n"));
  const auto formula = [&](std::string_view text) { return *math::parse_formula(formulas, text); };
  const std::vector<math::ExprId> reads{formula("3 - 2 * n")};
  const std::vector<math::ExprId> fixed{formula("5/2")};
  x.declare_table("w", reads);
  x.declare_table("v", fixed);
  math::Names names; // a target's Names, as the first target's were once given to the reader
  names.params["n"] = Integer(1);
  names.tables["w"] = math::Names::Table{.extents = {Integer(1)}, .entries = reads};
  names.tables["v"] = math::Names::Table{.extents = {Integer(1)}, .entries = fixed};
  const XId w = x.scalar(formula("@w{0}"));
  const XId v = x.scalar(formula("@v{0}"));
  EXPECT_FALSE(polynomialOf(x, failures, w, names).has_value());
  EXPECT_FALSE(polynomialOf(x, failures, x.add(x.size(n), w), names).has_value());
  const PolyId half5 = cn.constant(*Rational::fraction(Integer(5), Integer(2)));
  EXPECT_EQ(polynomialOf(x, failures, v, names), half5);
  EXPECT_EQ(polynomialOf(x, failures, x.add(x.size(n), v), names), *cn.add(n, half5));
  // the bound itself is evaluated at its own size by the math library: 3 − 2n is −3 at n = 3
  names.params["n"] = Integer(3);
  const std::expected<XId, math::Error> at = x.at(w, names);
  ASSERT_TRUE(at.has_value());
  EXPECT_EQ(x.rational(*at), Rational(-3));
  EXPECT_FALSE(failures.first().has_value());
}

// [every parameter at least its threshold] as an indicator, 0 below the threshold and 1 from it; where a step of it
// could not be finished (the meter refused it), there is no indicator: a 1 with the factor left out would claim a
// character's bound at the sizes below its threshold (a step that could not be finished claims nothing).
TEST(IndicatorTest, AnIndicatorThatCouldNotBeFinishedClaimsNothing) {
  World w;
  const Thresholds from{{"N", Integer(3)}};
  const std::optional<XId> indicator = asIndicator(w.x, w.failures, from);
  ASSERT_TRUE(indicator.has_value());
  for (const std::int64_t n : {1, 2, 3, 4}) {
    math::Names at;
    at.params["N"] = Integer(n);
    EXPECT_EQ(w.x.rational(*w.x.at(*indicator, at)), Rational(n >= 3 ? 1 : 0)) << n;
  }
  EXPECT_EQ(asIndicator(w.x, w.failures, Thresholds{}), w.x.number(Rational(1))) << "no threshold: everywhere";
  EXPECT_FALSE(w.failures.first().has_value());

  math::Budget starved;
  starved.value_size = 1; // N − 2 has two terms
  math::Context ctx{*math::Domain::parse("N >= 1"), starved};
  math::Formulas formulas;
  math::ExactExprs x{ctx, formulas};
  Failures failures;
  EXPECT_FALSE(asIndicator(x, failures, from).has_value()) << "N − 2 past the nodes budget: no indicator, not 1";
  EXPECT_FALSE(failures.first().has_value()) << "a refusal, not a fault";
}

// The indicator's last builders (ExactExprs' size, positive, mul and number) return an expression even after the
// meter in force refused: a refusal there leaves no indicator either, with one threshold and with none. The polynomial
// N − 2 is made first, so the threshold's own steps reuse it; the scope refuses before the indicator's first node.
TEST(IndicatorTest, ARefusalInTheIndicatorsLastBuildersClaimsNothing) {
  const Thresholds from{{"N", Integer(3)}};
  Failures failures;
  const auto prepared = [](math::Context &ctx) {
    ASSERT_TRUE(ctx.sub(ctx.symbol(*ctx.param("N")), ctx.constant(Rational(2))).has_value());
  };
  {
    math::Context ctx{*math::Domain::parse("N >= 1")};
    math::Formulas formulas;
    math::ExactExprs x{ctx, formulas};
    prepared(ctx);
    const math::MeterScope room(ctx, math::ScopeKind::certificate,
                                ctx.budget().compilation_steps); // room to hold them: an indicator
    EXPECT_TRUE(asIndicator(x, failures, from).has_value());
    EXPECT_TRUE(asIndicator(x, failures, Thresholds{}).has_value());
    EXPECT_FALSE(room.refusal().has_value());
  }
  {
    math::Context ctx{*math::Domain::parse("N >= 1")};
    math::Formulas formulas;
    math::ExactExprs x{ctx, formulas};
    prepared(ctx);
    const math::MeterScope full(ctx, math::ScopeKind::certificate, 0);
    EXPECT_FALSE(ctx.spend_ops(math::SaturatingCount(math::kStepOps), "a step past the scope's").has_value());
    EXPECT_FALSE(asIndicator(x, failures, from).has_value()) << "size(N − 2) after the refusal: no indicator";
    EXPECT_TRUE(full.refusal().has_value()) << "the case is a refusal met by the last builders";
  }
  {
    math::Context ctx{*math::Domain::parse("N >= 1")};
    math::Formulas formulas;
    math::ExactExprs x{ctx, formulas};
    const math::MeterScope full(ctx, math::ScopeKind::certificate, 0);
    EXPECT_FALSE(ctx.spend_ops(math::SaturatingCount(math::kStepOps), "a step past the scope's").has_value());
    EXPECT_FALSE(asIndicator(x, failures, Thresholds{}).has_value()) << "the number 1 after the refusal";
    EXPECT_TRUE(full.refusal().has_value());
  }
  EXPECT_FALSE(failures.first().has_value()) << "refusals, not faults";
}

// A lower bound above an upper bound that is below α is as much a bug as one above α: lo ≤ hi at every target.
TEST(VerdictsReviewTest, ALowerBoundAboveAnUpperBoundIsFlagged) {
  World w;
  std::vector<math::Names> targets;
  for (const std::int64_t n : {2, 8}) {
    math::Names names;
    names.params["N"] = Integer(n);
    targets.push_back(names);
  }
  const auto run = [&](std::int64_t lo, std::int64_t hi, std::int64_t alpha) {
    Facts facts;
    facts.lo.push_back(Bound{.value = w.x.number(Rational(lo)), .rule = "a lower bound", .from = {}});
    facts.hi.push_back(Bound{.value = w.x.number(Rational(hi)), .rule = "an upper bound", .from = {}});
    const math::Names fixed;
    BoundValues values(w.x, w.failures, targets.front(), fixed);
    VerdictMemos memos(w.x.context());
    CertificatePublication publication;
    return certified(values, w.failures, memos, facts, w.x.number(Rational(alpha)), false, {}, true, 10, publication);
  };
  const Certified crossed = run(3, 2, 4); // lo ≤ α, hi ≤ α, but lo > hi
  ASSERT_TRUE(crossed.violated.has_value());
  EXPECT_EQ(crossed.violated->rule, "a lower bound");
  EXPECT_FALSE(run(2, 3, 4).violated.has_value());
  EXPECT_FALSE(run(2, 2, 4).violated.has_value()) << "lo = hi is exact, not crossed";
}

} // namespace
} // namespace marble::certify
