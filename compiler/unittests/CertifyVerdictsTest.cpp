// The certificate's report fields from facts given by hand (Certify/Verdicts.h): the
// invariant lo ≤ α flagged, tight and not tight, the other bounds listed.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "CertifyVerdictsFixture.h"
#include "marble/math/BudgetStops.h"

namespace marble::certify {
namespace {

using math::Integer;
using math::Rational;
using math::XId;

using testing::Fixture;
using testing::TestCertificate;

TEST(VerdictsTest, ATargetReevaluatesABoundWhenThereIsRoom) {
  Fixture f;
  const math::Names fixed;
  // a product whose points are visited: no closed form reads a comparison that is not linear in its variable
  const Bound product{.value =
                          f.x.scalar(*math::parse_formula(f.formulas, "prod $i : Range N. 2.0 ^ [$i * $i < N * N]")),
                      .rule = "two for each index",
                      .from = {}};
  for (const math::Names &names : f.targets) {
    SCOPED_TRACE(names.params.at("N").text());
    BoundValues values(f.x, f.failures, names, fixed);
    {
      math::BudgetStops::Causes causes;
      const math::BudgetStops stops(f.ctx, causes);
      const math::MeterScope cut(f.ctx, math::ScopeKind::certificate, 0);
      EXPECT_FALSE(values.at(product).has_value());
      ASSERT_TRUE(causes.contains("certificate_steps_per_size"));
      EXPECT_FALSE(cut.stopped());
    }
    const auto answer = values.at(product);
    EXPECT_TRUE(answer.has_value());
    if (!answer) {
      continue;
    }
    EXPECT_EQ(answer->exact, f.x.pow(f.number(2), f.x.number(Rational(names.params.at("N")))));
    const math::MeterScope noRoom(f.ctx, math::ScopeKind::certificate, 0);
    EXPECT_EQ(values.at(product), answer);
    EXPECT_FALSE(noRoom.stopped());
  }
}

TEST(VerdictsTest, APricedBoundSurvivesAnEarlierRefusal) {
  Fixture f;
  const math::Names fixed;
  const Bound root{.value = f.x.sqrt(f.number(2)), .rule = "a priced upper bound", .from = {}};
  BoundValues values(f.x, f.failures, f.targets.front(), fixed);
  {
    const math::MeterScope cut(f.ctx, math::ScopeKind::decision, 0);
    ASSERT_FALSE(f.ctx.spend_ops(math::SaturatingCount(math::kStepOps), "an earlier calculation"));
    values.seed(root.value, BoundValue{.exact = root.value, .positive = true});
  }
  const auto answer = values.at(root);
  ASSERT_TRUE(answer.has_value());
  EXPECT_EQ(answer->exact, root.value);
  EXPECT_DOUBLE_EQ(f.x.approx(answer->exact).real(), std::sqrt(2.0));
}

TEST(VerdictsTest, ATargetBoundReadForwardsAFunctionsFault) {
  Fixture f;
  const auto check = f.x.function("checked bound",
                                  [](std::span<const Integer> indices,
                                     const math::Context &) -> std::expected<std::optional<Integer>, math::Error> {
                                    if (indices.front() == Integer(2)) {
                                      return math::internal_error("a bound failed its check at N = 2");
                                    }
                                    return std::optional(indices.front());
                                  });
  const auto value = f.x.call(check, std::vector{f.n()});
  ASSERT_TRUE(value);
  Facts facts;
  facts.lo.push_back(Bound{.value = *value, .rule = "a checked bound", .from = {}});
  const TestCertificate first = f.run(facts, f.number(64));
  EXPECT_EQ(first.report.lo.decimal, "unknown");
  ASSERT_TRUE(f.failures.first());
  EXPECT_EQ(f.failures.first()->code, math::ErrorCode::internal);
  EXPECT_FALSE(f.ctx.meter_refusal());
  const math::Names fixed;
  BoundValues other(f.x, f.failures, f.targets.back(), fixed);
  EXPECT_TRUE(other.at(facts.lo.front()));
}

// A lower bound above α at a target is a violation of lo ≤ α (a soundness bug in α or in the bound), named with its
// rule and value; one at α is not.
TEST(VerdictsTest, ALowerBoundAboveAlphaIsFlagged) {
  Fixture f;
  Facts facts;
  facts.lo.push_back(Bound{.value = f.number(5), .rule = "a bad bound", .from = {}});
  const TestCertificate bad = f.run(facts, f.number(4));
  ASSERT_TRUE(bad.violated.has_value());
  EXPECT_EQ(bad.violated->rule, "a bad bound");
  EXPECT_EQ(bad.violated->size, "N = 2");
  EXPECT_EQ(bad.violated->alpha, "4.000000000");
  facts.lo.front().value = f.number(4);
  EXPECT_FALSE(f.run(facts, f.number(4)).violated.has_value());
}

// Of two bounds whose order crosses between sizes (10 is stronger at N = 2 and 8, N at N = 64), each size keeps the
// stronger there, and a bound below its threshold at a size (100 from N = 8) is not kept there: whatever other sizes
// are requested and in whatever order (both orders of a pair, all six of a triple). Each size is certified on its own.
TEST(VerdictsTest, EachSizeKeepsItsOwnBoundWhateverTheOtherSizes) {
  Fixture f;
  const std::vector<Bound> crossing{Bound{.value = f.number(10), .rule = "ten", .from = {}},
                                    Bound{.value = f.n(), .rule = "N", .from = {}}};
  const std::vector<Bound> fromEight{Bound{.value = f.number(100), .rule = "from 8", .from = {{"N", Integer(8)}}},
                                     Bound{.value = f.number(1), .rule = "one", .from = {}}};
  std::vector<std::vector<std::int64_t>> orders;
  for (std::vector<std::int64_t> sizes : {std::vector<std::int64_t>{2, 64}, std::vector<std::int64_t>{2, 8, 64}}) {
    do { // sizes start sorted: every permutation once
      orders.push_back(sizes);
    } while (std::ranges::next_permutation(sizes).found);
  }
  ASSERT_EQ(orders.size(), 2U + 6U);
  for (const std::vector<std::int64_t> &order : orders) {
    std::vector<math::Names> targets;
    for (const std::int64_t n : order) {
      math::Names names;
      names.params["N"] = Integer(n);
      targets.push_back(names);
    }
    const math::Names fixed;
    for (std::size_t k = 0; k < targets.size(); ++k) {
      const math::Names &names = targets[k];
      const std::int64_t n = order[k];
      BoundValues values(f.x, f.failures, names, fixed);
      EXPECT_EQ(pick(values, crossing, Pick::greatest), n < 10 ? 0U : 1U) << n;
      EXPECT_EQ(strongerAt(values, crossing[1], crossing[0], Pick::greatest), n > 10) << n;
      EXPECT_EQ(pick(values, fromEight, Pick::greatest), n < 8 ? 1U : 0U) << n;
    }
  }
}

// α against lo: the same bound is tight with C = 1; a bound 1 − 1/N of it with C = 17/16 from N₀ = 17; and an upper
// bound N below α = N² (not tight, with the upper bound's rule as its witness).
TEST(VerdictsTest, TightAndNotTight) {
  Fixture f;
  const XId alpha = f.n();
  Facts facts;
  facts.lo.push_back(Bound{.value = alpha, .rule = "α itself", .from = {}});
  const TestCertificate same = f.run(facts, alpha);
  EXPECT_EQ(same.report.verdicts.tight, "yes");
  EXPECT_EQ(same.report.verdicts.constant, "1");

  Facts below; // lo = N − 1 against α = N: α/lo = N/(N − 1) ≤ 17/16 from N = 17
  below.lo.push_back(Bound{.value = f.x.sub(f.n(), f.number(1)), .rule = "N − 1", .from = {}});
  const TestCertificate close = f.run(below, f.n());
  EXPECT_EQ(close.report.verdicts.tight, "yes");
  EXPECT_EQ(close.report.verdicts.constant, "1.062500000");
  ASSERT_EQ(close.report.verdicts.tightFrom.size(), 1U);
  EXPECT_EQ(close.report.verdicts.tightFrom.front().second, "17");

  Facts upper; // α = N², an upper bound N: r ≥ N/1 grows
  upper.hi.push_back(Bound{.value = f.n(), .rule = "an upper bound N", .from = {}});
  const TestCertificate loose = f.run(upper, f.x.mul(f.n(), f.n()));
  EXPECT_EQ(loose.report.verdicts.tight, "no");
  EXPECT_EQ(loose.report.verdicts.tightWitness, "an upper bound N");
}

// Of two tight claims the verdict states the lesser constant, by its exact value. α = N against lo₁ = (N + 1)/K, whose
// α/lo₁ = K·N/(N + 1) rises to K (C₁ = K + 1/16, by its limit), and lo₂ = N/C₂ from N = 2, C₂ a number below C₁ and
// above 2K/3, so that lo₁ is the stronger at N = 2 and its claim is read first. K = 4 with C₂ = 65/16 − 2^−60 puts the
// two constants in one double; K = 3^700 with C₂ = 3^700 puts both past every double.
TEST(VerdictsTest, TheLeastTightConstantIsChosenByItsExactValue) {
  Fixture f;
  const XId three700 = f.x.pow(f.number(3), f.number(700));
  const std::vector<std::pair<XId, XId>> cases{
      {f.number(4),
       f.x.number(*Rational::fraction(Integer(65), Integer(16)) - *Rational::fraction(Integer(1), math::power2(60)))},
      {three700, three700}};
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const auto &[k, c2] = cases[i];
    SCOPED_TRACE(i == 0 ? "K = 4" : "K = 3^700");
    Facts first;
    first.lo.push_back(Bound{.value = f.x.quotient(f.x.add(f.n(), f.number(1)), k), .rule = "(N + 1)/K", .from = {}});
    Facts second;
    second.lo.push_back(Bound{.value = f.x.quotient(f.n(), c2), .rule = "N/C₂", .from = {{"N", Integer(2)}}});
    const TestCertificate alone = f.run(first, f.n());
    const TestCertificate other = f.run(second, f.n());
    ASSERT_EQ(alone.report.verdicts.tight, "yes");
    ASSERT_EQ(other.report.verdicts.tight, "yes");
    ASSERT_NE(alone.report.verdicts.tightFrom, other.report.verdicts.tightFrom)
        << "the two claims must be told apart by where they hold: the test has lost its case";
    Facts both = first;
    both.lo.push_back(second.lo.front());
    const TestCertificate shown = f.run(both, f.n());
    EXPECT_EQ(shown.report.lo.rule, "(N + 1)/K"); // the stronger at N = 2, its claim read first
    EXPECT_EQ(shown.report.verdicts.tightFrom, other.report.verdicts.tightFrom); // C₂, the lesser
    ASSERT_EQ(shown.report.verdicts.earlierTightClaims.size(), 1U);
    EXPECT_EQ(shown.report.verdicts.earlierTightClaims.front().from, alone.report.verdicts.tightFrom);
  }
}

// The other lower bounds are listed, the strongest first, and the reported one is not among them.
TEST(VerdictsTest, TheOtherBoundsAreListed) {
  Fixture f;
  Facts facts;
  facts.lo.push_back(Bound{.value = f.number(3), .rule = "three", .from = {}});
  facts.lo.push_back(Bound{.value = f.number(2), .rule = "two", .from = {}});
  facts.lo.push_back(Bound{.value = f.number(1), .rule = "one", .from = {}});
  const TestCertificate c = f.run(facts, f.number(4));
  EXPECT_EQ(c.report.lo.rule, "three");
  ASSERT_EQ(c.report.lo.also.size(), 2U);
  EXPECT_EQ(c.report.lo.also[0].rule, "two");
  EXPECT_EQ(c.report.lo.also[1].rule, "one");
  EXPECT_EQ(c.report.lo.also[0].decimal, "2.000000000");
}

TEST(VerdictsTest, AnEqualDisplayKeepsTheEnclosureAndOtherBounds) {
  for (const auto &tied : {"2", "2.000000000"}) {
    CertificatePublication publication;
    compiler::CertificateReport first;
    first.lo = {.expression = "2",
                .rule = "first",
                .at = "2",
                .decimal = "2.000000000",
                .ball = "[2, 2]",
                .also = {{.rule = "alternate", .decimal = "1"}}};
    publication.publish(first);
    compiler::CertificateReport next;
    next.lo = {.expression = "2", .rule = "second", .at = "2", .decimal = tied};
    publication.publish(std::move(next));
    const auto retained = std::move(publication).finish();
    EXPECT_EQ(retained.lo.rule, first.lo.rule);
    EXPECT_EQ(retained.lo.ball, first.lo.ball);
    ASSERT_EQ(retained.lo.also.size(), 1U);
    EXPECT_EQ(retained.lo.also.front().decimal, first.lo.also.front().decimal);
  }
}

TEST(VerdictsTest, CompletingABoundsDecimalKeepsItsEnclosureAndAlternates) {
  for (const bool higher : {false, true}) {
    CertificatePublication publication;
    const auto selected = higher ? &compiler::CertificateReport::lo : &compiler::CertificateReport::hi;
    const compiler::BoundReport complete{.expression = "2",
                                         .rule = "the same proof",
                                         .at = "2",
                                         .decimal = "2",
                                         .ball = "[2, 2]",
                                         .also = {{.rule = "other proof", .decimal = "1"}}};
    compiler::CertificateReport first;
    first.*selected = complete;
    (first.*selected).decimal = "unknown";
    publication.publish(std::move(first));
    compiler::CertificateReport next;
    next.*selected = complete;
    (next.*selected).ball = "unknown";
    (next.*selected).also.clear();
    publication.publish(std::move(next));
    const auto report = std::move(publication).finish();
    const auto &bound = report.*selected;
    EXPECT_EQ(bound.decimal, complete.decimal);
    EXPECT_EQ(bound.ball, complete.ball);
    ASSERT_EQ(bound.also.size(), 1U);
    EXPECT_EQ(bound.also.front().rule, complete.also.front().rule);
    EXPECT_EQ(bound.also.front().decimal, complete.also.front().decimal);
  }
}

// Noting a bound makes no digits (BoundValues::noteBound): with the bounds' values read before and no allowance left,
// the strongest is noted and nothing is refused. Digits made at noting were made for every bound that was the
// strongest for a moment (5 to 7 percent of the push programs' instructions).
TEST(VerdictsTest, NotingABoundMakesNoDigits) {
  Fixture f;
  const math::Names fixed;
  BoundValues values(f.x, f.failures, f.targets.front(), fixed);
  const XId alpha = f.number(10);
  values.seed(alpha, BoundValue{.exact = alpha, .positive = true});
  const Bound weak{.value = f.number(3), .rule = "weak", .from = {}};
  const Bound strong{.value = f.number(4), .rule = "strong", .from = {}};
  ASSERT_TRUE(values.at(weak) && values.at(strong)); // read while there is room
  math::BudgetStops::Causes causes;
  const math::BudgetStops stops(f.ctx, causes);
  const math::MeterScope noRoom(f.ctx, math::ScopeKind::certificate, 0);
  values.noteBound(weak, true);
  values.noteBound(strong, true);
  values.noteBound(weak, true); // weaker: the strongest stays
  EXPECT_EQ(values.strongestNotedValue(alpha, true), strong.value);
  EXPECT_TRUE(causes.empty());
}

// publishNoted (Verdicts.h), each branch: the bound certified() chose is not written again; a stronger bound noted
// beside it is published with its digits where work is left; after a cut it is shown without them, and only where no
// decimal is shown; the upper side likewise.
TEST(VerdictsTest, TheStrongestNotedBoundIsPublishedOnce) {
  Fixture f;
  const math::Names fixed;
  BoundValues values(f.x, f.failures, f.targets.front(), fixed);
  VerdictMemos memos(values.exact().context());
  const XId alpha = f.number(10);
  values.seed(alpha, BoundValue{.exact = alpha, .positive = true});
  Facts facts;
  facts.lo.push_back(Bound{.value = f.number(3), .rule = "chosen", .from = {}});
  values.noteBound(facts.lo.front(), true);
  const auto certifiedNow = [&](CertificatePublication &publication) {
    const Certified checked = certified(values, f.failures, memos, facts, alpha, false, {}, true, 10, publication);
    EXPECT_FALSE(checked.violated.has_value());
  };
  { // the chosen bound is the strongest noted: nothing is made again
    CertificatePublication publication;
    certifiedNow(publication);
    math::BudgetStops::Causes causes;
    const math::BudgetStops stops(f.ctx, causes);
    const math::MeterScope noRoom(f.ctx, math::ScopeKind::certificate, 0);
    publication.publishNoted(values, alpha, 10);
    EXPECT_TRUE(causes.empty());
    EXPECT_EQ(std::move(publication).finish().lo.rule, "chosen");
  }
  values.noteBound(Bound{.value = f.number(4), .rule = "found", .from = {}}, true); // not among the facts
  { // with work left: published with its digits and its own end of the ratio
    CertificatePublication publication;
    certifiedNow(publication);
    publication.publishNoted(values, alpha, 10);
    const compiler::CertificateReport report = std::move(publication).finish();
    EXPECT_EQ(report.lo.rule, "found");
    EXPECT_EQ(report.lo.decimal, "4.000000000");
    EXPECT_EQ(report.ratioHigh, "2.500000000");
  }
  { // after a cut, a decimal shown stays
    CertificatePublication publication;
    certifiedNow(publication);
    publication.publishNoted(values, alpha, std::nullopt);
    const compiler::CertificateReport report = std::move(publication).finish();
    EXPECT_EQ(report.lo.rule, "chosen");
    EXPECT_EQ(report.lo.decimal, "3.000000000");
  }
  { // after a cut with no decimal shown: the noted bound, its value without digits
    CertificatePublication publication;
    publication.publishNoted(values, alpha, std::nullopt);
    const compiler::CertificateReport report = std::move(publication).finish();
    EXPECT_EQ(report.lo.rule, "found");
    EXPECT_EQ(report.lo.at, "4");
    EXPECT_EQ(report.lo.decimal, "unknown");
    EXPECT_EQ(report.ratioHigh, "unknown");
  }
  values.noteBound(Bound{.value = f.number(8), .rule = "another result's α", .from = {}}, false);
  { // the upper side: a noted upper bound below the one chosen (α itself) is published with α/hi rounded down
    CertificatePublication publication;
    certifiedNow(publication);
    publication.publishNoted(values, alpha, 10);
    const compiler::CertificateReport report = std::move(publication).finish();
    EXPECT_EQ(report.hi.rule, "another result's α");
    EXPECT_EQ(report.ratioLow, "1.250000000");
  }
}

} // namespace
} // namespace marble::certify
