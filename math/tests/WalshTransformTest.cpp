// The Walsh transform on a flat array (marble/math/WalshTransform.h) and the Walsh angles as values defined by their
// enclosures (ExactExprs::walsh_angles): the integer transform is the sum Σ_j (−1)^popcount(j & m)·v_j at every m and
// its own inverse up to n; each ball of the transform over n holds the exact value of the exact inputs; a length that
// is no power of 2 is refused, its values left as they were; the charge grows like n·log₂ n and with the numbers'
// size. Each walsh_angle(L, m) agrees with the direct sum of exact angles to every digit certified, both sides
// certified; one list is one node, a report's text states it once and reads back; an index past the list, or a list
// whose length is no power of 2, has no value; and every m of a list is read from one transform per precision.

#include <array>
#include <bit>

#include <gtest/gtest.h>

#include "marble/math/CompilationStop.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/WalshTransform.h"
#include "llvm/ADT/ScopeExit.h"

namespace marble::math {
namespace {

std::int64_t sign(std::uint64_t j, std::uint64_t m) { return std::popcount(j & m) % 2 == 0 ? 1 : -1; }

TEST(WalshTransformTest, TheIntegerTransformIsTheSignedSumAndItsOwnInverseUpToN) {
  const Context ctx;
  std::vector<Integer> example = {Integer(1), Integer(2), Integer(3), Integer(4)};
  ASSERT_TRUE(walsh_transform(example, ctx));
  EXPECT_EQ(example, (std::vector<Integer>{Integer(10), Integer(-2), Integer(-4), Integer(0)}));
  for (const std::uint64_t n : {1U, 2U, 8U, 64U, 1024U}) {
    std::vector<Integer> values(n);
    for (std::uint64_t j = 0; j < n; ++j) {
      values[j] = Integer(static_cast<std::int64_t>((j * j * 7919) % 1009) - 500) * power2(70); // past 64 bits
    }
    std::vector<Integer> transform = values;
    ASSERT_TRUE(walsh_transform(transform, ctx));
    for (std::uint64_t m = 0; m < n; m += n <= 64 ? 1 : 37) { // every m to 64, then a stride through 1024
      Integer direct;
      for (std::uint64_t j = 0; j < n; ++j) {
        direct += Integer(sign(j, m)) * values[j];
      }
      EXPECT_EQ(transform[m], direct) << n << " " << m;
    }
    ASSERT_TRUE(walsh_transform(transform, ctx));
    for (std::uint64_t j = 0; j < n; ++j) {
      EXPECT_EQ(transform[j], Integer(static_cast<std::int64_t>(n)) * values[j]) << n << " " << j;
    }
  }
}

TEST(WalshTransformTest, ALengthThatIsNoPowerOfTwoIsRefused) {
  const Context ctx;
  for (const std::uint64_t n : {0U, 3U, 12U, 1000U}) {
    std::vector<Integer> values(n, Integer(5));
    EXPECT_FALSE(walsh_transform(values, ctx)) << n;
    EXPECT_EQ(values, std::vector<Integer>(n, Integer(5))) << n; // as they were
    EXPECT_FALSE(walsh_transform_divided_by_n(std::vector<RealBall>(n, RealBall::of(Rational(1), 64)), 64, ctx)) << n;
  }
}

TEST(WalshTransformTest, AStopAfterTheChargeEndsBothTransformsAndNormalization) {
  const auto previous = compilation_stop_of_this_thread();
  const llvm::scope_exit restore([&] { set_compilation_stop_of_this_thread(previous); });
  for (const std::size_t n : {1U, 4U}) {
    const Context ctx;
    CompilationStop stop;
    set_compilation_stop_of_this_thread(&stop);
    ASSERT_TRUE(ctx.spend_ops(walsh_transform_ops(n), "a Walsh transform"));
    stop.request(CompilationStop::Reason::interrupt, {});
    EXPECT_FALSE(walsh_transform_divided_by_n(std::vector<RealBall>(n), 64, ctx));
    EXPECT_TRUE(stop.answered());
    set_compilation_stop_of_this_thread(previous);
  }

  const Context ctx;
  const std::vector<Integer> initial{Integer(1), Integer(2), Integer(3), Integer(4)};
  std::vector<Integer> values = initial;
  CompilationStop stop;
  set_compilation_stop_of_this_thread(&stop);
  ASSERT_TRUE(ctx.spend_ops(walsh_transform_ops(values.size()), "a Walsh transform"));
  stop.request(CompilationStop::Reason::memory, {});
  EXPECT_FALSE(walsh_transform(values, ctx));
  EXPECT_TRUE(stop.answered());
  EXPECT_EQ(values, initial);
}

TEST(WalshTransformTest, TheChargeGrowsLikeNLogNAndWithTheNumbersSize) {
  for (const std::uint64_t n : {16U, 1024U, 65536U}) {
    const std::uint64_t one = walsh_transform_ops(n).atMost(UINT64_MAX).value_or(0);
    const std::uint64_t twice = walsh_transform_ops(2 * n).atMost(UINT64_MAX).value_or(0);
    ASSERT_GT(one, 0U);
    EXPECT_GE(one, n * std::bit_width(n) - n); // its n·log₂ n butterflies at least
    EXPECT_GT(twice, 2 * one);                 // more than linear: a level more
    EXPECT_LE(twice, 2 * one + 2 * n + 2 * n); // and no more than a level and a pass more
    EXPECT_TRUE(walsh_transform_ops(n, 1024).exceeds(walsh_transform_ops(n, 64))) << n; // longer numbers cost more
  }
}

TEST(WalshTransformTest, EachBallHoldsTheExactTransformOverN) {
  constexpr long kBits = 128;
  const Context ctx;
  for (const std::uint64_t n : {1U, 2U, 16U, 1024U}) {
    std::vector<Rational> exact(n);
    std::vector<RealBall> balls;
    for (std::uint64_t j = 0; j < n; ++j) {
      exact[j] = *Rational::fraction(Integer(static_cast<std::int64_t>(j) + 1), Integer(3)); // no binary fraction
      balls.push_back(RealBall::of(exact[j], kBits));
    }
    const std::optional<std::vector<RealBall>> transform = walsh_transform_divided_by_n(std::move(balls), kBits, ctx);
    ASSERT_TRUE(transform && transform->size() == n);
    for (std::uint64_t m = 0; m < n; ++m) {
      Rational direct(0);
      for (std::uint64_t j = 0; j < n; ++j) {
        direct += Rational(sign(j, m)) * exact[j];
      }
      direct = *divide(direct, Rational(Integer(static_cast<std::int64_t>(n))));
      EXPECT_TRUE((*transform)[m].overlaps(RealBall::of(direct, kBits))) << n << " " << m;
      EXPECT_TRUE((*transform)[m].sub(RealBall::of(direct, kBits), kBits).within(-100)) << n << " " << m;
    }
  }
}

class WalshAnglesTest : public ::testing::Test {
protected:
  Context ctx_;
  Formulas formulas_;
  ExactExprs x_{ctx_, formulas_};
  XId twiceArccos(std::int64_t p, std::int64_t q) {
    return x_.mul(x_.number(Rational(2)), x_.acos(x_.number(*Rational::fraction(Integer(p), Integer(q)))));
  }
  std::vector<XId> list(std::int64_t first, std::uint64_t n) {
    std::vector<XId> out;
    out.reserve(n);
    for (std::uint64_t j = 0; j < n; ++j) {
      out.push_back(twiceArccos(first + static_cast<std::int64_t>(j), 4 * static_cast<std::int64_t>(n) + 7));
    }
    return out;
  }
  XId angle(const std::vector<XId> &angles, std::uint64_t m) {
    const std::array<std::uint64_t, 1> at{m};
    return x_.walsh_angles(angles, at).front().first;
  }
};

TEST_F(WalshAnglesTest, EachAngleIsItsWalshSumToEveryDigitCertified) {
  constexpr std::uint64_t n = 32;
  std::vector<XId> angles = list(1, n);
  angles.back() = x_.pi();
  for (const std::uint64_t m : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{21}, n - 1}) {
    std::vector<XId> terms;
    terms.reserve(n);
    for (std::uint64_t j = 0; j < n; ++j) {
      terms.push_back(x_.mul(x_.number(Rational(sign(j, m))), angles[j]));
    }
    const XId direct = x_.mul(x_.number(*Rational::fraction(Integer(1), Integer(n))), x_.add(terms));
    const XId w = angle(angles, m);
    EXPECT_EQ(x_.node(w).op, XOp::call);
    const std::string digits = x_.decimal(w, 300);
    EXPECT_NE(digits, "unknown") << m;
    EXPECT_EQ(digits, x_.decimal(direct, 300)) << m;
    EXPECT_EQ(x_.is_real(w), Truth::yes);
    const RotationClass rotation = x_.rotation(w);
    EXPECT_TRUE(rotation.decided && rotation.rotation == Rotation::r) << m; // no multiple of π/4
  }
  EXPECT_FALSE(x_.real_ball(angle(angles, n)).has_value()); // past the list: no value
  const std::vector<XId> three(angles.begin(), angles.begin() + 3);
  EXPECT_FALSE(x_.real_ball(angle(three, 0)).has_value()); // a list of 3: no transform
}

// Each angle comes with whether its balls hold a multiple of π/4 at every precision the decider uses: so for an exact
// quarter (π/4, by values whose forms differ) and an exact 0, not for a generic angle, nor for one 2^−501 from 0,
// which the finest ball sets apart.
TEST_F(WalshAnglesTest, AnAngleWhoseBallsHoldAQuarterAtEveryPrecisionIsSaid) {
  const XId a = twiceArccos(1, 3);
  const XId halfTurn = x_.mul(x_.number(*Rational::fraction(Integer(1), Integer(2))), x_.pi());
  const XId tiny = x_.number(*Rational::fraction(Integer(1), power2(500)));
  const std::vector<XId> quarter{x_.add(a, halfTurn), a, x_.add(a, halfTurn), a};
  const std::vector<XId> near{x_.add(a, tiny), a, x_.add(a, tiny), a};
  const std::array<std::uint64_t, 3> at{0, 1, 2};
  const auto exact = x_.walsh_angles(quarter, at);
  EXPECT_FALSE(exact[0].second); // a + π/4
  EXPECT_TRUE(exact[1].second);  // π/4
  EXPECT_TRUE(exact[2].second);  // 0
  const auto apart = x_.walsh_angles(near, at);
  EXPECT_FALSE(apart[1].second); // 2^−501
  EXPECT_TRUE(apart[2].second);  // 0
}

TEST_F(WalshAnglesTest, OneListOneNodeStatedOnceAndReadBack) {
  const std::vector<XId> first = list(1, 16);
  const std::vector<XId> second = list(2, 16);
  EXPECT_EQ(angle(first, 3), angle(first, 3));
  EXPECT_NE(x_.node(angle(first, 3)).args.front(), x_.node(angle(second, 3)).args.front()); // two lists
  const std::string text = x_.text(angle(first, 3));
  EXPECT_TRUE(text.starts_with("walsh_angle(angle_list(") && text.ends_with(", 3)")) << text;
  EXPECT_EQ(x_.parse(text), angle(first, 3)); // read back as it is written
  // a list that two angles read is a shared node of the text: named once, `#k`
  const std::array<XId, 4> roots{angle(first, 3), angle(first, 5), angle(second, 3), angle(second, 5)};
  const ExactExprs::SharedText shared = x_.shared_text(roots);
  EXPECT_EQ(
      std::ranges::count_if(shared.definitions, [](const auto &d) { return d.second.starts_with("angle_list("); }),
      2); // each list once
  for (const std::string &root : shared.roots) {
    EXPECT_TRUE(root.starts_with("walsh_angle(#")) << root;
  }
}

TEST_F(WalshAnglesTest, EveryAngleOfAListIsReadFromOneTransformAPrecision) {
  constexpr std::uint64_t n = 256;
  const std::vector<XId> angles = list(1, n);
  std::vector<std::uint64_t> at(n);
  for (std::uint64_t m = 0; m < n; ++m) {
    at[m] = m;
  }
  const auto before = ctx_.work_spent();
  // each angle said near a quarter or not, from the angles' balls and their transform at the first precision
  const std::vector<std::pair<XId, bool>> w = x_.walsh_angles(angles, at);
  const auto first = ctx_.work_spent() - before;
  EXPECT_GT(first, 0U);
  for (std::uint64_t m = 0; m < n; ++m) {
    EXPECT_TRUE(x_.real_ball(w[m].first).has_value()) << m;
  }
  EXPECT_LT(ctx_.work_spent() - before - first, first); // every other angle reads the same transform
}

} // namespace
} // namespace marble::math
