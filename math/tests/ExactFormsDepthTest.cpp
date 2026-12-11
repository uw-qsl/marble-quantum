// The forms of exact expressions that read their operand's structure (ExactForms.cpp) on values nested thousands of
// levels deep, which the API builds and no reader bounds: |x|, powers and square roots, log and the logs of products of
// powers, and an angle by its factors walk on the explicit stack (TraversalFrame.h), so each answers on a thread as
// small as a secondary thread's on macOS (512 KiB) in a child process, where an overflow fails the case alone. Before,
// they took 320 to 720 bytes of native stack a level. Arccos's reflections and a quotient's cancellations are rounds
// of a loop, and arctan recurses once: each is driven past one round on a stack of 32 KiB.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "IsolatedTest.h"
#include "SmallStack.h"
#include "Store.h"
#include "TestUtil.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using test::runOnASmallStack;
using test::runOnAStack;
using testing::value_or_fail;

Rational third() { return value_or_fail(Rational::fraction(Integer(1), Integer(3))); }

// |q| for q = ((i / log 3) / log 4) / ...: no sign by its form, so |q| is |x| / |y| at every level.
TEST(ExactFormsDepthDeathTest, TheModulusOfADeepQuotientIsTakenOnASmallStack) {
  test::expectChildSuccess([] {
    constexpr std::int64_t kLevels = 5000;
    Formulas formulas;
    Context ctx;
    ExactExprs x(ctx, formulas);
    XId q = x.imag();
    XId expected = x.number(Rational(1)); // |i| = 1, each log k at least 0
    for (std::int64_t k = 3; k < kLevels + 3; ++k) {
      const XId logarithm = x.log(x.number(Rational(k)));
      q = x.quotient(q, logarithm);
      expected = x.quotient(expected, logarithm);
    }
    runOnASmallStack([&] { EXPECT_EQ(x.abs(q), expected); });
  });
}

// ((2^(1/3))^(1/3))... nested, to the power 3^levels: each level an integer power of the one below, which is 2.
TEST(ExactFormsDepthDeathTest, AnIntegerPowerOfADeepPowerIsMadeOnASmallStack) {
  test::expectChildSuccess([] {
    constexpr std::size_t kLevels = 3000;
    Formulas formulas;
    Context ctx;
    ExactExprs x(ctx, formulas);
    XId v = x.number(Rational(2));
    Integer exponent(1);
    for (std::size_t i = 0; i < kLevels; ++i) {
      v = x.pow(v, x.number(third()));
      exponent = exponent * Integer(3);
    }
    const XId k = x.number(Rational(exponent));
    runOnASmallStack([&] { EXPECT_EQ(x.rational(x.pow(v, k)), Rational(2)); });
  });
}

// log ((2^(1/3))^(1/3))... is (1/3)^levels · log 2, a factor 1/3 a level (log_power).
TEST(ExactFormsDepthDeathTest, TheLogOfADeepPowerIsTakenOnASmallStack) {
  test::expectChildSuccess([] {
    constexpr std::size_t kLevels = 5000;
    Formulas formulas;
    Context ctx;
    ExactExprs x(ctx, formulas);
    XId v = x.number(Rational(2));
    Rational scale(1);
    for (std::size_t i = 0; i < kLevels; ++i) {
      v = x.pow(v, x.number(third()));
      scale = scale * third();
    }
    runOnASmallStack([&] {
      const XId logarithm = x.log(v);
      EXPECT_EQ(x.rational(x.quotient(logarithm, x.log(x.number(Rational(2))))), scale);
    });
  });
}

// log (((2^(1/3) / 3^(1/3)) / 4^(1/3)) / ...): Σ ±(1/3)·log k over the quotients (log_of_powers), the sum of those
// terms made directly.
TEST(ExactFormsDepthDeathTest, TheLogOfADeepQuotientOfPowersIsTakenOnASmallStack) {
  test::expectChildSuccess([] {
    constexpr std::int64_t kLevels = 5000;
    Formulas formulas;
    Context ctx;
    ExactExprs x(ctx, formulas);
    const XId t = x.number(third());
    XId v = x.pow(x.number(Rational(2)), t);
    std::vector<XId> terms{x.mul(x.number(third()), x.log(x.number(Rational(2))))};
    for (std::int64_t k = 3; k < kLevels + 3; ++k) {
      v = x.quotient(v, x.pow(x.number(Rational(k)), t));
      terms.push_back(x.mul(x.number(-third()), x.log(x.number(Rational(k)))));
    }
    const XId expected = x.add(terms);
    runOnASmallStack([&] { EXPECT_EQ(x.log(v), expected); });
  });
}

// arg(((e^(i/3^L)·π)^3 · π)^3 ...) over L levels: no sign by its form, so the angle is read through every factor and
// base (angle_of), each power tripling the angle below it, which stays below π: 1.
TEST(ExactFormsDepthDeathTest, TheAngleOfADeepProductIsReadOnASmallStack) {
  test::expectChildSuccess([] {
    constexpr std::size_t kLevels = 3000;
    Formulas formulas;
    Context ctx;
    ExactExprs x(ctx, formulas);
    Integer turns(1); // 3^L
    for (std::size_t i = 0; i < kLevels; ++i) {
      turns = turns * Integer(3);
    }
    XId v = x.exp(x.mul(x.number(value_or_fail(Rational::fraction(Integer(1), turns))), x.imag()));
    for (std::size_t i = 0; i < kLevels; ++i) {
      v = x.pow(x.mul(v, x.pi()), x.number(Rational(3)));
    }
    runOnASmallStack([&] { EXPECT_EQ(x.arg(v), x.number(Rational(1))); });
  });
}

// An open power u = (1/2)^(2^70) under k square roots, less 1: 2^(−k)·u + …, a value its enclosures leave near 0
// (below 2^(−2^70)), which only its expansion in the open power (ExactSmall.cpp) decides, reading every root. The
// expansion decides it positive while the rest of the roots' expansions stays below that lead: to 25 roots (past
// them it is undecided, as before the roots were read on the explicit stack). Both on a small stack: the deepest
// decided, and 2,000 roots read to the expansion's end (before, 2.35 MB of native stack).
TEST(ExactFormsDepthDeathTest, ADeepValueOfAnOpenPowerIsExpandedOnASmallStack) {
  test::expectChildSuccess([] {
    constexpr std::size_t kDecided = 25;
    constexpr std::size_t kLevels = 2000;
    Formulas formulas;
    Context ctx;
    ExactExprs x(ctx, formulas);
    const XId t = x.number(value_or_fail(Rational::fraction(Integer(1), Integer(2))));
    const XId one = x.number(Rational(1));
    XId v = x.add(one, x.pow_open(t, x.number(Rational(power2(70)))));
    XId decided;
    for (std::size_t i = 0; i < kLevels; ++i) {
      v = x.sqrt(v);
      if (i + 1 == kDecided) {
        decided = x.sub(v, one);
      }
    }
    const XId deep = x.sub(v, one);
    runOnASmallStack([&] {
      EXPECT_EQ(x.is_zero(decided), Truth::no);
      EXPECT_EQ(x.less(x.number(Rational(0)), decided), Truth::yes);
      EXPECT_NE(x.is_zero(deep), Truth::yes); // positive, whatever the expansion decides of it
    });
  });
}

// The exact value of a scalar formula as deep as a formula can be (ExactExprs::scalar), the deepest the reader
// accepts, on a stack of 64 KiB, an eighth of a small one: the same value as the expression made directly. Before,
// 169 KB to 207 KB.
TEST(ExactFormsDepthDeathTest, TheScalarValueOfTheDeepestFormulaIsMadeOnAnEighthOfASmallStack) {
  test::expectChildSuccess([] {
    Formulas formulas;
    Context ctx;
    ExactExprs x(ctx, formulas);
    std::size_t levels = 0;
    const auto deepest = [&](const auto &text) {
      levels = detail::kMaxFormulaDepth;
      std::expected<ExprId, Error> e = parse_formula(formulas, text(levels));
      for (; !e.has_value() && levels > 1; e = parse_formula(formulas, text(--levels))) {
      }
      return value_or_fail(e);
    };
    const auto repeated = [](const std::string &part, std::size_t times) {
      std::string out;
      for (std::size_t i = 0; i < times; ++i) {
        out += part;
      }
      return out;
    };
    const ExprId calls = deepest([&](std::size_t n) { return repeated("exp(", n) + "0" + repeated(")", n); });
    XId tower = x.number(Rational(0)); // exp(exp(…exp(0)…))
    for (std::size_t k = 0; k < levels; ++k) {
      tower = x.exp(tower);
    }
    const ExprId mixed = deepest([&](std::size_t n) { return repeated("(1 + pi * ", n) + "pi" + repeated(")", n); });
    XId nested = x.pi(); // 1 + π·(1 + π·(…π…))
    for (std::size_t k = 0; k < levels; ++k) {
      nested = x.add(x.number(Rational(1)), x.mul(x.pi(), nested));
    }
    runOnAStack(std::size_t{64} << 10U, [&] {
      EXPECT_EQ(x.scalar(calls), tower);
      EXPECT_EQ(x.scalar(mixed), nested);
    });
  });
}

// Reflections and cancellations, on a stack of 32 KiB: arccos −√(9/10) reflects twice (π − arccos √(9/10), then π/2 −
// arccos √(1/10)), each a round of arccos's loop; arctan −√2 recurses once, its fixed bound; and (π·log 3)/(π·e)
// cancels π, a round of the quotient's loop.
TEST(ExactFormsDepthDeathTest, TheReflectionsAndCancellationsStopAfterAFixedNumberOfLevels) {
  test::expectChildSuccess([] {
    Formulas formulas;
    Context ctx;
    ExactExprs x(ctx, formulas);
    const XId nine_tenths = x.sqrt(x.number(value_or_fail(Rational::fraction(Integer(9), Integer(10)))));
    const XId one_tenth = x.sqrt(x.number(value_or_fail(Rational::fraction(Integer(1), Integer(10)))));
    const XId half_pi = x.mul(x.number(value_or_fail(Rational::fraction(Integer(1), Integer(2)))), x.pi());
    const XId reflected = x.sub(x.pi(), x.sub(half_pi, x.acos(one_tenth)));
    const XId root_two = x.sqrt(x.number(Rational(2)));
    const XId arctangent = x.neg(x.atan(root_two));
    const XId log_three = x.log(x.number(Rational(3)));
    const XId e = x.exp(x.number(Rational(1)));
    const XId cancelled = x.quotient(log_three, e);
    runOnAStack(std::size_t{32} << 10U, [&] {
      EXPECT_EQ(x.acos(x.neg(nine_tenths)), reflected);
      EXPECT_EQ(x.atan(x.neg(root_two)), arctangent);
      EXPECT_EQ(x.quotient(x.mul(x.pi(), log_three), x.mul(x.pi(), e)), cancelled);
    });
  });
}

// A quotient's cancellation that exposes another shared factor: in 2π(1 + π) / (π·e·(2 + 2π)), cancelling π leaves
// 2·(1 + π), which the product distributes to 2 + 2π, the denominator's other factor, cancelled next: 1/e. And with
// k more shared factors cancelled first (the logs of the first k primes), the same 1/e: the rounds run in one frame,
// on a stack of 32 KiB.
TEST(ExactFormsDepthDeathTest, AQuotientCancelsTheFactorsItsRebuiltOperandsExpose) {
  test::expectChildSuccess([] {
    Formulas formulas;
    Context ctx;
    ExactExprs x(ctx, formulas);
    const XId pi = x.pi();
    const XId e = x.exp(x.number(Rational(1)));
    const XId one_plus_pi = x.add(x.number(Rational(1)), pi);
    const XId two_plus_two_pi = x.add(x.number(Rational(2)), x.mul(x.number(Rational(2)), pi));
    const XId inverse_e = x.quotient(x.number(Rational(1)), e);
    const auto quotient_with = [&](std::size_t shared) {
      std::vector<XId> top{x.number(Rational(2)), pi, one_plus_pi};
      std::vector<XId> bottom{pi, e, two_plus_two_pi};
      for (std::int64_t p = 2; top.size() < shared + 3; ++p) {
        if (std::ranges::none_of(std::views::iota(std::int64_t{2}, p), [&](std::int64_t d) { return p % d == 0; })) {
          top.push_back(x.log(x.number(Rational(p))));
          bottom.push_back(x.log(x.number(Rational(p))));
        }
      }
      return std::pair(x.mul(top), x.mul(bottom));
    };
    std::vector<std::pair<XId, XId>> operands;
    for (const std::size_t shared : {0, 1, 2, 8, 64}) {
      operands.push_back(quotient_with(shared));
    }
    runOnAStack(std::size_t{32} << 10U, [&] {
      for (const auto &[top, bottom] : operands) {
        EXPECT_EQ(x.quotient(top, bottom), inverse_e) << x.text(top) << " / " << x.text(bottom);
      }
    });
  });
}

} // namespace
} // namespace marble::math
