// A log of powers is its exponents' multiples, on the form (ExactExprs::log: log_power, log_of_powers), so that no
// power is built as a number to be tested for a perfect power: log 3^N is N·log 3, log 10^N is N·log 2 + N·log 5 (a
// size's 10^N is 2^N·5^N), log 6^N / 4^N is N·log 3 − N·log 2, log max(1, 3^N) is max(0, N·log 3). Each expected value
// derived by hand.

#include <array>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

using testing::read;

class ExactLog : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t d) { return x.number(*Rational::fraction(Integer(p), Integer(d))); }
  XId size(std::string_view text) { return x.size(read(ctx, text)); }
  XId logOf(std::int64_t v) { return x.log(n(v)); }
  // e at N = v, by substitution (what lowering does)
  XId at(XId e, const Integer &v) {
    Names names;
    names.params.emplace("N", v);
    return testing::value_or_fail(x.at(e, names));
  }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

TEST_F(ExactLog, ALogOfASizesPrimePowersIsItsExponentsMultiples) {
  const XId N = size("N");
  EXPECT_EQ(x.log(size("3^N")), x.mul(N, logOf(3)));
  EXPECT_EQ(x.log(size("10^N")), x.add(x.mul(N, logOf(2)), x.mul(N, logOf(5))));
  EXPECT_EQ(x.log(size("4^N")), x.mul(x.mul(n(2), N), logOf(2))); // 2^(2N)
  EXPECT_EQ(x.log(x.quotient(size("6^N"), size("4^N"))), x.sub(x.mul(N, logOf(3)), x.mul(N, logOf(2))));
  EXPECT_EQ(x.log(size("2 * 3^N")), x.add(logOf(2), x.mul(N, logOf(3)))); // its coefficient's log beside
  EXPECT_EQ(x.log(size("3^(N + 1)")), x.mul(x.add(N, n(1)), logOf(3)));   // the exponent by its terms
  // no rewrite: a negative coefficient (log(−x) = log x + iπ), a parameter (N may be 0, log 0 = 0), a sum
  for (const char *kept : {"-(3^N)", "N", "N * 3^N", "3^N + 2"}) {
    const XId value = size(kept);
    const XId log = x.log(value);
    EXPECT_EQ(x.node(log).op, XOp::log) << kept;
  }
}

TEST_F(ExactLog, ALogOfAPowerOfAPositiveBaseIsItsExponentsMultiple) {
  const XId big = x.pow(n(3), x.number(Rational(power2(200)))); // past every number: a power node
  ASSERT_EQ(x.node(big).op, XOp::pow);
  EXPECT_EQ(x.rational(x.quotient(x.log(big), logOf(3))), Rational(power2(200))); // 3^(2^200): its exponent, unbuilt
  EXPECT_EQ(x.log(x.pow(x.pi(), n(3))), x.mul(n(3), x.log(x.pi())));
  EXPECT_EQ(x.log(x.pow(x.pi(), q(1, 3))), x.mul(q(1, 3), x.log(x.pi())));
  // a product of a power and a number, and a quotient: each factor's log
  EXPECT_EQ(x.log(x.mul(n(2), x.pow(x.pi(), n(3)))), x.add(logOf(2), x.mul(n(3), x.log(x.pi()))));
  // kept: a complex exponent (2^i's log is i·log 2 only while |log 2| < π: not by this rule), a base of no sign by its
  // form, and a product of no power (log 2π stays one log)
  EXPECT_EQ(x.node(x.log(x.pow(n(2), x.imag()))).op, XOp::log);
  const XId negative = x.sub(n(2), x.pi());
  EXPECT_EQ(x.node(x.log(x.pow(negative, q(1, 3)))).op, XOp::log);
  EXPECT_EQ(x.node(x.log(x.mul(n(2), x.pi()))).op, XOp::log);
}

// A magnitude's bound log max(1, |lo|, |hi|) (Magnitude.cpp) is the max of the logs, each at least 0 and one of them 1:
// log max(1, 3^N, 3^(N + 1)) is max(0, N·log 3, (N + 1)·log 3); with no number at least 1 the log is kept (log max(x,
// y) for x, y in (0, 1) is not max(log x, log y) only where one is 0)
TEST_F(ExactLog, ALogOfAMaxWithOneIsTheMaxOfTheLogs) {
  const XId N = size("N");
  // the max drops the 1, which 3^N is at least at every N ≥ 0 (its range): the logs of the two powers
  EXPECT_EQ(x.log(x.max(std::vector<XId>{n(1), size("3^N"), size("3^(N + 1)")})),
            x.max(std::vector<XId>{x.mul(N, logOf(3)), x.mul(x.add(N, n(1)), logOf(3))}));
  // each item at least 1 by its range (N ≥ 0), so no 1 among them is needed: the max's fold drops one by the range
  EXPECT_EQ(x.log(x.max(std::vector<XId>{size("3^N"), size("2^N")})),
            x.max(std::vector<XId>{x.mul(N, logOf(3)), x.mul(N, logOf(2))}));
  EXPECT_EQ(x.node(x.log(x.max(std::vector<XId>{n(1), size("N - 5")}))).op, XOp::log); // N − 5 of either sign
}

// The value is kept: each rewritten log's nearest double is the hand value's at N = 5 (log 3^5 = 5.493061443340549,
// log 10^5 = 11.512925464970229, log (6/4)^5 = 2.027325540540822, log 2·3^5 = 6.186208623900494)
TEST_F(ExactLog, TheRewrittenLogsKeepTheirValues) {
  const auto cases =
      std::to_array<std::pair<XId, double>>({{x.log(size("3^N")), 5 * std::log(3.0)},
                                             {x.log(size("10^N")), 5 * std::numbers::ln10},
                                             {x.log(x.quotient(size("6^N"), size("4^N"))), 5 * std::log(1.5)},
                                             {x.log(size("2 * 3^N")), std::numbers::ln2 + 5 * std::log(3.0)}});
  for (const auto &[log, want] : cases) {
    const std::optional<double> got = x.nearest(at(log, Integer(5)));
    ASSERT_TRUE(got.has_value());
    EXPECT_NEAR(*got, want, 1e-14 * want);
  }
}

// log 3^N at a size is N·log 3 there: its work does not move with N, from 2^16 to 2^100, not where 3^N would be built
// and tested for a perfect power
TEST_F(ExactLog, TheWorkOfALogOfAPowerDoesNotMoveWithItsExponent) {
  const std::array<XId, 3> logs = {x.log(size("3^N")), x.log(size("10^N")),
                                   x.log(x.quotient(size("6^N"), size("4^N")))};
  for (const XId log : logs) {
    const auto work = [&](const Integer &v) {
      const std::uint64_t before = ctx.work_spent();
      (void)at(log, v);
      return ctx.work_spent() - before;
    };
    const std::uint64_t small = work(power2(16));
    for (const std::uint64_t k : {20U, 40U, 100U}) {
      EXPECT_LE(work(power2(k)), small + 2) << k;
    }
  }
}

} // namespace
} // namespace marble::math
