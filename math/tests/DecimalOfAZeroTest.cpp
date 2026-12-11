// The decimal of a value is an output, asked to the precision its digits need (ExactExprs::rounded_decimal): a value
// exactly 0 by a ring identity in transcendental atoms or in rational powers is 0 by its expansion (a monomial's powers
// of one base merged: e²·e² is e⁴, 2^(1/3)·2^(2/3) is 2), which the zero decider reads, so its digits are "0" at once,
// and no refinement climbs until the work budget is spent; 0^t for a t whose zero the zero decider leaves undecided is
// held in [0, 1] (it is 1 or 0), so a value that reads it there needs no decision of t; a value of tiny magnitude is
// rounded from its enclosure. Each at a few precisions, with the same work under a work budget a hundred times larger:
// the work is flat in what the budget allows.

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "marble/math/Budget.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

// the default work budget's steps, and a hundred times them
std::uint64_t smallerBudget() { return Budget{}.compilation_steps; }
std::uint64_t largerBudget() { return 100 * smallerBudget(); }
constexpr std::array<int, 3> kDigits{1, 10, 50};

// One value built anew in a context of `steps` work budget: its decimals at kDigits (or "unknown"), and the work they
// took.
struct Rounded {
  std::vector<std::string> decimals;
  std::uint64_t work = 0;
};

using Build = std::function<XId(ExactExprs &)>;

Rounded roundedWithin(std::uint64_t steps, const Build &build) {
  Context ctx(Domain(), Budget{.compilation_steps = steps});
  Formulas formulas;
  ExactExprs x(ctx, formulas);
  const XId value = build(x);
  Rounded out;
  const std::uint64_t before = ctx.work_spent();
  for (const int digits : kDigits) {
    const auto decimal = x.rounded_decimal(value, digits);
    out.decimals.push_back(decimal ? decimal->text() : "unknown");
  }
  out.work = ctx.work_spent() - before;
  return out;
}

XId n(ExactExprs &x, std::int64_t v) { return x.number(Rational(v)); }
XId pi(ExactExprs &x) { return x.pi(); }
XId e2(ExactExprs &x) { return x.exp(n(x, 2)); }
XId log3(ExactExprs &x) { return x.log(n(x, 3)); }
XId square(ExactExprs &x, XId a) { return x.mul(a, a); }
// base^(numerator / denominator), a principal power
XId power(ExactExprs &x, std::int64_t base, std::int64_t numerator, std::int64_t denominator) {
  return x.pow(n(x, base), x.number(*Rational::fraction(Integer(numerator), Integer(denominator))));
}

// Ring identities that hold whatever the atoms are, written so that the arithmetic as it builds does not fold them:
// they cancel only once distributed.
struct Identity {
  const char *name;
  Build build;
};

std::vector<Identity> identities() {
  return {
      {.name = "(a + b)(a - b) - (a^2 - b^2), a = pi, b = e^2",
       .build =
           [](ExactExprs &x) {
             const XId a = pi(x);
             const XId b = e2(x);
             return x.sub(x.mul(x.add(a, b), x.sub(a, b)), x.sub(square(x, a), square(x, b)));
           }},
      {.name = "(a + b)^2 - (a^2 + 2ab + b^2), a = pi, b = e^2",
       .build =
           [](ExactExprs &x) {
             const XId a = pi(x);
             const XId b = e2(x);
             const XId sum = x.add(a, b);
             return x.sub(x.mul(sum, sum),
                          x.add(std::vector<XId>{square(x, a), x.mul(std::vector<XId>{n(x, 2), a, b}), square(x, b)}));
           }},
      {.name = "a(b + c) - ab - ac, a = e^2, b = pi, c = log 3",
       .build =
           [](ExactExprs &x) {
             const XId a = e2(x);
             const XId b = pi(x);
             const XId c = log3(x);
             return x.sub(x.mul(a, x.add(b, c)), x.add(x.mul(a, b), x.mul(a, c)));
           }},
      {.name = "(ab + c)(ab - c) - (a^2 b^2 - c^2), a = e^2, b = pi, c = log 3",
       .build =
           [](ExactExprs &x) {
             const XId a = e2(x);
             const XId b = pi(x);
             const XId c = log3(x);
             const XId ab = x.mul(a, b);
             return x.sub(x.mul(x.add(ab, c), x.sub(ab, c)), x.sub(x.mul(square(x, a), square(x, b)), square(x, c)));
           }},
      {.name = "(e^2 + 1)^3 - (e^6 + 3 e^4 + 3 e^2 + 1)",
       .build =
           [](ExactExprs &x) {
             const XId a = e2(x);
             const XId sum = x.add(a, n(x, 1));
             return x.sub(
                 x.mul(std::vector<XId>{sum, sum, sum}),
                 x.add(std::vector<XId>{x.exp(n(x, 6)), x.mul(n(x, 3), x.exp(n(x, 4))), x.mul(n(x, 3), a), n(x, 1)}));
           }},
  };
}

// Ring identities in rational powers, 0 once a monomial's powers of one base merge (b^s·b^t = b^(s + t), the whole
// part of a rational exponent a power of the base: a^3 = 2 for a = 2^(1/3)), written so that the arithmetic as it
// builds does not fold them. A negative base's principal powers merge as a positive one's ((−2)^(1/3) cubed is −2).
std::vector<Identity> rationalPowerIdentities() {
  return {
      {.name = "(a + 1)^3 - 3 a^2 - 3 a - 3, a = 2^(1/3)",
       .build =
           [](ExactExprs &x) {
             const XId a = power(x, 2, 1, 3);
             return x.add(std::vector<XId>{x.pow(x.add(a, n(x, 1)), n(x, 3)), x.mul(n(x, -3), power(x, 2, 2, 3)),
                                           x.mul(n(x, -3), a), n(x, -3)});
           }},
      {.name = "(a + 1)(a^2 - a + 1) - 3, a = 2^(1/3)",
       .build =
           [](ExactExprs &x) {
             const XId a = power(x, 2, 1, 3);
             return x.sub(x.mul(x.add(a, n(x, 1)), x.add(std::vector<XId>{power(x, 2, 2, 3), x.neg(a), n(x, 1)})),
                          n(x, 3));
           }},
      {.name = "(b - 1)^3 - 4 + 3 b^2 - 3 b, b = 5^(1/3)",
       .build =
           [](ExactExprs &x) {
             const XId b = power(x, 5, 1, 3);
             return x.add(std::vector<XId>{x.pow(x.sub(b, n(x, 1)), n(x, 3)), n(x, -4),
                                           x.mul(n(x, 3), power(x, 5, 2, 3)), x.mul(n(x, -3), b)});
           }},
      {.name = "(a + 1)^4 - 6 a - 6 a^2 - 9, a = 2^(1/3): a^4 is 2 a",
       .build =
           [](ExactExprs &x) {
             const XId a = power(x, 2, 1, 3);
             return x.add(std::vector<XId>{x.pow(x.add(a, n(x, 1)), n(x, 4)), x.mul(n(x, -6), a),
                                           x.mul(n(x, -6), power(x, 2, 2, 3)), n(x, -9)});
           }},
      {.name = "(2^(1/3) + 1)(2^(1/6) + 1) - 2^(1/2) - 2^(1/3) - 2^(1/6) - 1: unlike denominators",
       .build =
           [](ExactExprs &x) {
             const XId third = power(x, 2, 1, 3);
             const XId sixth = power(x, 2, 1, 6);
             return x.sub(x.mul(x.add(third, n(x, 1)), x.add(sixth, n(x, 1))),
                          x.add(std::vector<XId>{power(x, 2, 1, 2), third, sixth, n(x, 1)}));
           }},
      {.name = "(r + 1)^3 - (-2 + 3 r^2 + 3 r + 1), r = (-2)^(1/3), principal",
       .build =
           [](ExactExprs &x) {
             const XId r = power(x, -2, 1, 3);
             return x.sub(x.pow(x.add(r, n(x, 1)), n(x, 3)),
                          x.add(std::vector<XId>{n(x, -1), x.mul(n(x, 3), power(x, -2, 2, 3)), x.mul(n(x, 3), r)}));
           }},
      {.name = "(e^(1/3) + 1)^3 - (e + 3 e^(2/3) + 3 e^(1/3) + 1)",
       .build =
           [](ExactExprs &x) {
             const auto e = [&](std::int64_t numerator) {
               return x.exp(x.number(*Rational::fraction(Integer(numerator), Integer(3))));
             };
             return x.sub(x.pow(x.add(e(1), n(x, 1)), n(x, 3)),
                          x.add(std::vector<XId>{e(3), x.mul(n(x, 3), e(2)), x.mul(n(x, 3), e(1)), n(x, 1)}));
           }},
  };
}

// Each identity's value: not folded as built, decided 0 by the zero question (which reads the expansion) and by
// equality; its decimals "0" with flat work; 0 to its power is 1 (0^0), decided as built; and its square root's
// decimals "0" too (a value that reads the zero).
void expectDecidedZeros(const std::vector<Identity> &identities) {
  for (const Identity &identity : identities) {
    {
      Context ctx;
      Formulas formulas;
      ExactExprs x(ctx, formulas);
      const XId zero = identity.build(x);
      ASSERT_FALSE(x.rational(zero).has_value()) << identity.name << ": folded as built, " << x.text(zero);
      EXPECT_EQ(x.is_zero(zero), Truth::yes) << identity.name;
      EXPECT_EQ(x.equals(zero, x.number(Rational(0))), Truth::yes) << identity.name;
      EXPECT_EQ(x.pow(n(x, 0), zero), n(x, 1)) << identity.name << ": 0^z is " << x.text(x.pow(n(x, 0), zero));
    }
    const std::vector<std::string> zeros(kDigits.size(), "0");
    for (const auto &[what, build] : std::vector<std::pair<const char *, Build>>{
             {"the value", identity.build},
             {"its square root", [&](ExactExprs &x) { return x.sqrt(identity.build(x)); }}}) {
      const Rounded smaller = roundedWithin(smallerBudget(), build);
      const Rounded larger = roundedWithin(largerBudget(), build);
      EXPECT_EQ(smaller.decimals, zeros) << identity.name << ", " << what;
      EXPECT_EQ(larger.decimals, smaller.decimals) << identity.name << ", " << what;
      EXPECT_EQ(larger.work, smaller.work) << identity.name << ", " << what;
      EXPECT_LT(smaller.work, smallerBudget() / 100) << identity.name << ", " << what;
    }
  }
}

TEST(DecimalOfAZeroTest, ARingIdentityInTranscendentalAtomsRoundsToZeroWithFlatWork) {
  expectDecidedZeros(identities());
}

TEST(DecimalOfAZeroTest, ARingIdentityInRationalPowersRoundsToZeroWithFlatWork) {
  expectDecidedZeros(rationalPowerIdentities());
}

// 0^t is 1 at t = 0 and 0 elsewhere: at a t whose zero the zero decider leaves undecided, a ring identity's 0 (the
// regression program's alpha is max(17, 0^z)·√2) or (cos 1)^2 + (sin 1)^2 - 1, [0, 1] holds it, so max(17, 0^t) is 17
// without deciding t.
TEST(DecimalOfAZeroTest, ZeroToAnUndecidedPowerIsHeldBetweenItsTwoValues) {
  const auto undecided = [](ExactExprs &x) {
    const XId one = n(x, 1);
    return x.sub(x.add(square(x, x.cos(one)), square(x, x.sin(one))), one);
  };
  {
    Context ctx;
    Formulas formulas;
    ExactExprs x(ctx, formulas);
    ASSERT_EQ(x.is_zero(undecided(x)), Truth::unknown) << x.text(undecided(x));
  }
  const std::vector<std::pair<const char *, Build>> cases{
      {"max(17, 0^z), z a ring identity's 0",
       [](ExactExprs &x) { return x.max(n(x, 17), x.pow(n(x, 0), identities().front().build(x))); }},
      {"max(17, 0^t), t = (cos 1)^2 + (sin 1)^2 - 1",
       [&](ExactExprs &x) { return x.max(n(x, 17), x.pow(n(x, 0), undecided(x))); }},
  };
  // 17 to 1, 10 and 50 significant digits
  const std::vector<std::string> seventeen{"2e+1", "17.00000000", "17." + std::string(48, '0')};
  for (const auto &[name, build] : cases) {
    const Rounded smaller = roundedWithin(smallerBudget(), build);
    const Rounded larger = roundedWithin(largerBudget(), build);
    EXPECT_EQ(smaller.decimals, seventeen) << name;
    EXPECT_EQ(larger.decimals, smaller.decimals) << name;
    EXPECT_EQ(larger.work, smaller.work) << name;
  }
}

// A value of tiny magnitude is not 0: its digits come from its enclosure, whose exponent holds the magnitude.
TEST(DecimalOfAZeroTest, AValueOfTinyMagnitudeIsRoundedFromItsEnclosure) {
  const std::vector<std::pair<const char *, Build>> cases{
      {"e^-1000", [](ExactExprs &x) { return x.exp(n(x, -1000)); }},
      {"pi e^-2000", [](ExactExprs &x) { return x.mul(pi(x), x.exp(n(x, -2000))); }},
      {"(a + b)(a - b) - (a^2 - b^2) + e^-500",
       [](ExactExprs &x) { return x.add(identities().front().build(x), x.exp(n(x, -500))); }},
  };
  const std::vector<std::vector<std::string>> expected{
      {"5e-435", "5.075958898e-435", "5.0759588975494567652918094795743369193055992828928e-435"},
      {"8e-869", "8.094426170e-869", "8.0944261702053125382830125431921363952863922848903e-869"},
      {"7e-218", "7.124576407e-218", "7.1245764067412855315491573771227552469277568761943e-218"},
  };
  for (std::size_t k = 0; k < cases.size(); ++k) {
    const Rounded smaller = roundedWithin(smallerBudget(), cases[k].second);
    const Rounded larger = roundedWithin(largerBudget(), cases[k].second);
    for (std::size_t d = 0; d < kDigits.size(); ++d) {
      EXPECT_EQ(smaller.decimals[d], expected[k][d]) << cases[k].first << " at " << kDigits[d] << " digits";
    }
    EXPECT_EQ(larger.decimals, smaller.decimals) << cases[k].first;
    EXPECT_EQ(larger.work, smaller.work) << cases[k].first;
  }
}

// A value on a rounding boundary, written in a form no exact question here decides equal to it: (cos 1)² +
// (sin 1)² is 1 and 2^(log 3) is 3^(log 2). No precision settles on which side of the boundary such a value is, so its
// directed decimal is unknown once its ball places it far past the digits asked for; the day the decider proves the
// equality it is the boundary's own decimal. Either way: never another decimal, the same work under a work budget a
// hundred times larger, and a small part of the smaller one (the refinement climbed until the budget was spent).
// Rounded to the nearest, or on no boundary of the digits asked for, the value has its digits.
TEST(DecimalOfAZeroTest, AValueOnABoundaryIsItsDecimalOrUnknownWithFlatWork) {
  const auto pythagoras = [](ExactExprs &x) {
    const XId one = n(x, 1);
    return x.add(square(x, x.cos(one)), square(x, x.sin(one)));
  };
  // 2 + 2^(log 3) − 3^(log 2): 2, the two powers equal by no form read
  const auto two = [](ExactExprs &x) {
    return x.add(n(x, 2), x.sub(x.pow(n(x, 2), x.log(n(x, 3))), x.pow(n(x, 3), x.log(n(x, 2)))));
  };
  // e^(log 2): 2 by its form (a power of a real exponential is the exponential of the product)
  const auto folded = [](ExactExprs &x) { return x.pow(x.exp(n(x, 1)), x.log(n(x, 2))); };
  struct Case {
    const char *name;
    Build build;
    std::int64_t value; // what it is, exactly
    DecimalRounding way;
    std::vector<bool> decidedToday; // at kDigits: its digits are certified
  };
  const std::vector<Case> cases{
      {.name = "(cos 1)^2 + (sin 1)^2, down",
       .build = pythagoras,
       .value = 1,
       .way = DecimalRounding::down,
       .decidedToday = {false, false, false}},
      {.name = "(cos 1)^2 + (sin 1)^2, up",
       .build = pythagoras,
       .value = 1,
       .way = DecimalRounding::up,
       .decidedToday = {false, false, false}},
      {.name = "1 + 2^(log 3) - 3^(log 2), down",
       .build = [&](ExactExprs &x) { return x.sub(two(x), n(x, 1)); },
       .value = 1,
       .way = DecimalRounding::down,
       .decidedToday = {false, false, false}},
      {.name = "1024 (1 + 2^(log 3) - 3^(log 2)), up: 1024 is on no boundary of one digit",
       .build = [&](ExactExprs &x) { return x.mul(n(x, 1024), x.sub(two(x), n(x, 1))); },
       .value = 1024,
       .way = DecimalRounding::up,
       .decidedToday = {true, false, false}},
      {.name = "e^(log 2) - 1, down: 1 by its form",
       .build = [&](ExactExprs &x) { return x.sub(folded(x), n(x, 1)); },
       .value = 1,
       .way = DecimalRounding::down,
       .decidedToday = {true, true, true}},
      {.name = "(cos 1)^2 + (sin 1)^2, to the nearest",
       .build = pythagoras,
       .value = 1,
       .way = DecimalRounding::nearest,
       .decidedToday = {true, true, true}},
  };
  for (const Case &c : cases) {
    std::vector<Rounded> rounded;
    std::vector<std::string> exact; // the decimals of the number it is
    for (const std::uint64_t steps : {smallerBudget(), largerBudget()}) {
      Context ctx(Domain(), Budget{.compilation_steps = steps});
      Formulas formulas;
      ExactExprs x(ctx, formulas);
      const XId value = c.build(x);
      Rounded out;
      const std::uint64_t before = ctx.work_spent();
      for (const int digits : kDigits) {
        const auto decimal = x.rounded_decimal(value, digits, c.way);
        out.decimals.push_back(decimal ? decimal->text() : "unknown");
      }
      out.work = ctx.work_spent() - before;
      rounded.push_back(std::move(out));
      if (exact.empty()) {
        for (const int digits : kDigits) {
          const auto decimal = x.rounded_decimal(n(x, c.value), digits, c.way);
          ASSERT_TRUE(decimal.has_value()) << c.name;
          exact.push_back(decimal ? decimal->text() : std::string("no decimal"));
        }
      }
    }
    for (std::size_t d = 0; d < kDigits.size(); ++d) {
      if (c.decidedToday[d]) {
        EXPECT_EQ(rounded[0].decimals[d], exact[d]) << c.name << " at " << kDigits[d] << " digits";
      } else {
        EXPECT_TRUE(rounded[0].decimals[d] == "unknown" || rounded[0].decimals[d] == exact[d])
            << c.name << " at " << kDigits[d] << " digits: " << rounded[0].decimals[d]
            << ", which is neither unknown nor " << exact[d];
      }
    }
    EXPECT_EQ(rounded[1].decimals, rounded[0].decimals) << c.name;
    EXPECT_EQ(rounded[1].work, rounded[0].work) << c.name;
    EXPECT_LT(rounded[0].work, smallerBudget() / 100) << c.name;
  }
}

// Operands that cancel set the precision their difference needs, whatever the digits asked for, and the refinement
// goes on to it: √(2^10000 + 2^5000) − 2^5000 is 1/2 less 2^−5003 (a ball still wide is refined on), and √(2^10000 +
// 1) − 2^5000 is 2^−5001, a ball that holds 0 at every precision below ten thousand bits for a value decided not 0.
TEST(DecimalOfAZeroTest, OperandsThatCancelStillGetTheirDigits) {
  Context ctx;
  Formulas formulas;
  ExactExprs x(ctx, formulas);
  const XId large = x.number(Rational(power2(5000)));
  const std::vector<std::pair<XId, XId>> cases{
      {x.sub(x.sqrt(x.add(x.number(Rational(power2(10000))), large)), large),
       x.number(*Rational::fraction(Integer(1), Integer(2)))},
      {x.sub(x.sqrt(x.add(x.number(Rational(power2(10000))), n(x, 1))), large),
       x.number(*Rational::fraction(Integer(1), power2(5001)))},
  };
  for (const auto &[difference, near] : cases) {
    ASSERT_EQ(x.is_zero(difference), Truth::no) << x.text(near);
    for (const int digits : kDigits) {
      const auto decimal = x.rounded_decimal(difference, digits);
      const auto want = x.rounded_decimal(near, digits);
      ASSERT_TRUE(decimal.has_value()) << x.text(near) << " at " << digits;
      ASSERT_TRUE(want.has_value()) << x.text(near) << " at " << digits;
      EXPECT_EQ(decimal->text(), want->text()) << x.text(near) << " at " << digits;
    }
  }
}

} // namespace
} // namespace marble::math
