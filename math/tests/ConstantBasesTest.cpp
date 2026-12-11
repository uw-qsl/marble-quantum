// Constant bases at exponents of any size: only 0, 1 and -1 are folded at any
// exponent, so a fraction's power is its value; a negative or a fractional base past any number is its sign's and its
// parts' powers; a composite base's parts are numbers only while their product fits; a constant past any number mod a
// constant is its residues'; and a large square splits in one power.

#include <array>
#include <format>
#include <span>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Canonical.h"
#include "marble/math/Context.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using testing::canonical;
using testing::read;
using testing::steps_in;
using testing::value_or_fail;

// Only 0, 1 and -1 fold, not every base of |b| <= 1: (1/2)^5 reads as 1/32, never as 1 (a soundness check).
TEST(ConstantBases, AFractionsPowerIsItsValue) {
  Context ctx;
  EXPECT_EQ(canonical(ctx, "(1/2)^5"), "1/32");
  EXPECT_EQ(canonical(ctx, "(2/3)^2 * 9"), "4");
  EXPECT_EQ(canonical(ctx, "(-1/3)^3 * 27 * N"), "-N");
  EXPECT_EQ(canonical(ctx, "(3/2)^2"), "9/4");
  EXPECT_EQ(canonical(ctx, "(1/2)^0"), "1");
  EXPECT_EQ(canonical(ctx, "(-1)^5"), "-1");
  EXPECT_EQ(canonical(ctx, "0^0"), "1");
  EXPECT_EQ(canonical(ctx, "0^5"), "0");
}

// (-2)^(2^100) is read, not refused, and pow(-2, 10^7) is an atom as pow(2, 10^7) is, not a number of 10 M bits.
TEST(ConstantBases, ANegativeOrAFractionalBaseAtAnyExponent) {
  Context ctx;
  EXPECT_EQ(canonical(ctx, "(-2)^5"), "-32");
  EXPECT_EQ(canonical(ctx, "(-2/3)^3"), "-8/27");
  for (const char *text :
       {"(-2)^(2^100)", "(-2)^(2^100 + 1)", "(-1/2)^(2^100 + 1)", "(2/3)^(2^30)", "(-2)^30000000", "(-6)^(2^40 + 1)"}) {
    const PolyId p = value_or_fail(ctx.parse(text));
    EXPECT_FALSE(ctx.constant_value(p).has_value()) << text; // its powers past any number are atoms
    EXPECT_EQ(read(ctx, ctx.text(p)), p) << text;
  }
  EXPECT_EQ(canonical(ctx, "(-2)^(2^100 + 1)"), "-2^1267650600228229401496703205377");
  EXPECT_EQ(canonical(ctx, "(-2)^(2^100) - 2^(2^100)"), "0");
  EXPECT_EQ(canonical(ctx, "(2/3)^(2^30) * 3^(2^30)"), "2^1073741824");
  EXPECT_EQ(read(ctx, "pow(-2, 2^100 + 1)", Sort::index), read(ctx, "-2^(2^100 + 1)", Sort::index));
  EXPECT_EQ(read(ctx, "pow(-2, 10000000)", Sort::index), read(ctx, "pow(2, 10000000)", Sort::index));
  EXPECT_EQ(canonical(ctx, "pow(-3, 3)"), "-27");
  EXPECT_FALSE(ctx.internal_error().has_value());
}

// 6^7000000 is read: 2^7000000 and 3^7000000 each fit, their product of 18 M bits does not. The largest part
// is an atom until the rest fits.
TEST(ConstantBases, ACompositeBasesPartsFitTogether) {
  Context ctx;
  for (const char *text : {"6^7000000", "6^10000000", "30^4000000", "6^(2^100)"}) {
    const PolyId p = value_or_fail(ctx.parse(text));
    EXPECT_FALSE(ctx.constant_value(p).has_value()) << text;
  }
  EXPECT_EQ(canonical(ctx, "6^(2^30) - 2^(2^30) * 3^(2^30)"), "0");
  EXPECT_EQ(canonical(ctx, "6^5"), "7776");
  // the kept part of a tie by a total order, the larger prime (whatever order the library's sort leaves)
  for (const char *text : {"6^7000000", "(2/3)^7000000"}) {
    const PolyId p = read(ctx, text);
    ASSERT_EQ(ctx.terms(p).size(), 1U) << text;
    const std::span<const Factor> factors = ctx.factors(ctx.terms(p).front().monomial);
    ASSERT_EQ(factors.size(), 1U) << text;
    EXPECT_EQ(ctx.data(factors.front().symbol).prime, Integer(3)) << text;
  }
  // a substitution's constant powers together, as a literal's (6^n at n := 2^23 is not 2^K and
  // 3^K multiplied, past the bits)
  Context domain(testing::domain_of("n >= 0"));
  const std::optional<SymbolId> n = domain.as_symbol(read(domain, "n"));
  ASSERT_TRUE(n.has_value());
  const std::array map = {std::pair(*n, read(domain, "8388608", Sort::index))};
  const PolyId image = value_or_fail(domain.substitute(read(domain, "6^n", Sort::index), map));
  EXPECT_FALSE(domain.constant_value(image).has_value());
  const std::array args = {image, read(domain, "1000003", Sort::index)};
  EXPECT_EQ(domain.text(value_or_fail(domain.opaque(OpaqueOp::mod, args))), "988356"); // 6^(2^23) mod 1000003
  // a fraction's numerator and denominator together ((2/3)^7000000 is two numbers that
  // each fit but do not fit multiplied)
  for (const char *text : {"(2/3)^7000000", "(3/2)^7000000", "(-2/3)^7000000", "(10/3)^7000000", "(2/15)^4000000",
                           "(6/5)^4000000", "(30/7)^3000000"}) {
    const PolyId p = value_or_fail(ctx.parse(text));
    EXPECT_FALSE(ctx.constant_value(p).has_value()) << text;
  }
  EXPECT_EQ(canonical(ctx, "(-1)^(2^100)"), "1");
  EXPECT_EQ(ctx.sort(read(ctx, "(-1)^(2^100)")), ctx.sort(read(ctx, "(-1)^5"))); // one sort at any exponent
  EXPECT_FALSE(ctx.internal_error().has_value());
}

// [2^K mod 3 == 1] folds to a residue by modular exponentiation, never in steps linear in K,
// its work in K's bits.
TEST(ConstantBases, AConstantPastAnyNumberModAConstant) {
  Context ctx;
  EXPECT_EQ(canonical(ctx, "mod(2^(2^100), 3)"), "1");
  EXPECT_EQ(canonical(ctx, "mod(2^33554432, 3)"), "1");
  EXPECT_EQ(canonical(ctx, "mod(2^(2^100 + 1), 3)"), "2");
  EXPECT_EQ(canonical(ctx, "mod(3 * 2^(2^100) + 5^(2^90), 7)"), "1"); // 3 * 2 + 5^4 mod 7
  EXPECT_EQ(canonical(ctx, "mod(pow(-2, 2^100 + 1), 3)"), "1");       // -2 mod 3
  EXPECT_EQ(canonical(ctx, "mod(-(2^(2^100)), 3)"), "2");             // the remainder with the divisor's sign
  EXPECT_EQ(canonical(ctx, "mod(2^(2^100), -3)"), "-2");
  EXPECT_EQ(canonical(ctx, "mod(2^(2^100), 2)"), "0");
  // div stays the operation (no fraction on an atom, whose text the index reader could not take),
  // and a quotient's residue is its dividend's: x div d mod m from x mod |d| m and x mod d
  EXPECT_EQ(canonical(ctx, "div(2^(2^30), 3)"), "div(2^1073741824, 3)");
  EXPECT_EQ(canonical(ctx, "mod(div(2^(2^100), 3), 5)"), "0");
  EXPECT_EQ(canonical(ctx, "mod(div(2^(2^100), -3), 7)"), "1");
  EXPECT_EQ(canonical(ctx, "mod(div(div(2^(2^100), 3), 2), 7)"), "2");
  EXPECT_EQ(canonical(ctx, "mod(shr(2^(2^100) + 5, 3), 11)"), "8"); // div by 2^3
  for (const char *text : {"div(2^(2^30), 3)", "div(2^(2^30), 2)", "shr(2^(2^30), 1)", "n + div(2^(2^100), -3)"}) {
    Context fresh(testing::domain_of("n >= 1"));
    const PolyId p = read(fresh, text, Sort::index);
    EXPECT_EQ(read(fresh, fresh.text(p), Sort::index), p) << text; // read back, no refusal
    EXPECT_FALSE(fresh.internal_error().has_value()) << text;
  }
  for (const auto &[text, value] : {std::pair("2 ^ (2 ^ 30) mod 3", "1"), std::pair("(2 ^ (2 ^ 100) div 3) mod 5", "0"),
                                    std::pair("(0 - 2) ^ (2 ^ 30 + 1) mod 3", "1")}) {
    Context own; // a Context answers for one arena of formulas
    Formulas formulas;
    const ExprId e = value_or_fail(parse_formula(formulas, text));
    EXPECT_EQ(own.text(value_or_fail(math::canonical(own, formulas, e))), value) << text; // folded before mod unfolds
  }
  // nested quotients one residue a level, a parameter found before any (not 2^D calls
  // at depth D)
  std::string nested = "2^(2^100)";
  std::string parametric = "n";
  for (int d = 0; d < 40; ++d) {
    nested = std::format("div({} + {}, 3)", nested, d);
    parametric = std::format("div({} + {}, 3)", parametric, d);
  }
  for (const std::string &x : {nested, parametric}) {
    Context fresh(testing::domain_of("n >= 0"));
    const std::uint64_t work = steps_in(fresh, [&] { (void)read(fresh, std::format("mod({}, 5)", x), Sort::index); });
    EXPECT_LT(work, 50'000U) << x.substr(0, 40);
  }
  for (const char *k : {"2^40", "2^100", "2^1000"}) {
    const std::uint64_t work = steps_in(ctx, [&] { (void)read(ctx, std::format("mod(2^({}) + 1, 1000003)", k)); });
    EXPECT_LT(work, 20000U) << k; // polylog: k's bits, never its value
  }
}

// split_square takes a prime's half power in one power by squaring, not in its multiplicity / 2 products of growing
// size: sqrt(2^(2^21)) splits in one power.
TEST(ConstantBases, ALargeSquareSplitsInOnePower) {
  Context ctx;
  Formulas formulas;
  ExactExprs exprs(ctx, formulas);
  constexpr std::uint64_t kBits = 2'097'152; // 2^21
  const XId square = exprs.number(Rational(power2(kBits)));
  EXPECT_EQ(exprs.sqrt(square), exprs.number(Rational(power2(kBits / 2))));
  EXPECT_EQ(exprs.sqrt(exprs.number(Rational(power2(kBits) * Integer(3)))),
            exprs.mul(exprs.number(Rational(power2(kBits / 2))), exprs.sqrt(exprs.number(Rational(3)))));
}

} // namespace
} // namespace marble::math
