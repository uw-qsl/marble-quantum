// One value, one form, over the parameters' domain (ExactExpr.h): a rational base's power to a size is the Context's
// power (ExactExprs::power), and |x| and max fold where the domain decides a sign or an order by the operands' ranges
// (range_by_form). Examples:
// ((2^n − 1)/2 and −2^n − 2 under |·| at n ≥ 1, max(3, 2^n + 2)).

#include <algorithm>
#include <array>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

using testing::read;

class ExactDomainFormsTest : public ::testing::Test {
protected:
  explicit ExactDomainFormsTest(std::string_view domain = "") : ctx(*Domain::parse(domain)) {}
  XId size(std::string_view text, Sort sort = Sort::index) { return x.size(read(ctx, text, sort)); }
  XId num(std::int64_t p, std::int64_t q = 1) { return x.number(*Rational::fraction(Integer(p), Integer(q))); }
  // c's value at n, a rational where it folds to one
  std::optional<Rational> at(XId c, std::int64_t n) {
    Names names;
    names.params.emplace("n", Integer(n));
    const std::expected<XId, Error> v = x.at(c, names);
    return v ? x.rational(*v) : std::nullopt;
  }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

class AtLeastOne : public ExactDomainFormsTest {
protected:
  AtLeastOne() : ExactDomainFormsTest("n >= 1") {}
};

// The extents' 2^n and a program's 2^n are one size: an integer base to an index exponent decided ≥ 0 is the Context's
// index power. A base below 1 or a fraction, and an exponent not decided ≥ 0, stay pow nodes (their growth is the pow
// node's: (3/2)^n superpolylog, where 3^n·2^(−n) would not be), each of its value at every point (2^(n − 5) is 1/4 at
// n = 3, where the language's index power would be 0).
TEST_F(ExactDomainFormsTest, AnIntegerBaseToASizeIsTheContextsIndexPower) {
  EXPECT_EQ(x.pow(num(2), size("n")), size("2^n"));
  EXPECT_EQ(x.pow_open(num(2), size("n")), size("2^n"));
  EXPECT_EQ(x.pow(num(12), size("n + 1")), size("12^(n + 1)"));
  EXPECT_EQ(x.mul(num(1, 2), x.pow(num(2), size("n"))), x.mul(num(1, 2), size("2^n")));
  const std::set<std::string, std::less<>> logs{"n"};
  EXPECT_EQ(x.growth(x.pow(num(2), size("n")), logs), Growth::superpolylog);
  const std::array<std::tuple<XId, std::string_view, std::int64_t, Rational>, 4> kept = {{
      {num(1, 2), "n", 3, *Rational::fraction(Integer(1), Integer(8))},
      {num(3, 2), "n", 4, *Rational::fraction(Integer(81), Integer(16))},
      {num(2), "n - 5", 3, *Rational::fraction(Integer(1), Integer(4))},
      {num(2, 3), "2 * n + 1", 1, *Rational::fraction(Integer(8), Integer(27))},
  }};
  for (const auto &[base, exponent, n, want] : kept) {
    const XId c = x.pow(base, size(exponent));
    EXPECT_EQ(x.node(c).op, XOp::pow) << x.text(c);
    EXPECT_EQ(at(c, n), std::optional(want)) << x.text(c);
  }
  EXPECT_EQ(x.growth(x.pow(num(3, 2), size("n")), logs), Growth::superpolylog);
  // a power the polynomials do not hold stays a power: an exponent that is itself a power, a negative base
  for (const XId c : {x.pow(num(2), size("2^n")), x.pow(num(-2), size("n"))}) {
    EXPECT_EQ(x.node(c).op, XOp::pow) << x.text(c);
  }
}

// On n ≥ 1: (2^n − 1)/2 ≥ 1/2 is its own modulus, −2^n − 2 ≤ −4 its negation's, and max(3, 2^n + 2) is 2^n + 2;
// a sign or an order the ranges do not decide stays as written (n − 2 and 2^n − 3 are −1 at n = 1; n against 2^n + 2 is
// no range's).
TEST_F(AtLeastOne, AModulusAndAMaximumFoldWhereTheDomainDecides) {
  const XId half = x.add(num(-1, 2), x.mul(num(1, 2), size("2^n")));
  EXPECT_EQ(x.abs(half), half);
  const XId negative = size("-2^n - 2");
  EXPECT_EQ(x.abs(negative), size("2^n + 2")); // the size negated, as growth reads |−2^n − 2|
  EXPECT_EQ(x.max(num(3), x.abs(negative)), size("2^n + 2"));
  EXPECT_EQ(x.abs(x.add(num(-2), x.mul(num(-1, 2), size("2^n")))), x.add(num(2), x.mul(num(1, 2), size("2^n"))));
  EXPECT_EQ(x.growth(x.abs(negative), {"n"}), Growth::superpolylog);
  EXPECT_EQ(x.max(num(0), size("2^n - 1")), size("2^n - 1"));
  EXPECT_EQ(x.abs(x.mul(num(-1, 2), size("2^n + 1"))), x.mul(num(1, 2), size("2^n + 1")));
  const XId two = x.max(std::vector<XId>{num(3), size("n"), size("2^n + 2")});
  EXPECT_EQ(two, x.max(size("n"), size("2^n + 2")));
  for (const XId c : {x.abs(size("n - 2")), x.abs(x.add(size("2^n"), num(-3)))}) {
    EXPECT_EQ(x.node(c).op, XOp::abs) << x.text(c);
  }
  EXPECT_EQ(x.node(x.max(size("n"), num(2))).op, XOp::max);
}

// A size no monotone form bounds is signed by the domain's decider: max(0, (N − 1)²) and max(0, N² − N) at N ≥ 1, and
// max(0, and(2^n − 1, 1)), are their second items (the per-value loaders' α against their entries' lo).
TEST_F(AtLeastOne, ASizeTheDeciderSignsIsItsOwnMaximumWithZero) {
  for (const std::string_view text : {"n^2 - 2 * n + 1", "n^2 - n", "and(2^n - 1, 1)"}) {
    EXPECT_EQ(x.max(num(0), size(text)), size(text)) << text;
    EXPECT_EQ(x.abs(size(text)), size(text)) << text;
  }
  EXPECT_EQ(x.abs(size("-n^2 + n")), size("n^2 - n"));
  EXPECT_EQ(x.node(x.max(num(0), size("n^2 - 3 * n + 1"))).op, XOp::max); // −1 at n = 1, 2
}

// positive_on_domain is positive() folded where e's range decides it: at n ≥ 1, [n ≥ 1] and [2^n ≥ 1] are 1 and
// [1 − n ≥ 1] is 0, while [n − 1 ≥ 1] and [w(n) ≥ 1] (0 at n = 1) stay; at n ≥ 0, [n ≥ 1] stays positive(n).
TEST_F(AtLeastOne, AnIndicatorTheDomainDecidesIsItsNumber) {
  EXPECT_EQ(x.positive_on_domain(size("n")), num(1));
  EXPECT_EQ(x.positive_on_domain(size("2^n")), num(1));
  EXPECT_EQ(x.positive_on_domain(x.add(size("n"), x.width(size("n")))), num(1));
  EXPECT_EQ(x.positive_on_domain(size("1 - n")), num(0));
  EXPECT_EQ(x.positive_on_domain(num(3)), num(1));
  for (const XId open : {size("n - 1"), x.width(size("n"))}) {
    EXPECT_EQ(x.positive_on_domain(open), x.positive(open)) << x.text(open);
    EXPECT_EQ(x.node(x.positive_on_domain(open)).op, XOp::positive) << x.text(open);
  }
}

TEST_F(ExactDomainFormsTest, AnIndicatorTheDomainLeavesOpenStays) {
  EXPECT_EQ(x.text(x.positive_on_domain(size("n"))), "positive(n)");
  EXPECT_EQ(x.positive_on_domain(size("n + 1")), num(1));
  EXPECT_EQ(x.positive_on_domain(size("0 - n")), num(0));
}

// An even natural power of a value real by its form is at least 0 by its form, whatever its sign and whether or not it
// has an end: log(n + 1)², (√n − 2)², ((n − 3)/(n + 1))², (1 − (1/10)^(2^n))⁴ and a sum of such squares are their own
// modulus, and the walk by form alone (positive_form) reads (n − 3)² as at least 0. A base that may be complex has no
// such sign ((2^n + i)², √(3 − 2^n)², exp(i·n)²), nor has an odd power of a real value that changes sign. An even
// power of a base with no end has no range (rightly: (2^n + i)² is 15 + 8i at n = 2), so these would be read
// through |·| (|log(n + 1)|², printed in α's formula).
class Natural : public ExactDomainFormsTest {
protected:
  Natural() : ExactDomainFormsTest("n >= 0") {} // a program's parameter
};

TEST_F(Natural, AnEvenPowerOfARealBaseIsAtLeastZero) {
  const XId n = size("n");
  const std::array<XId, 4> reals = {x.log(size("n + 1")), x.add(x.sqrt(n), num(-2)),
                                    x.quotient(size("n - 3"), size("n + 1")),
                                    x.sub(num(1), x.pow(num(1, 10), size("2^n")))};
  for (const XId base : reals) {
    EXPECT_EQ(x.is_real(base), Truth::yes) << x.text(base);
    for (const std::int64_t k : {2, 4, 6}) {
      const XId even = x.pow(base, num(k));
      EXPECT_EQ(x.abs(even), even) << x.text(even);
    }
  }
  const XId squares = x.add(x.pow(reals[0], num(2)), x.pow(reals[1], num(2)));
  EXPECT_EQ(x.abs(squares), squares) << x.text(squares);
  EXPECT_TRUE(x.positive_form(x.pow(size("n - 3"), num(2))));
  EXPECT_TRUE(x.positive_form(x.pow(size("n - 3"), num(4))));
  EXPECT_FALSE(x.positive_form(x.pow(size("n - 3"), num(3)))); // negative at n = 0
  const XId odd = x.pow(reals[1], num(3));                     // −8 at n = 0
  EXPECT_NE(x.abs(odd), odd) << x.text(odd);
  const std::array<XId, 3> notReal = {x.add(size("2^n"), x.imag()), x.sqrt(x.sub(num(3), size("2^n"))),
                                      x.exp(x.mul(x.imag(), n))};
  for (const XId base : notReal) {
    const XId even = x.pow(base, num(2));
    EXPECT_NE(x.abs(even), even) << x.text(even);
  }
}

// phase(e, m) is exp(2π·i·e/m), 1 at m = 0 as e/0 = 0: its modulus 1 for a real e and m, its value a phase's at a
// point.
TEST_F(AtLeastOne, APhaseOfASizeIsAnExponentialOfModulusOne) {
  const XId zero = x.scalar(*parse_formula(formulas, "phase(0, 2^n)"));
  const XId one = x.scalar(*parse_formula(formulas, "phase(1, 2^n)"));
  EXPECT_EQ(x.abs(zero), num(1));
  EXPECT_EQ(x.abs(one), num(1));
  Names two;
  two.params.emplace("n", Integer(2));
  const std::expected<XId, Error> quarter = x.at(one, two);
  ASSERT_TRUE(quarter.has_value());
  EXPECT_EQ(*quarter, x.imag()); // e^(2πi/4) = i
  Names first;
  first.params.emplace("n", Integer(1));
  const std::expected<XId, Error> none = x.at(x.scalar(*parse_formula(formulas, "phase(1, n - 1)")), first);
  ASSERT_TRUE(none.has_value());
  EXPECT_EQ(*none, num(1)); // phase(1, 0) = 1
}

// The ranges' ends are bounds at every point of the domain: a modulus or a maximum the builders fold equals the one
// written, at n = 1..8, over random sums, products, moduli and maxima of numbers and sizes of either sign.
TEST_F(AtLeastOne, AFoldedModulusOrMaximumIsTheValueAtEveryPoint) {
  const std::array<std::string_view, 9> sizes = {"n",    "2^n",         "n - 2",  "3 - n",        "2^n - 3",
                                                 "-2^n", "n^2 - 2 * n", "-n - 1", "2^(n - 1) - 1"};
  std::mt19937 rng(7); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  const auto pick = [&](std::size_t k) { return static_cast<std::size_t>(rng() % k); };
  const auto leaf = [&]() {
    const auto p = static_cast<std::int64_t>(pick(9)) - 4;
    const auto q = static_cast<std::int64_t>(pick(2)) + 1;
    return pick(3) == 0 ? num(p, q) : size(sizes[pick(sizes.size())]);
  };
  std::function<XId(int)> grow = [&](int depth) -> XId {
    if (depth == 0) {
      return leaf();
    }
    switch (pick(5)) {
    case 0:
      return x.add(grow(depth - 1), grow(depth - 1));
    case 1:
      return x.mul(grow(depth - 1), grow(depth - 1));
    case 2:
      return x.abs(grow(depth - 1));
    case 3:
      return x.max(grow(depth - 1), grow(depth - 1));
    default:
      return leaf();
    }
  };
  int folded = 0;
  for (int k = 0; k < 400; ++k) {
    const XId a = grow(3);
    const XId b = grow(2);
    const XId modulus = x.abs(a);
    const XId larger = x.max(a, b);
    folded += (x.node(modulus).op != XOp::abs ? 1 : 0) + (x.node(larger).op != XOp::max ? 1 : 0);
    for (std::int64_t n = 1; n <= 8; ++n) {
      const std::optional<Rational> va = at(a, n);
      const std::optional<Rational> vb = at(b, n);
      ASSERT_TRUE(va && vb) << x.text(a) << " | " << x.text(b);
      EXPECT_EQ(at(modulus, n), std::optional(va->sign() < 0 ? -*va : *va)) << x.text(a) << " at " << n;
      EXPECT_EQ(at(larger, n), std::optional(*va < *vb ? *vb : *va)) << x.text(a) << ", " << x.text(b) << " at " << n;
    }
  }
  EXPECT_GT(folded, 100); // the folds are met, not only the forms left as written
}

// The range of a natural power by its base's (ExactByForm.cpp), read through |·|, which keeps a value of one sign on
// the domain by its range: an even power of a real base across 0 or below 0 is its own modulus, an odd power across 0
// is not. A complex base has no range, though neither end of its base is known: |(n + i)²| at n = 1 is |2i| = 2 (24
// Nov: the power was given lo = 0, true of a real base only, and |·| returned (n + i)² itself, 2i there).
TEST_F(ExactDomainFormsTest, TheRangeOfANaturalPowerIsItsBasesRaised) {
  const XId spread = x.max(size("n - 3"), size("3 - n")); // |n − 3| as a maximum, which no order folds: [−3, ∞)
  ASSERT_EQ(x.node(spread).op, XOp::max) << x.text(spread);
  const XId square = x.pow(spread, num(2));
  EXPECT_EQ(x.abs(square), square) << x.text(square);
  const XId cube = x.pow(spread, num(3));
  EXPECT_NE(x.abs(cube), cube) << x.text(cube);
  const XId below = x.pow(x.sub(num(-10), spread), num(2)); // a base at most −7
  EXPECT_EQ(x.abs(below), below) << x.text(below);
  const XId complex = x.pow(x.add(size("n"), x.imag()), num(2));
  ASSERT_EQ(x.node(complex).op, XOp::pow) << x.text(complex);
  EXPECT_EQ(at(x.abs(complex), 1), std::optional(Rational(2))) << x.text(x.abs(complex));
  EXPECT_EQ(at(x.abs(complex), 3), std::optional(Rational(10))) << x.text(x.abs(complex)); // |(3 + i)²| = 10
}

// A value times its own reciprocal is 1 by its form, and so is its quotient by itself, where the value is decided
// nonzero: an open value by its range, a square root by its radicand's (1000000007·2^n is at least 1 on the domain), a
// closed one by its enclosures (√1000000007·√(2^100000), its power kept open). The Z_N transform's α printed
// √(K·2^n)·(1/√(K·2^n)). A denominator's number stays (s·(u/(2·s)) is u/2), and a value the domain may make 0
// is left as written (n − 3 at n = 3), and so is a denominator met in part. Its power −1 is its reciprocal too: the
// merge of s·s^(−1) reads s ≠ 0 as the cancellation does, for a base written as such ((1 + π)·(1 + π)^(−1) stayed).
TEST_F(ExactDomainFormsTest, AValueTimesItsReciprocalIsOne) {
  const XId one = num(1);
  const XId u = x.add(size("n"), x.pi());
  const XId open = x.sqrt(size("1000000007 * 2^n"));
  const XId closed = x.mul(x.sqrt(num(1000000007)), x.sqrt(x.pow_open(num(2), num(100000))));
  for (const XId s : {open, closed}) {
    EXPECT_EQ(x.mul(s, x.quotient(one, s)), one) << x.text(s);
    EXPECT_EQ(x.mul(x.quotient(one, s), s), one) << x.text(s);
    EXPECT_EQ(x.quotient(s, s), one) << x.text(s);
    EXPECT_EQ(x.mul(s, x.quotient(u, x.mul(num(2), s))), x.mul(num(1, 2), u)) << x.text(s);
    // a denominator met in part is left as written: s·(u/(s·t)) keeps its quotient, t not among its factors
    const XId partly = x.mul(s, x.quotient(u, x.mul(s, size("n + 1"))));
    EXPECT_EQ(x.node(partly).op, XOp::mul) << x.text(partly);
    EXPECT_TRUE(std::ranges::any_of(x.node(partly).args, [&](XId f) { return x.node(f).op == XOp::quotient; }))
        << x.text(partly);
  }
  for (const XId s : {x.add(x.pi(), one), size("n + 1")}) { // its power −1 as its reciprocal: one reader of s ≠ 0
    EXPECT_EQ(x.mul(s, x.pow(s, num(-1))), one) << x.text(s);
  }
  const XId maybeZero = size("n - 3");
  EXPECT_EQ(x.is_zero(maybeZero), Truth::unknown);
  EXPECT_NE(x.mul(maybeZero, x.quotient(one, maybeZero)), one);
  EXPECT_NE(x.quotient(maybeZero, maybeZero), one);
}

} // namespace
} // namespace marble::math
