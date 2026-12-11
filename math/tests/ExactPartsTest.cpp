// A complex value's parts (ExactExpr.h: cos, sin, parts) and the nearest double of a real value built
// from them (nearest: a loader's |z| and arg z, as a file writes them), refused where a sign it needs is not decided.

#include <array>
#include <complex>
#include <numbers>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

class ExactPartsTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  Rational r(std::int64_t p, std::int64_t d) { return *Rational::fraction(Integer(p), Integer(d)); }
  XId q(std::int64_t p, std::int64_t d) { return x.number(r(p, d)); }
  XId piTimes(std::int64_t p, std::int64_t r) { return x.mul(q(p, r), x.pi()); }
  // The value has its nearest double (what a file writes for an angle), and it is the value's.
  void expectNearest(XId value) {
    const std::optional<double> d = x.nearest(value);
    ASSERT_TRUE(d.has_value()) << x.text(value);
    EXPECT_LE(std::abs(*d - x.approx(value).real()), std::abs(*d) * 1e-15) << x.text(value);
  }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

TEST_F(ExactPartsTest, CosAndSinAtRationalMultiplesOfPi) {
  EXPECT_EQ(x.cos(n(0)), n(1));
  EXPECT_EQ(x.cos(x.pi()), n(-1));
  EXPECT_EQ(x.cos(piTimes(1, 2)), n(0));
  EXPECT_EQ(x.cos(piTimes(1, 3)), q(1, 2));
  EXPECT_EQ(x.cos(piTimes(2, 3)), q(-1, 2));
  EXPECT_EQ(x.cos(piTimes(-1, 3)), q(1, 2));
  EXPECT_EQ(x.cos(piTimes(1, 4)), x.mul(q(1, 2), x.sqrt(n(2))));
  EXPECT_EQ(x.cos(piTimes(5, 6)), x.neg(x.mul(q(1, 2), x.sqrt(n(3)))));
  EXPECT_EQ(x.cos(piTimes(7, 3)), q(1, 2)); // mod 2π
  EXPECT_EQ(x.sin(piTimes(1, 6)), q(1, 2));
  EXPECT_EQ(x.sin(piTimes(3, 2)), n(-1));
  EXPECT_EQ(x.sin(piTimes(1, 4)), x.mul(q(1, 2), x.sqrt(n(2))));
  // elsewhere one form, ±cos(tπ) with t in [0, 1/2]: sin(8π/5) = −cos(π/10), so the parts of conjugate roots cancel
  EXPECT_EQ(x.sin(piTimes(8, 5)), x.neg(x.cos(piTimes(1, 10))));
  EXPECT_EQ(x.sin(piTimes(2, 5)), x.cos(piTimes(1, 10)));
  EXPECT_EQ(x.cos(piTimes(7, 5)), x.neg(x.cos(piTimes(2, 5))));
  EXPECT_EQ(x.cos(piTimes(-12, 5)), x.cos(piTimes(2, 5)));
  EXPECT_EQ(x.cos(piTimes(3, 5)), x.neg(x.cos(piTimes(2, 5))));
  // elsewhere by parity: cos(−4) = cos 4, sin(−√2) = −sin √2, so e^(4i) + e^(−4i) is real by its parts
  EXPECT_EQ(x.cos(n(-4)), x.cos(n(4)));
  EXPECT_EQ(x.sin(x.neg(x.sqrt(n(2)))), x.neg(x.sin(x.sqrt(n(2)))));
  EXPECT_EQ(x.cos(x.mul(n(-3), x.sqrt(n(5)))), x.cos(x.mul(n(3), x.sqrt(n(5)))));
  const XId pair = x.add(x.exp(x.mul(n(4), x.imag())), x.exp(x.mul(n(-4), x.imag())));
  EXPECT_TRUE(x.nearest(x.arg(pair)).has_value());
  EXPECT_EQ(x.parts(pair).value_or(std::pair(n(1), n(1))).second, n(0));
  for (const auto &[p, r] : std::vector<std::pair<std::int64_t, std::int64_t>>{
           {1, 5}, {2, 7}, {3, 8}, {-9, 7}, {13, 5}, {7, 9}, {-1, 10}, {41, 12}}) {
    EXPECT_NEAR(x.approx(x.cos(piTimes(p, r))).real(), std::cos(M_PI * double(p) / double(r)), 1e-12);
    EXPECT_NEAR(x.approx(x.sin(piTimes(p, r))).real(), std::sin(M_PI * double(p) / double(r)), 1e-12);
  }
}

TEST_F(ExactPartsTest, RootsAndProductsHaveTheirParts) {
  const auto partsOf = [&](XId z) {
    const std::optional<std::pair<XId, XId>> p = x.parts(z);
    EXPECT_TRUE(p.has_value());
    return p.value_or(std::pair(n(0), n(0)));
  };
  EXPECT_EQ(partsOf(x.imag()), std::pair(n(0), n(1)));
  EXPECT_EQ(partsOf(x.root(r(1, 2))), std::pair(n(-1), n(0)));
  const auto [re, im] = partsOf(x.root(r(1, 8)));
  EXPECT_EQ(x.equals(re, x.mul(q(1, 2), x.sqrt(n(2)))), Truth::yes);
  EXPECT_EQ(x.equals(im, x.mul(q(1, 2), x.sqrt(n(2)))), Truth::yes);
  // (1 + 2i)·e^(2πi/3), conj, a quotient, exp, log: their parts' values are the value's
  const XId z = x.mul(x.add(n(1), x.mul(n(2), x.imag())), x.root(r(1, 3)));
  for (const XId v : {z, x.conj(z), x.quotient(n(3), z), x.exp(z), x.log(z), x.pow(z, n(5)), x.pow(z, n(-2))}) {
    const auto [r, i] = partsOf(v);
    EXPECT_LT(std::abs(std::complex<double>(x.approx(r).real(), x.approx(i).real()) - x.approx(v)), 1e-9) << x.text(v);
  }
}

TEST_F(ExactPartsTest, ModuliAndArgumentsHaveTheirNearestDoubles) {
  const XId z = x.mul(x.add(n(1), x.mul(n(2), x.imag())), x.root(r(1, 3)));
  expectNearest(x.abs(z));
  expectNearest(x.arg(z));
  expectNearest(x.arg(x.conj(z)));                    // im < 0: −arccos
  expectNearest(x.arg(n(-3)));                        // π
  expectNearest(x.abs(x.add(n(-5), x.mul(n(0), z)))); // a real value: |re| by its sign
  EXPECT_EQ(x.nearest(x.arg(n(-3))), std::numbers::pi);
  const XId w = x.add(z, x.conj(z)); // 2 re z, in a complex form
  EXPECT_EQ(x.nearest(w), x.nearest(x.mul(n(2), x.parts(z).value_or(std::pair(n(0), n(0))).first)));
  // a loader's angles: 2·arccos(|v| / A) and the phase arg v
  const XId a = x.mul(n(3), x.sqrt(n(2)));
  expectNearest(x.mul(n(2), x.acos(x.quotient(x.abs(z), a))));
  expectNearest(x.arg(x.mul(x.root(r(2, 5)), x.add(n(2), x.imag()))));
}

// max of decided items; a complex form of a real value; a value that is not real has none.
TEST_F(ExactPartsTest, MaximaAndComplexFormsOfRealValuesHaveTheirNearestDoubles) {
  expectNearest(x.max(x.sqrt(n(2)), q(3, 2)));
  expectNearest(x.mul(n(2), x.acos(x.quotient(n(1), x.max(std::vector<XId>{x.sqrt(n(3)), n(1), q(5, 3)})))));
  EXPECT_EQ(x.nearest(x.max(x.sqrt(n(2)), q(3, 2))), 1.5);
  const XId one = x.add(x.root(r(1, 6)), x.root(r(5, 6))); // e^(πi/3) + e^(5πi/3)
  EXPECT_EQ(x.nearest(one), 1.0);
  expectNearest(x.mul(x.pi(), x.add(x.root(r(1, 5)), x.root(r(4, 5))))); // π·2cos(2π/5)
  EXPECT_FALSE(x.nearest(x.root(r(1, 5))).has_value());                  // not real
}

// A sign or an order a value needs and no enclosure decides: refused, never guessed. 1 + ω + ω² is 0 by its parts,
// its argument 0; cos(2π/7) + cos(4π/7) + cos(6π/7) + 1/2 is 0 by an identity no rule knows, its sign not decided.
TEST_F(ExactPartsTest, AnUndecidedSignIsRefused) {
  const XId omega = x.root(r(1, 3));
  const XId cyclotomic = x.add(std::vector<XId>{n(1), omega, x.mul(omega, omega)});
  EXPECT_EQ(x.is_zero(cyclotomic), Truth::yes);
  EXPECT_EQ(x.is_zero(x.add(std::vector<XId>{x.root(r(1, 6)), x.root(r(5, 6)), n(-1)})), Truth::yes);
  EXPECT_EQ(x.is_zero(x.add(x.root(r(1, 6)), x.root(r(1, 3)))), Truth::no);
  EXPECT_EQ(x.equals(x.add(x.root(r(2, 3)), x.root(r(1, 3))), n(-1)), Truth::yes);
  EXPECT_EQ(x.nearest(x.arg(cyclotomic)), 0.0);
  const XId gauss = x.add(std::vector<XId>{x.cos(piTimes(2, 7)), x.cos(piTimes(4, 7)), x.cos(piTimes(6, 7)), q(1, 2)});
  ASSERT_EQ(x.is_zero(gauss), Truth::unknown);
  // arg of a value no form tells from 0: its ball is the whole circle, so no nearest double
  EXPECT_FALSE(x.nearest(x.arg(x.mul(x.imag(), gauss))).has_value());
  // where the ball is within one double's rounding interval its nearest double needs no sign: 0 or 1 exactly, or
  // nothing where the ball's ends still round apart; never a guess
  for (const XId v : {x.arg(x.add(n(1), x.mul(x.imag(), gauss))), x.abs(gauss)}) {
    const std::optional<double> d = x.nearest(v);
    EXPECT_TRUE(!d.has_value() || *d == 0.0) << x.text(v);
  }
  const std::optional<double> top = x.nearest(x.max(n(1), x.add(n(1), gauss))); // an order not decided
  EXPECT_TRUE(!top.has_value() || *top == 1.0);
  EXPECT_EQ(x.nearest(x.abs(x.add(n(1), x.mul(x.imag(), gauss)))), 1.0); // √(1 + g²)
}

// arg on the negative reals: −(1/6)·conj(e^(3i/4))·e^(3i/4) is −1/6, whose ball straddles the cut (its imaginary part
// ±ε), so its enclosure must not be (−π, π] whole with value 0 (the sign of a phase gate). π, decided exactly.
TEST_F(ExactPartsTest, AnArgumentOnTheNegativeRealsIsPi) {
  const XId e = x.exp(x.mul(x.imag(), q(3, 4)));
  const XId z = x.mul(std::vector<XId>{q(-1, 6), x.conj(e), e});
  EXPECT_NEAR(x.approx(x.arg(z)).real(), std::numbers::pi, 1e-12);
  EXPECT_NEAR(x.approx(x.arg(x.mul(q(1, 6), x.mul(x.conj(e), e)))).real(), 0.0, 1e-12);
  EXPECT_NEAR(std::abs(x.approx(x.arg(x.add(q(-1, 6), x.mul(x.imag(), q(1, 1000)))))), std::numbers::pi, 1e-2);
}

// The square root of a value 0 by its form whose sign no ball decides, (√2 + √3)² − 5 − 2√6: its parts, its real form,
// is_zero and nearest must each settle it and never recurse on it (e.g. `sqrt((sqrt(2) + sqrt(3))^2 - 5 - 2 * sqrt(6))
// + [i == j]`). It is 0, its parts 0 and 0; less agrees with is_zero; and with eleven radicals each answer comes at
// once.
TEST_F(ExactPartsTest, TheRootOfAZeroByItsFormIsZero) {
  for (const int radicals : {2, 11}) {
    std::vector<XId> roots;
    XId cross = n(0);
    XId squares = n(0);
    for (int k = 0; k < radicals; ++k) {
      const std::int64_t p = std::array{2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31}[k];
      for (const XId r : roots) {
        cross = x.add(cross, x.mul(r, x.sqrt(n(p))));
      }
      roots.push_back(x.sqrt(n(p)));
      squares = x.add(squares, n(p));
    }
    const XId v = x.sub(x.sub(x.pow(x.add(roots), n(2)), squares), x.mul(n(2), cross));
    EXPECT_EQ(x.is_zero(v), Truth::yes) << radicals;
    EXPECT_EQ(x.less(v, n(0)), Truth::no) << radicals;
    EXPECT_EQ(x.less(n(0), v), Truth::no) << radicals;
    const XId root = x.sqrt(v);
    EXPECT_EQ(x.is_zero(root), Truth::yes) << radicals;
    const std::optional<std::pair<XId, XId>> p = x.parts(root);
    ASSERT_TRUE(p.has_value()) << radicals;
    EXPECT_EQ(x.is_zero(p->first), Truth::yes) << radicals;
    EXPECT_EQ(x.is_zero(p->second), Truth::yes) << radicals;
    EXPECT_EQ(x.nearest(root), std::optional(0.0)) << radicals;
    EXPECT_TRUE(x.real_form(root).has_value()) << radicals;
  }
}

} // namespace
} // namespace marble::math
