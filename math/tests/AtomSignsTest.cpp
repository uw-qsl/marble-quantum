// The signs of products that step 5b reads (AtomSigns.cpp): sound for values that may not be real, linear in a
// product's atoms whatever its other factors, and blind to no factor that the scope makes 0.

#include <array>
#include <bit>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Decide.h"

namespace marble::math {
namespace {

using testing::domain_of;
using testing::growth;
using testing::kCubic;
using testing::kQuadratic;
using testing::read;
using testing::value_or_fail;

// An even power is at least 0 only for an integer: a scalar atom may not be real (im()^2 is not nonneg).
TEST(AtomSigns, OnlyAnIntegersSquareIsAtLeastZero) {
  Context ctx(domain_of("n >= 0"));
  for (const char *text : {"im()^2", "n * im()^2", "-im()^2 - 1", "sqrt(n - 4)^2", "log(0 - 1)^2", "exp(im() * pi())^2",
                           "conj(im())^2 + n"}) {
    const PolyId p = read(ctx, text, Sort::scalar);
    EXPECT_EQ(value_or_fail(sign(ctx, p)).kind, SignKind::unknown) << text;
    EXPECT_EQ(value_or_fail(nonneg(ctx, p)), Tri::unknown) << text;
  }
  for (const char *text : {"mod(n, 3)^2 * n", "n^2 - 2 * n + 1", "-mod(n, 3)^2 * n - 1"}) {
    EXPECT_NE(value_or_fail(sign(ctx, read(ctx, text))).kind, SignKind::unknown) << text;
  }
}

// A product of atoms with a factor of no sign is signed by steps 1 to 5, not proved through its atoms, whose
// coefficients are its sub-products, each subset proved once. Its cost is quadratic in the atoms: each of k candidates
// has a coefficient of k - 1 of them.
TEST(AtomSigns, AProductWithAnUnsignedFactorIsQuadraticInItsAtoms) {
  const auto product = [](std::string_view floor, std::uint64_t k) {
    std::string out = std::format("{}(n, 2)", floor);
    for (std::uint64_t i = 3; i <= k + 1; ++i) {
      out += std::format(" * {}(n, {})", floor, i);
    }
    return out;
  };
  const auto unsigned_factor = [&](Context &ctx, std::uint64_t k) {
    EXPECT_TRUE(sign(ctx, read(ctx, product("mod", k) + " * (n - 5)")).has_value());
  };
  const auto two = [&](Context &ctx, std::uint64_t k) {
    EXPECT_TRUE(sign(ctx, read(ctx, product("mod", k) + " - " + product("div", k))).has_value());
  };
  EXPECT_LT(growth(unsigned_factor, 32, domain_of("n >= 0")), kQuadratic);
  EXPECT_LT(growth(two, 32, domain_of("n >= 0")), kQuadratic);
}

// A term with a factor 0 is 0, whatever its other factors, and a factor the scope makes 0 is proved so:
// with $i in Range 1, -mod(n, $i + 1) is decided, and a factor of no sign does not hide a later one that is 0, beside a
// factor with no sign too, its end $i read in the scope.
TEST(AtomSigns, AFactorTheScopeMakesZeroZeroesItsTerm) {
  Context ctx(domain_of("n >= 1"));
  declare_table(ctx, Table{.name = "u",
                           .shape = {ctx.constant(Rational(2))},
                           .entries = {ctx.constant(Rational(-1)), ctx.constant(Rational(1))}})
      .value();
  const Scope one({{.name = "i", .extents = {read(ctx, "1")}}, {.name = "j", .extents = {read(ctx, "2")}}});
  for (const char *text :
       {"-mod(1, $i + 1)", "-mod($j, $i + 1)", "-mod(n, $i + 1)", "-and($i, 1) * n", "-3 * lookup[u]($j) * $i",
        "3 * n - 3 * lookup[u]($j) * mod(n, $i + 1)", "-mod(n, $i + 1) * (n - 5)", "mod($j, $i + 1) * (n - 5)"}) {
    EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, text), one)).kind, SignKind::nonneg) << text;
  }
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "(n - 5) * mod(n, $i + 1) - 1"), one)).kind, SignKind::neg);
}

// e_(k-1) of k mods: every product of all the mods but one, a sum whose coefficients are sums again, one per subset.
std::string all_but_one(int mods) {
  std::string e;
  for (int skip = 0; skip < mods; ++skip) {
    std::string term;
    for (int i = 0; i < mods; ++i) {
      if (i != skip) {
        term += std::format("{}mod(n, {})", term.empty() ? "" : " * ", i + 2);
      }
    }
    e += std::format("{}{}", e.empty() ? "" : " + ", term);
  }
  return e;
}

// The coefficients that are sums proved through their atoms are at most the decided polynomial's terms times its
// atoms (Proofs): proved every one, (n - 5) e_(k-1) + 1 over k mods proved every subset of the mods:
// refused at 14. At 16 mods, 2^16 subsets would be past the budget; the cost is below cubic in the mods, the
// polynomial's size their square.
TEST(AtomSigns, ACoefficientsSubsumsAreNotEachProved) {
  Context ctx;
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, std::format("(n - 5) * ({}) + 1", all_but_one(16))))).kind,
            SignKind::mixed);
  const auto mods = [](Context &ctx, std::uint64_t k) {
    EXPECT_TRUE(sign(ctx, read(ctx, std::format("(n - 5) * ({}) + 1", all_but_one(static_cast<int>(k))))).has_value());
  };
  EXPECT_LT(growth(mods, 8), kCubic);
}

// A coefficient that is a sum is proved through its atoms where it needs an atom's end two levels down (in
// 3 B D + 2 D E - B D E + 4 B E, with B, D and E mods of 4, 2 and 6, B E's coefficient 4 - D needs D <= 1; proved one
// level deep only, the sum was unknown). Each as tight as its atoms allow, so its negation is negative and one less
// is not nonneg: the minimal case, and the six cases that exercise it.
TEST(AtomSigns, ASumCoefficientIsProvedThroughTheAtomsItNeeds) {
  const std::array<std::pair<const char *, int>, 8> cases = {{
      {"3 * mod(b, 4) * mod(d, 2) + 2 * mod(d, 2) * mod(e, 6) - mod(b, 4) * mod(d, 2) * mod(e, 6) + 4 * mod(b, 4) * "
       "mod(e, 6)",
       0},
      {"3 * mod(a, 3) * mod(b, 4) - mod(b, 4) + 3 * mod(b, 4) * mod(d, 2) - 5 * mod(a, 3) * mod(c, 5) * mod(d, 2) - 2 "
       "* "
       "mod(a, 3) * mod(c, 5) * mod(b, 4)",
       64},
      {"-3 * mod(d, 2) - 2 * mod(e, 6) * mod(a, 3) - mod(c, 5) * mod(e, 6) * mod(a, 3) + mod(c, 5) * mod(d, 2) * "
       "mod(a, "
       "3) - mod(c, 5) * mod(d, 2)",
       60},
      {"-2 * mod(c, 5) * mod(d, 2) * mod(a, 3) - 2 * mod(c, 5) * mod(e, 6) * mod(d, 2) + 4 * mod(b, 4) * mod(c, 5) * "
       "mod(a, 3) - 5 * mod(b, 4) * mod(e, 6) * mod(a, 3)",
       150},
      {"-mod(d, 2) * mod(e, 6) * mod(b, 4) + 4 * mod(d, 2) * mod(b, 4) * mod(a, 3) - 5 * mod(e, 6) * mod(b, 4) * "
       "mod(a, "
       "3) + 2 * mod(d, 2) * mod(a, 3)",
       150},
      {"-5 * mod(a, 3) * mod(d, 2) + 3 * mod(b, 4) - 3 * mod(a, 3) * mod(e, 6) * mod(b, 4) - 2 * mod(e, 6) * mod(b, 4) "
       "+ "
       "4 * mod(a, 3) * mod(d, 2) * mod(b, 4)",
       111},
      {"3 * mod(a, 3) * mod(d, 2) * mod(c, 5) - 7 * mod(a, 3) * mod(e, 6) * mod(d, 2) + 2 * mod(a, 3) * mod(c, 5) - "
       "mod(d, 2) * mod(c, 5)",
       70},
      {"-3 * mod(e, 6) * mod(b, 4) * mod(d, 2) + 4 * mod(b, 4) * mod(a, 3) - 3 * mod(e, 6) * mod(a, 3) - 3 * mod(b, 4) "
       "* "
       "mod(d, 2) * mod(a, 3) + mod(e, 6) * mod(b, 4) - mod(e, 6) * mod(d, 2) * mod(a, 3)",
       64},
  }};
  Context ctx;
  for (const auto &[text, least] : cases) {
    const std::string e = std::format("{} + {}", text, least);
    EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, e))).kind, SignKind::nonneg) << e;
    EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, std::format("-({}) - 1", e)))).kind, SignKind::neg) << e;
    EXPECT_NE(value_or_fail(sign(ctx, read(ctx, e + " - 1"))).kind, SignKind::nonneg) << e;
  }
}

// A coefficient that is a sum is signed by its terms before it is proved through its atoms: five sums the terms decide
// are unknown to the proof through atoms alone. The five cases with their constants, and the minimal case, each nonneg,
// and its negation less one negative.
TEST(AtomSigns, ASumIsSignedByItsTermsFirst) {
  for (
      const char *text : {
          "mod(d, 2) * mod(b, 4) * mod(a, 3)^2 * mod(c, 5) + mod(d, 2) * mod(b, 4)^2 * mod(c, 5) + mod(a, 3) * "
          "mod(c, 5) - mod(a, 3) + 2",
          "2 * mod(c, 3) * mod(b, 2) * mod(a, 3) + 4 * mod(d, 2) * mod(b, 4) * mod(b, 2) * mod(a, 3)^2 + 4 * mod(d, 2) "
          "* mod(b, 4) * mod(a, 3) - 5 * mod(b, 4) + 3 * mod(d, 2) * mod(b, 4) * mod(b, 2) + 2 * mod(a, 3) - 2 * "
          "mod(b, "
          "4) * mod(a, 3) + mod(d, 2) * mod(b, 4)^2 * mod(c, 3) * mod(b, 2) + 23",
          "4 * mod(a, 2)^2 * mod(d, 2) * mod(b, 2) * mod(a, 3)^2 - mod(a, 3) + 3 * mod(d, 2) - 7 * mod(a, 2) + mod(b, "
          "2) * mod(a, 3)^2 * mod(c, 5) - 3 * mod(a, 2) * mod(a, 3) + 4 * mod(b, 4)^2 * mod(d, 2) * mod(b, 2) + 2 * "
          "mod(a, 2) + 13",
          "6 * mod(a, 2) * mod(b, 4) * mod(a, 3)^2 * mod(c, 5) + 6 * mod(a, 2) * mod(b, 4)^2 * mod(c, 5) + 4 * mod(b, "
          "4) * mod(a, 3) + 6 * mod(a, 3) * mod(c, 5) - 2 * mod(a, 3) + mod(b, 4) * mod(c, 5) + 5",
          "6 * mod(e, 6)^2 * mod(c, 5) * mod(c, 3)^2 * mod(d, 2) + 2 * mod(c, 5) * mod(d, 2) - 2 * mod(a, 2) - 3 * "
          "mod(e, 6) * mod(c, 5) * mod(c, 3) * mod(a, 2) + 2 * mod(e, 6)^2 * mod(d, 2) * mod(a, 2) + 125",
          "6 * mod(a, 3) * mod(b, 4)^2 * mod(d, 2) * mod(b, 2) + 2 * mod(b, 4) * mod(d, 2) * mod(b, 2) + 4 * mod(a, 3) "
          "* mod(d, 2) * mod(b, 2) - 7 * mod(a, 3) * mod(b, 4) + 6 * mod(d, 2)^2 * mod(b, 2) + 6 * mod(a, 3) * mod(b, "
          "4) + 7",
      }) {
    Context ctx;
    EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, text))).kind, SignKind::nonneg) << text;
    EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, std::format("-({}) - 1", text)))).kind, SignKind::neg) << text;
  }
}

// e_(k/2) of k mods: C(k, k/2) terms, each coefficient a sum again. The allowance in atoms bounds its proofs whatever
// its terms (at 14 mods, 3,432 terms, the terms times the atoms would let 48,048 proofs start, and the
// allowance refuses it).
TEST(AtomSigns, AWideSumsProofsAreBoundedByItsAtoms) {
  constexpr std::uint32_t kMods = 14;
  std::string e;
  for (std::uint32_t chosen = 0; chosen < (1U << kMods); ++chosen) {
    if (std::cmp_not_equal(std::popcount(chosen), kMods / 2)) {
      continue;
    }
    std::string term;
    for (std::uint32_t i = 0; i < kMods; ++i) {
      if ((chosen & (1U << i)) != 0) {
        term += std::format("{}mod(n, {})", term.empty() ? "" : " * ", i + 2);
      }
    }
    e += std::format("{}{}", e.empty() ? "" : " + ", term);
  }
  Context ctx;
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, std::format("(n - 5) * ({}) + 1", e)))).kind, SignKind::mixed);
}

} // namespace
} // namespace marble::math
