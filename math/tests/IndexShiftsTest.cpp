// An index value's powers keep their exponents decided >= 0 however the value was made:
// a substitution into the domain is its value, a product of index values has no broken invariant, and the terms
// that keep a fraction are decided once, not at every sum.

#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Context.h"
#include "marble/math/Decide.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using testing::domain_of;
using testing::read;
using testing::value_or_fail;
using testing::work_in;

SymbolId symbol(Context &ctx, const char *name) {
  const std::optional<SymbolId> s = ctx.as_symbol(read(ctx, name));
  EXPECT_TRUE(s.has_value()) << name;
  return s.value_or(SymbolId(0));
}

// k (k + 1) / 2 * 2^(k^2 - 3k + 2): the value both tests build, at k.
Rational truth(std::int64_t k) {
  return Rational(Integer(k * (k + 1) / 2) * power2(static_cast<std::uint64_t>((k * k) - (3 * k) + 2)));
}

// n (n + 1) / 2 * 2^(n^2 - 3n + 2) at n := n + m - 1 must keep its exponents
// decided >= 0, the coefficients keeping what is left (m^2 / 4 * 2^(... + 7)); its text reads back as its value,
// or is refused as undecided, never as another.
TEST(IndexShifts, ASubstitutionIntoTheDomainIsItsValue) {
  Context ctx(domain_of("n >= 1, m >= 1"));
  const PolyId h =
      value_or_fail(ctx.mul(read(ctx, "n * (n + 1) / 2", Sort::index), read(ctx, "2^(n^2 - 3*n + 2)", Sort::index)));
  const SymbolId n = symbol(ctx, "n");
  const SymbolId m = symbol(ctx, "m");
  const std::array map = {std::pair(n, read(ctx, "n + m - 1", Sort::index))};
  const PolyId s = value_or_fail(ctx.substitute(h, map));
  EXPECT_EQ(ctx.sort(s), Sort::index);
  const std::expected<PolyId, Error> again = ctx.parse(ctx.text(s), Sort::index);
  EXPECT_TRUE(again.has_value() || again.error().code == ErrorCode::domain) << again.error().message;
  for (std::int64_t a = 1; a <= 5; ++a) {
    for (std::int64_t b = 1; b <= 5; ++b) {
      Assignment at;
      at.set(n, Integer(a));
      at.set(m, Integer(b));
      EXPECT_EQ(value_or_fail(ctx.evaluate(s, at)), truth(a + b - 1)) << a << ", " << b;
      if (again.has_value()) {
        EXPECT_EQ(value_or_fail(ctx.evaluate(*again, at)), truth(a + b - 1)) << a << ", " << b;
      }
    }
  }
  EXPECT_FALSE(ctx.internal_error().has_value());
}

// A product's merged power 2^(n^2 + m - 3n + 1), its exponent >= 0 as a sum of two but not decided, with the
// coefficient's 1/2 must not break the invariant. It keeps its exponent.
TEST(IndexShifts, AProductOfIndexValuesHasNoBrokenInvariant) {
  Context ctx(domain_of("n >= 1, m >= 1"));
  const PolyId h =
      value_or_fail(ctx.mul(read(ctx, "n * (n + 1) / 2", Sort::index), read(ctx, "2^(n^2 - 3*n + 2)", Sort::index)));
  const SymbolId n = symbol(ctx, "n");
  const SymbolId m = symbol(ctx, "m");
  for (const char *other : {"m - 1", "n*m - n - m + 1", "m^2 - m", "n^2 - 3*n + 2"}) {
    const PolyId y = read(ctx, std::format("2^({})", other), Sort::index);
    const PolyId p = value_or_fail(ctx.mul(h, y));
    EXPECT_EQ(ctx.sort(p), Sort::index) << other;
    for (std::int64_t a = 1; a <= 4; ++a) {
      for (std::int64_t b = 1; b <= 4; ++b) {
        Assignment at;
        at.set(n, Integer(a));
        at.set(m, Integer(b));
        EXPECT_EQ(value_or_fail(ctx.evaluate(p, at)), truth(a) * value_or_fail(ctx.evaluate(y, at)))
            << other << " at " << a << ", " << b;
      }
    }
  }
  EXPECT_FALSE(ctx.internal_error().has_value());
}

// C(n, T) * 2^n on n >= 0 keeps its 1/T! (n - 1 >= 0 is not decided): a sum must not ask the decider again for every
// such term. The shifts' decisions are
// memoized: an add costs about what an integer coefficient's does.
TEST(IndexShifts, KeptFractionsAreDecidedOnce) {
  for (const int t : {10, 40, 70}) {
    std::string product = "1";
    Integer factorial(1);
    for (int k = 0; k < t; ++k) {
      product += std::format(" * (n - {})", k);
      factorial *= Integer(k + 1);
    }
    const auto adds = [&](const std::string &text) {
      Context ctx(domain_of("n >= 0"));
      PolyId x = read(ctx, text, Sort::index);
      return work_in(ctx, [&] {
        for (int k = 1; k <= 20; ++k) {
          x = value_or_fail(ctx.add(x, read(ctx, std::format("2^(n + {})", 1000 * k), Sort::index)));
        }
      });
    };
    const std::uint64_t kept = adds(std::format("{} / {} * 2^n", product, factorial.text()));
    const std::uint64_t integers = adds(std::format("{} * 2^n", product));
    EXPECT_LT(kept, 2 * integers) << t;
  }
}

// A parameter's power d^(L - 1), its exponent -1 at L = 0, takes no shift (2^(n - 1) on n >= 1 is an
// integer, its coefficient's 1/2 taken in): the coefficient is never divided by the base's prime, unset for a
// parameter, nor by 0 (a FLINT abort from `[i == j] / (1.0 * d) ^ (L - 1)`). Its base has no valuation: it
// is an integer only where its exponent is decided >= 0 as it stands, d^L on L >= 0 or d^(L - 1) on L >= 1.
TEST(IndexShifts, AParametersPowerTakesNoShift) {
  for (const auto &[domain, extent, integer] :
       {std::tuple("d >= 2, L >= 0", "d^(L - 1)", false), std::tuple("d >= 2, L >= 0", "3 * d^(L - 1)", false),
        std::tuple("d >= 2, L >= 0", "d^(2*L - 1)", false), std::tuple("d >= 2, L >= 1", "d^(L - 1)", true),
        std::tuple("d >= 2, L >= 0", "d^L", true)}) {
    Context ctx(domain_of(domain));
    const PolyId e = read(ctx, extent);
    const Scope scope({{.name = "i", .extents = {e}}});
    const std::expected<Sign, Error> below = sign(ctx, read(ctx, std::format("{} - 1 - $i", extent)), scope);
    if (integer) {
      EXPECT_EQ(value_or_fail(below).kind, SignKind::nonneg) << domain << ": " << extent;
    } else { // refused as undecided: no integer by its form
      EXPECT_FALSE(below.has_value()) << domain << ": " << extent;
    }
    EXPECT_FALSE(ctx.internal_error().has_value()) << extent;
  }
}

} // namespace
} // namespace marble::math
