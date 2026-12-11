// An equality whose difference is a constant and a multiple of a divisor: [(x + c) mod N = x] on Range N is 0 exactly
// where no size the domain allows divides c, a fact about N that range analysis cannot see (the difference
// N ((x + c) div N) - c ranges over 0). Each bracket's canonical form against plain integer arithmetic over every size
// of a window that holds every divisor of the shifts tried.

#include <cstdint>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Canonical.h"
#include "marble/math/Formula.h"
#include "marble/math/Scope.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

// The oracle's a mod m, the denotation's: in [0, m) for m >= 1.
std::int64_t floor_mod(std::int64_t a, std::int64_t m) {
  const std::int64_t r = a % m;
  return r < 0 ? r + m : r;
}

// x + c as the reader takes it: no negative literal.
std::string shifted(std::string_view x, std::int64_t c) {
  return c < 0 ? std::format("({} - {})", x, -c) : std::format("({} + {})", x, c);
}

// How often [(x + a) mod N = (x + b) mod N] is 1 and how often 0, over x in Range N for the sizes N given.
struct Counts {
  std::uint64_t equal = 0;
  std::uint64_t apart = 0;
};
template <class Sizes> Counts counted(std::int64_t a, std::int64_t b, const Sizes &sizes) {
  Counts out;
  for (const std::int64_t size : sizes) {
    for (std::int64_t x = 0; x < size; ++x) {
      ++(floor_mod(x + a, size) == floor_mod(x + b, size) ? out.equal : out.apart);
    }
  }
  return out;
}

std::vector<std::int64_t> sizes_from(std::int64_t least, std::int64_t count) {
  std::vector<std::int64_t> out;
  for (std::int64_t size = least; size < least + count; ++size) {
    out.push_back(size);
  }
  return out;
}

std::vector<std::int64_t> powers_from(std::int64_t base, std::int64_t least, std::int64_t count) {
  std::vector<std::int64_t> out;
  std::int64_t power = 1;
  for (std::int64_t exponent = 0; exponent < least + count; ++exponent, power *= base) {
    if (exponent >= least) {
      out.push_back(power);
    }
  }
  return out;
}

// The bracket's canonical form under x and y in Range `extent`, on `domain`.
std::string form(const std::string &domain, const std::string &extent, const std::string &bracket) {
  Context ctx(testing::domain_of(domain));
  Formulas formulas;
  const PolyId size = testing::read(ctx, extent);
  const Scope scope({{.name = "x", .extents = {size}}, {.name = "y", .extents = {size}}});
  const ExprId e = value_or_fail(parse_formula(formulas, bracket));
  return ctx.text(value_or_fail(canonical(ctx, formulas, e, scope)));
}

// The form is 0 exactly where the bracket is 0 at every point of every size, and never 0 or 1 against the oracle.
void expect_as_counted(const std::string &text, const std::string &got, const Counts &counts) {
  EXPECT_EQ(got == "0", counts.equal == 0) << text << " is " << got << "; equal at " << counts.equal << " points";
  EXPECT_TRUE(got != "1" || counts.apart == 0) << text << " is 1; apart at " << counts.apart << " points";
}

TEST(ModularBrackets, AValueAndItsShiftAreApartExactlyWhereNoSizeDividesTheShift) {
  for (const std::int64_t least : {1, 2, 3, 4, 7}) {
    for (std::int64_t c = -9; c <= 9; ++c) {
      const std::string text = std::format("[{} mod N == $x]", shifted("$x", c));
      const Counts counts = counted(c, 0, sizes_from(least, 40)); // every divisor of c from `least` on is a size here
      const std::string domain = std::format("N >= {}", least);
      expect_as_counted(std::format("{}: {}", domain, text), form(domain, "N", text), counts);
      const std::string mirrored = std::format("[$x == {} mod N]", shifted("$x", c));
      expect_as_counted(std::format("{}: {}", domain, mirrored), form(domain, "N", mirrored), counts);
    }
  }
}

TEST(ModularBrackets, TwoShiftsOfAValueAreApartExactlyWhereNoSizeDividesTheirDifference) {
  for (const std::int64_t least : {1, 2, 3, 5, 9}) {
    for (const std::int64_t a : {-4, -1, 0, 1, 3}) {
      for (const std::int64_t b : {-3, -1, 0, 2, 4}) {
        const std::string text = std::format("[{} mod N == {} mod N]", shifted("$x", a), shifted("$x", b));
        const std::string domain = std::format("N >= {}", least);
        expect_as_counted(std::format("{}: {}", domain, text), form(domain, "N", text),
                          counted(a, b, sizes_from(least, 40)));
      }
    }
  }
}

// A power of a prime divides c only up to the prime's exponent in c: 2^n never divides 3, 6 only at n = 1, 8 up to
// n = 3, whatever their sizes.
TEST(ModularBrackets, AShiftModuloAPrimesPowerIsApartExactlyWhereThePowerHoldsThePrimeMoreOftenThanTheShift) {
  for (const std::int64_t base : {2, 3}) {
    for (const std::int64_t least : {0, 1, 2, 3, 4}) {
      for (std::int64_t c = -9; c <= 9; ++c) {
        const std::string extent = std::format("{}^n", base);
        const std::string text = std::format("[{} mod {} == $x]", shifted("$x", c), extent);
        const std::string domain = std::format("n >= {}", least);
        expect_as_counted(std::format("{}: {}", domain, text), form(domain, extent, text),
                          counted(c, 0, powers_from(base, least, 6)));
      }
    }
  }
}

// The divisor may be a number (the terms' common coefficient) or any symbol the terms share; a difference with no
// constant, or whose constant the divisor may divide, stays a bracket.
TEST(ModularBrackets, ADifferenceThatIsNoMultipleOfItsTermsDivisorIsNotZero) {
  EXPECT_EQ(form("N >= 1", "N", "[2 * $x + 1 == 2 * $y]"), "0");
  EXPECT_EQ(form("N >= 1", "N", "[4 * $x + 2 == 4 * $y]"), "0");
  EXPECT_NE(form("N >= 1", "N", "[4 * $x + 4 == 4 * $y]"), "0");
  EXPECT_EQ(form("N >= 2", "N", "[N * $x + 1 == N * $y]"), "0");
  EXPECT_NE(form("N >= 1", "N", "[N * $x + 1 == N * $y]"), "0"); // N = 1, x + 1 = y
  EXPECT_EQ(form("N >= 4", "N", "[N * $x + 3 == N * $y * $y]"), "0");
  EXPECT_NE(form("N >= 3", "N", "[N * $x + 3 == N * $y * $y]"), "0"); // N = 3, x + 1 = y^2
  EXPECT_NE(form("N >= 2", "N", "[N * $x == N * $y]"), "0");
  EXPECT_NE(form("N >= 2", "N", "[N * $x + 1 == $y]"), "0"); // y shares no divisor
}

} // namespace
} // namespace marble::math
