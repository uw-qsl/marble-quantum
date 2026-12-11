// An integer's largest perfect power (detail::perfect_power, PerfectPower.cpp): its exponent and root by hand, every
// integer to 20,000 against the exact roots, and its work near-linear in the bits, where FLINT's test is quadratic.

#include <cstdint>
#include <limits>
#include <vector>

#include <flint/fmpz.h>
#include <gtest/gtest.h>

#include "ExactNumbers.h"
#include "marble/math/Integer.h"

namespace marble::math {
namespace {

// The largest perfect power of every integer from 2 to 20,000, by hand's method: the largest e with an exact e-th root
TEST(PerfectPower, EveryIntegerToTwentyThousandHasItsLargestExponent) {
  for (std::int64_t f = 2; f <= 20000; ++f) {
    std::uint64_t want = 1;
    for (std::uint64_t e = Integer(f).bits(); e >= 2; --e) {
      if (exact_root(Integer(f), Integer(static_cast<std::int64_t>(e))).has_value()) {
        want = e;
        break;
      }
    }
    const detail::PerfectPower got = detail::perfect_power(Integer(f));
    ASSERT_EQ(got.exponent, want) << f;
    Integer back(1);
    for (std::uint64_t i = 0; i < got.exponent; ++i) {
      back *= got.root;
    }
    ASSERT_EQ(back, Integer(f)) << f;
  }
}

Integer power_of(const Integer &r, std::uint64_t e) {
  Integer out(1);
  fmpz_pow_ui(out.raw(), r.raw(), e);
  return out;
}

// By hand: an even f = 2^v·u is a d-th power for d | v with u one (2^4·3^6 = 108^2, 2^3·3^6 = 18^3, 2^5·3^10 = 18^5);
// an odd one's exponent is its primes' product, found by its 2-adic roots (3^65537, 65537 prime; (3^1009 + 2)^17; (2^61
// − 1)^1009); and a number past FLINT's quadratic test at once (3^(2^16) + 2 is no power).
TEST(PerfectPower, ItsExponentAndRootByHand) {
  struct Case {
    Integer f;
    Integer root;
    std::uint64_t exponent;
  };
  const Integer mersenne = power2(61) - Integer(1);
  const Integer shifted = power_of(Integer(3), 1009) + Integer(2);
  const std::vector<Case> cases = {
      {.f = power2(60), .root = Integer(2), .exponent = 60},
      {.f = Integer(46656), .root = Integer(6), .exponent = 6}, // 6^6
      {.f = Integer(11664), .root = Integer(108), .exponent = 2},
      {.f = Integer(5832), .root = Integer(18), .exponent = 3},
      {.f = power_of(Integer(18), 5), .root = Integer(18), .exponent = 5},
      {.f = power2(60) * Integer(3), .root = power2(60) * Integer(3), .exponent = 1},
      {.f = power_of(Integer(3), 65536), .root = Integer(3), .exponent = 65536},
      {.f = power_of(Integer(3), 65536) + Integer(2), .root = power_of(Integer(3), 65536) + Integer(2), .exponent = 1},
      {.f = power_of(Integer(3), 65537), .root = Integer(3), .exponent = 65537},
      {.f = power_of(shifted, 17), .root = shifted, .exponent = 17},
      {.f = power_of(mersenne, 1009), .root = mersenne, .exponent = 1009},
      {.f = power_of(Integer(12), 210), .root = Integer(12), .exponent = 210}, // 2^420·3^210: 210 | 420
  };
  for (const Case &c : cases) {
    const detail::PerfectPower got = detail::perfect_power(c.f);
    EXPECT_EQ(got.exponent, c.exponent) << c.f.bits();
    EXPECT_EQ(got.root, c.root) << c.f.bits();
  }
}

// Its work, counted as it goes, near-linear in the bits: four times the bits take at most about four times the
// operations (a quadratic test, FLINT's, sixteen), a power or not
TEST(PerfectPower, ItsWorkIsNearLinearInTheBits) {
  for (const std::int64_t shift : {0, 2}) {
    const auto ops = [&](std::uint64_t e) {
      const std::optional<std::uint64_t> work = detail::perfect_power(power_of(Integer(3), e) + Integer(shift))
                                                    .ops.atMost(std::numeric_limits<std::uint64_t>::max());
      EXPECT_TRUE(work.has_value()); // the work of numbers in memory, far below 2^64
      return static_cast<double>(work.value_or(std::numeric_limits<std::uint64_t>::max()));
    };
    EXPECT_LE(ops(1U << 18U) / ops(1U << 16U), 6.0) << shift;
  }
}

} // namespace
} // namespace marble::math
