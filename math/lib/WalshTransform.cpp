// The fast Walsh–Hadamard transform on a flat array (WalshTransform.h): level h pairs j with j + h in each block of 2h,
// (a, b) becoming (a + b, a − b), for h = 1, 2, …, n/2.

#include "marble/math/WalshTransform.h"

#include <bit>

#include <flint/arb.h>
#include <flint/fmpz.h>

#include "Cost.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/Context.h"

namespace marble::math {

SaturatingCount walsh_transform_ops(std::uint64_t values, std::uint64_t bits) {
  return SaturatingCount(values) * (std::bit_width(values) + 1) * detail::limbs(bits);
}

bool walsh_transform(std::span<Integer> values, const Context &ctx) {
  const std::uint64_t n = values.size();
  if (!std::has_single_bit(n)) {
    return false;
  }
  Integer sum;
  for (std::uint64_t h = 1; h < n; h *= 2) {
    for (std::uint64_t block = 0; block < n; block += 2 * h) {
      for (std::uint64_t j = block; j < block + h; ++j) {
        if (!check_for_compilation_stop(ctx)) {
          return false;
        }
        fmpz_add(sum.raw(), values[j].raw(), values[j + h].raw());
        fmpz_sub(values[j + h].raw(), values[j].raw(), values[j + h].raw());
        fmpz_swap(values[j].raw(), sum.raw());
      }
    }
  }
  return true;
}

std::optional<std::vector<RealBall>> walsh_transform_divided_by_n(std::vector<RealBall> values, long bits,
                                                                  const Context &ctx) {
  const std::uint64_t n = values.size();
  if (!std::has_single_bit(n)) {
    return std::nullopt;
  }
  RealBall sum;
  for (std::uint64_t h = 1; h < n; h *= 2) {
    for (std::uint64_t block = 0; block < n; block += 2 * h) {
      for (std::uint64_t j = block; j < block + h; ++j) {
        if (!check_for_compilation_stop(ctx)) {
          return std::nullopt;
        }
        arb_add(sum.raw(), values[j].raw(), values[j + h].raw(), bits);
        arb_sub(values[j + h].raw(), values[j].raw(), values[j + h].raw(), bits);
        arb_swap(values[j].raw(), sum.raw());
      }
    }
  }
  const auto levels = static_cast<slong>(std::countr_zero(n)); // n = 2^levels: the division is exact
  for (RealBall &b : values) {
    if (!check_for_compilation_stop(ctx)) {
      return std::nullopt;
    }
    arb_mul_2exp_si(b.raw(), b.raw(), -levels);
  }
  return values;
}

} // namespace marble::math
