#pragma once

#include <vector>

#include <limits>
#include <span>

#include "Construct/PhasePolynomialTerms.h"

namespace marble::construct::bit_product_phases {

using math::Integer;

// The arguments (k, w_1..w_k, M, n, then each monomial's exponents and coefficient) read back.
struct Arguments {
  std::vector<Integer> widths; // any size: a register of 2^100 qubits is bounded, not walked
  Integer modulus;
  PhasePolynomial polynomial;
  std::size_t zeroOffsets = 0; // of a product's factors, those that are x itself
  // The widths, where each fits a walk (32 bits).
  [[nodiscard]] std::optional<std::vector<std::uint32_t>> walked() const {
    std::vector<std::uint32_t> out;
    for (const Integer &w : widths) {
      const std::optional<std::uint64_t> v = w.as_natural_at_most(std::numeric_limits<std::uint32_t>::max());
      if (!v) {
        return std::nullopt;
      }
      out.push_back(static_cast<std::uint32_t>(*v));
    }
    return out;
  }
};
std::optional<Arguments> argumentsOf(std::span<const math::Integer> args);

} // namespace marble::construct::bit_product_phases
