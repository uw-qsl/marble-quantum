#pragma once

// LocalPoly: a sparse polynomial with integer coefficients in numbered variables, the decider's own working form
// (the decider reads a Context but never adds to it). Terms are kept in a std::map, so every iteration is in the
// deterministic order of exponent vectors. Internal to math/lib.

#include <cstdint>
#include <expected>
#include <map>
#include <utility>
#include <vector>

#include "marble/math/Error.h"
#include "marble/math/Integer.h"

namespace marble::math::detail {

class Meter;

class LocalPoly {
public:
  struct Exponent {
    std::size_t variable;
    std::uint32_t power;

    // Comparing the first differing slot of the equivalent dense rows: the earlier nonzero is greater.
    auto operator<=>(const Exponent &other) const {
      if (const auto order = other.variable <=> variable; order != 0) {
        return order;
      }
      return power <=> other.power;
    }
    bool operator==(const Exponent &) const = default;
  };
  using Exponents = std::vector<Exponent>; // nonzero powers, in ascending variable order
  static std::uint32_t exponent_at(const Exponents &exponents, std::size_t var);
  static void set_exponent(Exponents &exponents, std::size_t var, std::uint32_t power);

  explicit LocalPoly(std::size_t vars) : vars_(vars) {}

  [[nodiscard]] std::size_t vars() const { return vars_; }
  [[nodiscard]] const std::map<Exponents, Integer> &terms() const { return terms_; }
  [[nodiscard]] bool is_zero() const { return terms_.empty(); }

  // Adds c * x^exponents.
  void add(const Exponents &exponents, const Integer &c);
  // The constant c.
  static LocalPoly constant(std::size_t vars, const Integer &c);
  // The variable x_var.
  static LocalPoly variable(std::size_t vars, std::size_t var);

  [[nodiscard]] LocalPoly negated() const;
  [[nodiscard]] LocalPoly plus(const LocalPoly &other) const;
  // Each of these charges `meter` as it works, and refuses over its budget's terms.
  // The product.
  [[nodiscard]] std::expected<LocalPoly, Error> times(const LocalPoly &other, Meter &meter) const;
  // x_var -> x_var + k, by a Taylor shift per group of terms.
  [[nodiscard]] std::expected<LocalPoly, Error> shifted(std::size_t var, const Integer &k, Meter &meter) const;
  // x_var -> value.
  [[nodiscard]] std::expected<LocalPoly, Error> substituted(std::size_t var, const LocalPoly &value,
                                                            Meter &meter) const;
  // x_var -> x_var / f, times f, for a variable of degree at most 1, so that coefficients stay integers: every term
  // without x_var times f. The sign of the value is the same at every point for f > 0.
  [[nodiscard]] std::expected<LocalPoly, Error> divided(std::size_t var, const Integer &f, Meter &meter) const;
  // The variables that occur, as a mask.
  [[nodiscard]] std::vector<bool> occurring() const;

private:
  std::size_t vars_;
  std::map<Exponents, Integer> terms_;
};

} // namespace marble::math::detail
