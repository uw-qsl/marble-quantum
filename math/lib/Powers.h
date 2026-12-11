#pragma once

// The expansion of a power by the derivative recurrence (Recurrence.cpp), for Powers.cpp.

#include <span>

#include "Lattice.h"

namespace marble::math::detail {

// A polynomial's coefficients over their least common denominator D, for arithmetic on integers (Denominator.cpp):
// p = P / D, and the terms of P^k are divided by D^k.
class CommonDenominator {
public:
  // Refused when the coefficients of P^k, below (m max|P_j|)^k, could pass the bits budget.
  static std::expected<CommonDenominator, Error> of(std::span<const Term> terms, std::uint32_t k, Meter &meter);
  [[nodiscard]] std::span<const Integer> numerators() const { return numerators_; } // P's, by p's terms
  // q / D^k, reduced.
  std::expected<Rational, Error> reduce(const Integer &q, Meter &meter) const;

private:
  std::vector<Integer> numerators_;
  Integer power_ = Integer(1);     // D^k
  std::vector<PrimePower> primes_; // D^k's, when D's denominators split within the budget
  bool split_ = true;
};

// Refuses a power of a base of m terms whose coefficients have at most `widest` bits, when those of the power, below
// (m max|c|)^k, could pass the bits budget.
std::expected<void, Error> power_bits_within(std::uint32_t k, std::uint64_t widest, std::size_t m, Meter &meter);

// The points v of a power, told apart by the pivots of their differences, fewer than k (Grades.cpp): the least, v_0,
// and the grade of each rho_j = v_j - v_0, by j (0 at j = low).
struct Grading {
  std::size_t low = 0;
  std::vector<Integer> grades;
};
std::expected<Grading, Error> grade(std::span<const Vector> v, std::span<const std::uint32_t> pivots, std::uint32_t k,
                                    Meter &meter);

// The terms of p^k, p's terms at the exponent vectors v (Lattice.h), whose differences have the echelon pivots
// `pivots`, fewer than k. Distinct points are distinct monomials, so each nonzero coefficient is a term of the output,
// and the recurrence stops as soon as they pass the nodes budget.
std::expected<std::vector<Term>, Error> expand_by_recurrence(Lattice &lattice, std::span<const Term> terms,
                                                             std::span<const Vector> v,
                                                             std::span<const std::uint32_t> pivots, std::uint32_t k,
                                                             Meter &meter);

} // namespace marble::math::detail
