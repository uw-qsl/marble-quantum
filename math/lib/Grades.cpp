// The grades of a power's points (Powers.h), for the derivative recurrence (Recurrence.cpp). The points lie in a
// lattice of rank r and are told apart by r coordinates, the pivots of an echelon basis (Lattice.h), each divided by
// the gcd of its values over the rho_j; a positive scale keeps the order and additivity, so 2^(10^300 n) grades as 0
// and 1, not 0 and 10^300. A point's grade packs those r integers into one, as base-M digits with the first pivot's
// most significant and M above twice any digit of a point the recurrence meets, so grades order points
// lexicographically.

#include <algorithm>

#include "Powers.h"

namespace marble::math::detail {
namespace {

// A point's values at the pivots, by pivot index, the zeros left out.
using Digits = std::vector<std::pair<std::size_t, Integer>>;

// The lexicographic order of points by their digits: by the first pivot where they differ.
struct Lexicographic {
  bool operator()(const Digits &a, const Digits &b) const {
    auto i = a.begin();
    auto j = b.begin();
    for (; i != a.end() && j != b.end(); ++i, ++j) {
      if (i->first != j->first) { // that pivot is 0 in the other
        return i->first < j->first ? i->second.sign() < 0 : j->second.sign() > 0;
      }
      if (i->second != j->second) {
        return i->second < j->second;
      }
    }
    return i != a.end() ? i->second.sign() < 0 : j != b.end() && j->second.sign() > 0;
  }
};

// A vector's values at the pivots: exponents, so integers.
Digits digits_of(const Vector &v, std::span<const std::uint32_t> pivots) {
  Digits out;
  for (const auto &[coordinate, value] : v) {
    if (const auto it = std::ranges::lower_bound(pivots, coordinate); it != pivots.end() && *it == coordinate) {
      out.emplace_back(static_cast<std::size_t>(it - pivots.begin()), value.numerator());
    }
  }
  return out;
}

// a - b.
Digits minus(const Digits &a, const Digits &b) {
  Digits out;
  auto i = a.begin();
  auto j = b.begin();
  while (i != a.end() || j != b.end()) {
    if (j == b.end() || (i != a.end() && i->first < j->first)) {
      out.push_back(*i++);
    } else if (i == a.end() || j->first < i->first) {
      out.emplace_back(j->first, -j->second);
      ++j;
    } else {
      if (Integer d = i->second - j->second; !d.is_zero()) {
        out.emplace_back(i->first, std::move(d));
      }
      ++i;
      ++j;
    }
  }
  return out;
}

} // namespace

std::expected<Grading, Error> grade(std::span<const Vector> v, std::span<const std::uint32_t> pivots, std::uint32_t k,
                                    Meter &meter) {
  std::vector<Digits> points;
  for (const Vector &point : v) {
    MARBLE_RETURN_IF_ERROR(meter.spend(1 + point.size(), "a power's grades"));
    points.push_back(digits_of(point, pivots));
  }
  Grading out{.low = static_cast<std::size_t>(std::ranges::min_element(points, Lexicographic()) - points.begin())};
  std::vector<Digits> rho(points.size()); // v_j - v_0; none at the least point itself
  for (std::size_t j = 0; j < points.size(); ++j) {
    if (j != out.low) {
      rho[j] = minus(points[j], points[out.low]);
    }
  }
  std::vector<Integer> content(pivots.size());
  for (const Digits &d : rho) {
    for (const auto &[i, value] : d) {
      MARBLE_RETURN_IF_ERROR(
          meter.spend_ops(kStepOps + gcd_ops(limbs(content[i].bits()), limbs(value.bits())), "a power's grades"));
      content[i] = gcd(content[i], value);
    }
  }
  Integer largest(0);
  for (Digits &d : rho) {
    for (auto &[i, value] : d) {
      value = divexact(value, content[i]);
      largest = std::max(largest, abs(value));
    }
  }
  // Points met are sums of at most k + 1 rho: digits below (k + 1) R in size, R the largest of a rho. The grade is
  // sum_i d_i M^(r - 1 - i), from the powers of M, built once.
  const Integer base = Integer(2) * Integer(std::int64_t{k} + 1) * largest + Integer(1);
  std::vector<Integer> powers(pivots.size(), Integer(1)); // powers[e] = M^e
  for (std::size_t e = 1; e < powers.size(); ++e) {
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(product_ops(limbs(powers[e - 1].bits()), limbs(base.bits())) +
                                               (kBuiltLimbOps * limbs(powers[e - 1].bits() + base.bits())),
                                           "a power's grades"));
    powers[e] = powers[e - 1] * base;
  }
  for (std::size_t j = 0; j < rho.size(); ++j) {
    Integer g(0);
    for (const auto &[i, value] : rho[j]) {
      const Integer &power = powers[pivots.size() - 1 - i];
      MARBLE_RETURN_IF_ERROR(
          meter.spend_ops(product_ops(limbs(value.bits()), limbs(power.bits())), "a power's grades"));
      fmpz_addmul(g.raw(), value.raw(), power.raw());
    }
    if (j != out.low && g.sign() <= 0) {
      return internal_error("grade: a rho does not lead positive");
    }
    out.grades.push_back(std::move(g));
  }
  return out;
}

} // namespace marble::math::detail
