// Expands p^k by the derivative recurrence k·p'·p^k = p·(p^k)' (Powers.cpp), over the integers: p = P / D with D the
// lcm of p's denominators, and each term of P^k is divided by D^k once (CommonDenominator). Working in rationals would
// reduce every step by a gcd, which costs more than the step itself.
//
// p's exponent vectors span a lattice of rank r < k (Powers.cpp), and a point's grade g packs its r coordinates into
// one integer that orders points lexicographically (Grades.cpp). With one coordinate the grade is the exponent.
//
// Let v_0 be the least of p's points, so that every rho_j = v_j - v_0 leads positive, and P = x^(v_0) F with
// F = sum_j c_j x^(rho_j). The grade is additive, so E(x^v) = g(v) x^v is a derivation, and F E(F^k) = k E(F) F^k gives
// the coefficient Q_sigma of x^(k v_0 + sigma) in P^k as
//   c_0 g(sigma) Q_sigma = sum_(j >= 1) c_j Q_(sigma - rho_j) ((k + 1) g(rho_j) - g(sigma)).
// A point the recurrence meets is a sum of rho, so it is 0 or leads positive, g(sigma) > 0, and every sigma - rho_j
// precedes it: the coefficients are found in increasing grade, each from earlier ones, the division exact.
//
// The sum is gathered, as in a sparse power merged by a heap: a cursor per rho_j walks the points
// found so far, the least grade of (cursor's point + rho_j) is the next point, and its sum is over the cursors that
// meet there. A term of the output costs m steps of log m comparisons on numbers of its own size, and the memory is the
// output and m cursors: points past the output (zero) are met and dropped.

#include <algorithm>
#include <bit>
#include <deque>
#include <format>
#include <optional>
#include <utility>

#include "Powers.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {
namespace {

// The limbs of a vector's numerators, which size the cost of building its monomial.
std::uint64_t limbs_of(const Vector &v) {
  std::uint64_t out = 0;
  for (const auto &[coordinate, value] : v) {
    out += limbs(value.numerator_bits());
  }
  return out;
}

// Produces the terms of p^k in increasing grade, each coefficient from earlier ones by the recurrence above.
class Recurrence {
public:
  Recurrence(Lattice *lattice, std::span<const Vector> v, std::span<const std::uint32_t> pivots, std::uint32_t k)
      : lattice_(*lattice), v_(v), pivots_(pivots), k_(k) {}

  std::expected<std::vector<Term>, Error> expand(std::span<const Term> terms, Meter &meter) {
    MARBLE_RETURN_IF_ERROR(prepare(terms, meter));
    for (std::size_t j = 0; j < rho_.size(); ++j) {
      waiting_.push_back(j);
    }
    MARBLE_TRY(first, recorded_on(meter, pow(c0_, k_, meter.budget()))); // Q_0 = c_0^k
    MARBLE_RETURN_IF_ERROR(record(Found{.q = first}, meter));
    // A cursor step: log m comparisons in a heap of m, each up to a grade's limbs, and its fixed cost (Cost.h).
    const std::uint64_t heap = 1 + std::bit_width(rho_.size());
    while (!cursors_.empty()) {
      const Integer grade = cursors_.front().grade;   // g(sigma)
      const std::size_t first_j = cursors_.front().j; // sigma = found point first_at + rho_(first_j)
      const std::size_t first_at = cursors_.front().at;
      Integer sum(0); // c_0 g(sigma) Q_sigma
      while (!cursors_.empty() && cursors_.front().grade == grade) {
        marble::pop_heap(cursors_.begin(), cursors_.end(), Later());
        const Cursor cursor = std::move(cursors_.back());
        cursors_.pop_back();
        const Rho &rho = rho_[cursor.j];
        const Integer &q = found(cursor.at).q;
        const Integer factor = rho.coefficient * (rho.weight - grade);
        MARBLE_RETURN_IF_ERROR(meter.spend_ops(product_ops(limbs(q.bits()), limbs(factor.bits())) +
                                                   heap * limbs(grade.bits()) + kRecurrenceCursorOps,
                                               "a power's recurrence"));
        fmpz_addmul(sum.raw(), q.raw(), factor.raw());
        advance(cursor.j, cursor.at + 1);
      }
      const Integer divisor = c0_ * grade;
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(
          product_ops(limbs(sum.bits()), limbs(divisor.bits())) + kRecurrencePointOps, "a power's recurrence"));
      Integer q = divexact(sum, divisor);
      std::optional<Found> point;
      if (!q.is_zero()) { // built now: the release below may drop found point first_at
        point = Found{
            .grade = grade, .full = combine(found(first_at).full, Rational(1), rho_[first_j].full), .q = std::move(q)};
      }
      while (released_ < lowest_) { // no cursor will read these points again
        found_.pop_front();
        ++released_;
      }
      if (point.has_value()) {
        MARBLE_RETURN_IF_ERROR(record(*std::move(point), meter));
      }
    }
    return std::move(out_);
  }

private:
  struct Found {
    Integer grade;
    Vector full; // the point in every coordinate, for its monomial
    Integer q;   // Q_sigma, nonzero
  };
  struct Rho {
    Integer grade;
    Integer weight; // (k + 1) g(rho_j)
    Vector full;
    Integer coefficient; // c_j
  };
  // A cursor at found point `at`, whose next point is found point `at` + rho_j.
  struct Cursor {
    Integer grade;
    std::size_t j;
    std::size_t at;
  };
  struct Later { // least grade on top, ties broken by least j: a total order, so the pops are deterministic
    bool operator()(const Cursor &a, const Cursor &b) const {
      return a.grade != b.grade ? a.grade > b.grade : a.j > b.j;
    }
  };

  [[nodiscard]] const Found &found(std::size_t at) const { return found_[at - released_]; }

  // Moves cursor j to found point `at`, or parks it among the waiting while that point is not found yet. The cursor of
  // the greatest rho trails all others, so its position marks which found points can be released.
  void advance(std::size_t j, std::size_t at) {
    if (j == greatest_) {
      lowest_ = at;
    }
    if (at < released_ + found_.size()) {
      cursors_.push_back(Cursor{.grade = found(at).grade + rho_[j].grade, .j = j, .at = at});
      marble::push_heap(cursors_.begin(), cursors_.end(), Later());
    } else {
      waiting_.push_back(j);
    }
  }

  // Records a nonzero Q_sigma as a term of the output and as the next point for the waiting cursors. Its monomial is
  // charged about a step a coordinate, its coefficient by the size built (Cost.h).
  std::expected<void, Error> record(Found point, Meter &meter) {
    MARBLE_RETURN_IF_ERROR(meter.spend(1 + point.full.size() + limbs_of(point.full) / 256, "a power's recurrence"));
    Rational coefficient;
    MARBLE_ASSIGN_OR_RETURN(coefficient, denominator_.reduce(point.q, meter));
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(built_ops(coefficient), "a power's recurrence"));
    MARBLE_TRY(monomial, lattice_.monomial_of(combine(corner_, Rational(1), point.full), meter));
    if (monomial.coefficient != Rational(1)) { // skipped for 1: the product would still walk the coefficient
      coefficient *= monomial.coefficient;
    }
    out_.push_back(Term{.coefficient = std::move(coefficient), .monomial = monomial.monomial});
    if (out_.size() > meter.budget().value_size) {
      return meter.over("math.nodes", knobName(Knob::value_size), out_.size(), meter.budget().value_size,
                        std::format("a power has more than {} terms, the nodes budget", meter.budget().value_size));
    }
    found_.push_back(std::move(point));
    for (const std::size_t j : std::exchange(waiting_, {})) {
      advance(j, released_ + found_.size() - 1);
    }
    return {};
  }

  // Finds D, v_0, the rho_j and their grades (Grades.cpp), everything the recurrence reads.
  std::expected<void, Error> prepare(std::span<const Term> terms, Meter &meter) {
    MARBLE_ASSIGN_OR_RETURN(denominator_, CommonDenominator::of(terms, k_, meter));
    const std::span<const Integer> coefficients = denominator_.numerators();
    Grading grading;
    MARBLE_ASSIGN_OR_RETURN(grading, grade(v_, pivots_, k_, meter));
    const std::size_t low = grading.low;
    c0_ = coefficients[low];
    corner_ = combine({}, Rational(std::int64_t{k_}), v_[low]); // k v_0
    for (std::size_t j = 0; j < v_.size(); ++j) {
      if (j == low) {
        continue;
      }
      MARBLE_RETURN_IF_ERROR(meter.spend(1 + v_[j].size(), "a power's recurrence"));
      Integer g = std::move(grading.grades[j]);
      Integer weight = Integer(std::int64_t{k_} + 1) * g;
      rho_.push_back(Rho{.grade = std::move(g),
                         .weight = std::move(weight),
                         .full = combine(v_[j], Rational(-1), v_[low]),
                         .coefficient = coefficients[j]});
    }
    greatest_ = static_cast<std::size_t>(std::ranges::max_element(rho_, {}, &Rho::grade) - rho_.begin());
    return {};
  }

  Lattice &lattice_;
  std::span<const Vector> v_;
  std::span<const std::uint32_t> pivots_;
  std::uint32_t k_;
  Integer c0_;
  CommonDenominator denominator_; // P = D p
  Vector corner_;                 // k v_0
  std::vector<Rho> rho_;
  std::size_t greatest_ = 0;         // the greatest rho
  std::size_t lowest_ = 0;           // its cursor's point
  std::size_t released_ = 0;         // points behind every cursor, no longer kept
  std::deque<Found> found_;          // the nonzero Q_sigma from the lowest cursor's, in increasing grade
  std::vector<Cursor> cursors_;      // a heap by Later
  std::vector<std::size_t> waiting_; // the cursors past the last point found
  std::vector<Term> out_;
};

} // namespace

std::expected<std::vector<Term>, Error> expand_by_recurrence(Lattice &lattice, std::span<const Term> terms,
                                                             std::span<const Vector> v,
                                                             std::span<const std::uint32_t> pivots, std::uint32_t k,
                                                             Meter &meter) {
  return Recurrence(&lattice, v, pivots, k).expand(terms, meter);
}

} // namespace marble::math::detail
