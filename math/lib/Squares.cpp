// Step 5c of the decider (Decide.cpp): squares. It runs on e after steps 2 and 3, where every local variable is at
// least 0 on the box. Where e has total degree at most 2, e = (1, x)ᵀ M (1, x) for a symmetric M, and e >= 0 on all of
// ℝ^k exactly when M is positive semidefinite: complete for nonnegativity on ℝ^k, so it decides (i - j + 1)^2.
// Otherwise, where the terms of total degree 2 form a positive semidefinite quadratic form and every other coefficient
// is at least 0, the form is at least 0 on ℝ^k and the rest on the box. Semidefiniteness is decided exactly over ℚ by
// symmetric elimination with diagonal pivoting (LDLᵀ) on a sparse matrix. Each step is charged as it runs, by what
// its pivot's row touches, and the pivot with the fewest entries goes first, so a sparse form of many variables costs
// its entries and their coefficient widths. The decision meter covers storage and fill-in.

#include "Squares.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib> // ankerl::unordered_dense calls abort() without including it, under -fno-exceptions
#include <map>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "Cost.h"
#include "Metered.h"

namespace marble::math::detail {
namespace {

// A sparse symmetric matrix holding the rows of the indices not yet pivoted, both halves, with those indices classified
// by the sign of their diagonal entry so that the next pivot is found at once.
class Form {
public:
  Form(std::size_t n, Meter &meter) : rows_(n), left_(n, true), meter_(meter) {}

  [[nodiscard]] const Rational &at(std::size_t i, std::size_t j) const {
    static const Rational zero;
    const auto found = rows_[i].find(j);
    return found == rows_[i].end() ? zero : found->second;
  }
  // m[i][j] and m[j][i] become `value`.
  std::expected<void, Error> set(std::size_t i, std::size_t j, const Rational &value) {
    MARBLE_RETURN_IF_ERROR(put(i, j, value));
    return i == j ? std::expected<void, Error>() : put(j, i, value);
  }

  // m is positive semidefinite: each step pivots on a remaining positive diagonal entry and takes its Schur complement,
  // which is semidefinite exactly when m is; a negative diagonal entry is not, and where every remaining one is 0, the
  // rest must be 0 (a diagonal entry 0 of a semidefinite matrix has its row 0). The pivot is the one whose row has the
  // fewest entries (the minimum degree), so that what a step fills in does not depend on how the variables are named
  // (a hub variable pivoted first would fill the whole matrix in); the answer is the same whichever is taken.
  std::expected<bool, Error> semidefinite() {
    while (negative_ == 0) {
      if (positive_.empty()) { // every remaining diagonal entry 0: the rest must be 0, and entries kept are not
        MARBLE_RETURN_IF_ERROR(meter_.spend_ops(rows_.size(), "checking the remaining quadratic form"));
        return std::ranges::all_of(rows_, [](const Row &row) { return row.empty(); });
      }
      const std::size_t pivot = positive_.begin()->second;
      SaturatingCount work(std::bit_width(positive_.size()));
      for (const auto &[column, value] : rows_[pivot]) {
        work = work + kVectorEntryOps + built_ops(value);
      }
      MARBLE_RETURN_IF_ERROR(meter_.spend_ops(work, "reading a quadratic form's pivot"));
      positive_.erase(positive_.begin());
      left_[pivot] = false;
      const Rational diagonal = at(pivot, pivot);
      std::vector<std::pair<std::size_t, Rational>> row; // the others of its row: the updates write their rows only
      for (const auto &[j, value] : rows_[pivot]) {
        if (j != pivot) {
          row.emplace_back(j, value);
        }
      }
      rows_[pivot] = Row();
      for (const auto &[i, below] : row) {
        MARBLE_RETURN_IF_ERROR(put(i, pivot, Rational())); // its column leaves the remaining rows
        const auto belowLimbs = limbs(std::max(below.numerator_bits(), below.denominator_bits()));
        const auto diagonalLimbs = limbs(std::max(diagonal.numerator_bits(), diagonal.denominator_bits()));
        MARBLE_RETURN_IF_ERROR(meter_.spend_ops(
            (gcd_ops(belowLimbs, diagonalLimbs) + product_ops(belowLimbs, diagonalLimbs)) * 2 + kRationalUpdateOps,
            "dividing by a quadratic form's pivot"));
        MARBLE_TRY(ratio, divide(below, diagonal));
        for (const auto &[j, across] : row) {
          if (j < i) { // the complement is symmetric: the upper half, mirrored
            continue;
          }
          const Rational &old = at(i, j);
          MARBLE_RETURN_IF_ERROR(meter_.spend_ops(SaturatingCount(kRationalUpdateOps) + product_ops(ratio, across),
                                                  "multiplying quadratic form coefficients"));
          const Rational term = ratio * across;
          MARBLE_RETURN_IF_ERROR(meter_.spend_ops(sum_ops(old, term), "updating a quadratic form coefficient"));
          MARBLE_RETURN_IF_ERROR(set(i, j, old - term));
        }
      }
    }
    return false;
  }

private:
  using Row = ankerl::unordered_dense::map<std::size_t, Rational>;

  // The row's index is reclassified when its entry count or diagonal changes.
  std::expected<void, Error> put(std::size_t i, std::size_t j, const Rational &value) {
    MARBLE_RETURN_IF_ERROR(meter_.spend_ops(SaturatingCount(kIdInsertOps) + built_ops(value) +
                                                SaturatingCount(std::bit_width(positive_.size() + 1)) * 2 * kCompareOps,
                                            "storing a quadratic form entry"));
    classify(i, false);
    Row &row = rows_[i];
    if (const auto found = row.find(j); found != row.end()) {
      if (value.is_zero()) {
        row.erase(found);
      } else {
        found->second = value;
      }
    } else if (!value.is_zero()) {
      row.emplace(j, value);
    }
    classify(i, true);
    return {};
  }
  // Adds (counted) or removes a remaining index i in the class of its diagonal entry's sign; a positive one is keyed by
  // its row's entry count, the pivot order.
  void classify(std::size_t i, bool counted) {
    if (!left_[i]) {
      return;
    }
    const int sign = at(i, i).sign();
    if (sign > 0) {
      const std::pair key(rows_[i].size(), i);
      counted ? static_cast<void>(positive_.insert(key)) : static_cast<void>(positive_.erase(key));
    } else if (sign < 0) {
      negative_ = counted ? negative_ + 1 : negative_ - 1;
    }
  }

  std::vector<Row> rows_;
  std::vector<bool> left_;                                 // the indices not yet a pivot
  std::set<std::pair<std::size_t, std::size_t>> positive_; // those whose diagonal entry is positive, by their entries
  std::size_t negative_ = 0;                               // those whose diagonal entry is negative
  Meter &meter_;
};

} // namespace

std::expected<bool, Error> squares(const LocalPoly &e, Meter &meter) {
  const auto degree_of = [](const LocalPoly::Exponents &exponents) {
    return std::accumulate(
        exponents.begin(), exponents.end(), std::uint64_t{0},
        [](std::uint64_t degree, const LocalPoly::Exponent &factor) { return degree + factor.power; });
  };
  std::uint64_t degree = 0;
  for (const auto &[exponents, c] : e.terms()) {
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(exponents.size()) * 3 + 1, "reading a quadratic form"));
    degree = std::max(degree, degree_of(exponents));
  }
  const bool affine = degree <= 2; // the form of (1, x): row and column 0 are the constant's
  // The form's variables, numbered in their order: every variable of e where it is affine, else those of its terms of
  // total degree 2.
  std::map<std::size_t, std::size_t> index;
  for (const auto &[exponents, c] : e.terms()) {
    if (!affine && degree_of(exponents) != 2) {
      continue;
    }
    for (const auto &[variable, power] : exponents) {
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(std::bit_width(index.size() + 1)) * kCompareOps,
                                             "indexing a quadratic form variable"));
      index.emplace(variable, 0);
    }
  }
  std::size_t k = affine ? 1 : 0;
  for (auto &[v, at] : index) {
    at = k++;
  }
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(k) * kVectorEntryOps, "allocating quadratic form rows"));
  Form m(k, meter);
  for (const auto &[exponents, c] : e.terms()) {
    if (degree_of(exponents) != 2 && !affine) { // before `at`, which would grow by exponents of any size
      if (c.sign() < 0) {
        return false; // a term of another degree below 0: not this step's
      }
      continue;
    }
    std::array<std::size_t, 2> at{}; // the constant's row fills any place the term's variables do not
    auto next = at.begin();
    for (const auto &[variable, power] : exponents) {
      next = std::fill_n(next, power, index.at(variable));
    }
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(limbs(c.bits())) * kBuiltLimbOps + kRationalUpdateOps,
                                           "reading a quadratic form coefficient"));
    const Rational half = at[0] == at[1] ? Rational(c) : *Rational::fraction(c, Integer(2));
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(sum_ops(m.at(at[0], at[1]), half), "combining quadratic form coefficients"));
    MARBLE_RETURN_IF_ERROR(m.set(at[0], at[1], m.at(at[0], at[1]) + half));
  }
  return m.semidefinite();
}

} // namespace marble::math::detail
