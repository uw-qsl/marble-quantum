// Linear systems over Q (RationalSolve.h).

#include "RationalSolve.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/Spectral.h"

#include "llvm/ADT/DenseSet.h"
#include <flint/nmod.h>

#include <algorithm>
#include <bit>

namespace marble::math::detail {

std::expected<std::optional<Solutions>, Error> solve_rational(Meter &meter, std::vector<std::vector<Rational>> a,
                                                              std::vector<Rational> b, std::size_t cols) {
  const std::size_t rows = a.size();
  if (b.size() != rows || std::ranges::any_of(a, [cols](const auto &row) { return row.size() != cols; })) {
    return internal_error("a linear system's rows have its columns and its right side an entry each");
  }
  std::uint64_t bits = 0;
  for (std::size_t r = 0; r < rows; ++r) {
    for (const Rational &v : a[r]) {
      bits = std::max({bits, v.numerator_bits(), v.denominator_bits()});
    }
    bits = std::max({bits, b[r].numerator_bits(), b[r].denominator_bits()});
  }
  // the reduced entries are quotients of minors, at most min(rows, cols)·(bits + log₂ of it) bits (the Hadamard bound)
  const std::uint64_t rank = std::min(rows, cols);
  const SaturatingCount l =
      limbs(SaturatingCount(rank) * (SaturatingCount(bits) + static_cast<std::uint64_t>(std::bit_width(rank))));
  MARBLE_RETURN_IF_ERROR(
      meter.spend_ops(SaturatingCount(rows) * cols * (rank + 1) * (gcd_ops(2 * l, 2 * l) + product_ops(l, l)),
                      "a linear system over Q"));
  std::vector<std::size_t> pivots; // the pivot column of each reduced row
  std::size_t row = 0;
  for (std::size_t col = 0; col < cols && row < rows; ++col) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
    std::size_t at = row;
    while (at < rows && a[at][col].is_zero()) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      ++at;
    }
    if (at == rows) {
      continue;
    }
    std::swap(a[at], a[row]);
    std::swap(b[at], b[row]);
    MARBLE_TRY(inverse, divide(Rational(1), a[row][col]));
    for (Rational &v : a[row]) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      v *= inverse;
    }
    b[row] *= inverse;
    for (std::size_t r = 0; r < rows; ++r) {
      if (r == row || a[r][col].is_zero()) {
        continue;
      }
      const Rational f = a[r][col];
      for (std::size_t c = col; c < cols; ++c) {
        MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
        a[r][c] -= f * a[row][c];
      }
      b[r] -= f * b[row];
    }
    pivots.push_back(col);
    ++row;
  }
  for (std::size_t r = row; r < rows; ++r) {
    if (!b[r].is_zero()) {
      return std::nullopt; // 0 = b_r: inconsistent
    }
  }
  Solutions out{.particular = std::vector<Rational>(cols), .nullspace = {}};
  std::vector<bool> pivotal(cols, false);
  for (std::size_t r = 0; r < pivots.size(); ++r) {
    out.particular[pivots[r]] = b[r];
    pivotal[pivots[r]] = true;
  }
  for (std::size_t f = 0; f < cols; ++f) {
    if (pivotal[f]) {
      continue;
    }
    std::vector<Rational> v(cols);
    v[f] = Rational(1);
    for (std::size_t r = 0; r < pivots.size(); ++r) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      v[pivots[r]] = -a[r][f];
    }
    out.nullspace.push_back(std::move(v));
  }
  return out;
}

std::expected<std::vector<Rational>, Error> least_squares(Meter &meter, const std::vector<std::vector<Rational>> &q,
                                                          const std::vector<Rational> &c, std::size_t cols) {
  std::uint64_t bits = 0;
  for (std::size_t r = 0; r < q.size(); ++r) {
    for (const Rational &v : q[r]) {
      bits = std::max({bits, v.numerator_bits(), v.denominator_bits()});
    }
    bits = std::max({bits, c[r].numerator_bits(), c[r].denominator_bits()});
  }
  const std::uint64_t l = limbs(bits);
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(q.size()) * cols * (cols + 1) * product_ops(l, l),
                                         "a least-squares problem's normal equations"));
  std::vector<std::vector<Rational>> normal(cols, std::vector<Rational>(cols));
  std::vector<Rational> rhs(cols);
  for (std::size_t r = 0; r < q.size(); ++r) {
    for (std::size_t i = 0; i < cols; ++i) {
      if (q[r][i].is_zero()) {
        continue;
      }
      for (std::size_t j = 0; j < cols; ++j) {
        MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
        normal[i][j] += q[r][i] * q[r][j];
      }
      rhs[i] -= q[r][i] * c[r];
    }
  }
  MARBLE_TRY(solved, solve_rational(meter, std::move(normal), std::move(rhs), cols));
  if (!solved.has_value()) {
    return internal_error("the normal equations of a least-squares problem have a solution");
  }
  return solved->particular;
}

} // namespace marble::math::detail

namespace marble::math {

std::expected<bool, Error> vandermonde_full_rank(const Context &ctx, const std::vector<std::vector<Rational>> &matrix) {
  const std::size_t side = matrix.size();
  if (std::ranges::any_of(matrix, [side](const auto &row) { return row.size() != side; })) {
    return fail(ErrorCode::misuse, "a full-rank witness requires a square matrix");
  }
  // Vandermonde's determinant is ∏(x_j − x_i). It suffices to recognize
  // the rows (1,x,...,x^(n−1)) over one finite field: a nonzero residue of
  // the determinant proves it nonzero over Q. Any other shape, collision or
  // bad denominator leaves the exact compression available.
  constexpr unsigned long kPrime = (1UL << 16U) + 1; // Fermat prime
  if (side < 2 || side > kPrime) {
    return false;
  }
  nmod_t field;
  nmod_init(&field, kPrime);
  llvm::DenseSet<unsigned long> points;
  for (const auto &row : matrix) {
    if (row.front() != Rational(1)) {
      return false;
    }
    unsigned long power = 1;
    unsigned long point = 0;
    for (std::size_t c = 1; c < side; ++c) {
      const Rational &entry = row[c];
      const SaturatingCount work = SaturatingCount(detail::limbs(entry.numerator_bits())) +
                                   detail::limbs(entry.denominator_bits()) + 2ULL * std::bit_width(kPrime);
      MARBLE_RETURN_IF_ERROR(ctx.spend_ops(work, "checking a Vandermonde determinant"));
      const auto denominator = fmpz_fdiv_ui(fmpq_denref(entry.raw()), kPrime);
      if (denominator == 0) {
        return false;
      }
      const auto residue =
          nmod_mul(fmpz_fdiv_ui(fmpq_numref(entry.raw()), kPrime), nmod_inv(denominator, field), field);
      if (c == 1) {
        point = residue;
        if (!points.insert(point).second) {
          return false;
        }
      }
      power = nmod_mul(power, point, field);
      if (residue != power) {
        return false;
      }
    }
  }
  return true;
}

} // namespace marble::math
