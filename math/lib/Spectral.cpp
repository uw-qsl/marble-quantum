// σ₁ of a matrix of rationals (scaled by square roots of rationals), the largest eigenvalue of a symmetric one, and
// LDLᵀ over Q(√δ) (Spectral.h). σ₁² is the largest root of the characteristic polynomial of MᵀM, whose roots are real
// and at least 0 (TopRoot.cpp finds it, exactly where its factor has degree at most 2, else as a bound); λmax of a
// symmetric S is the largest root of its own.

#include "marble/math/Spectral.h"
#include "marble/math/CheckForCompilationStop.h"

#include <algorithm>

#include "Metered.h"
#include "TopRoot.h"
#include "marble/math/MatrixSupport.h"

namespace marble::math {
namespace {

// n⁴·l², the operations of a characteristic polynomial
SaturatingCount fourth(std::uint64_t n, std::uint64_t l) {
  const SaturatingCount square = SaturatingCount(n) * n;
  return square * square * l * l;
}

// A nonzero rational has magnitude at least 2^(bits(num) − 1 − bits(den)).
std::int64_t exponent_lower_bound(const Rational &value) {
  return static_cast<std::int64_t>(value.numerator_bits()) - static_cast<std::int64_t>(value.denominator_bits()) - 1;
}

} // namespace

Quadratic QuadraticField::mul(const Quadratic &p, const Quadratic &q) const {
  const Rational delta(delta_);
  return Quadratic{.a = p.a * q.a + p.b * q.b * delta, .b = p.a * q.b + p.b * q.a};
}

std::expected<Quadratic, Error> QuadraticField::div(const Quadratic &p, const Quadratic &q) const {
  const Rational norm = q.a * q.a - q.b * q.b * Rational(delta_); // q·conj q, 0 only at q = 0 (√δ irrational)
  MARBLE_TRY(inverse, divide(Rational(1), norm));
  return mul(p, Quadratic{.a = q.a * inverse, .b = -q.b * inverse});
}

int QuadraticField::sign(const Quadratic &p) const {
  const int a = p.a.sign();
  const int b = p.b.sign();
  if (a == b || b == 0) {
    return a;
  }
  if (a == 0) {
    return b;
  }
  const int dominant = (p.a * p.a - p.b * p.b * Rational(delta_)).sign(); // |a| against |b|·√δ
  return a > 0 ? dominant : -dominant;
}

std::expected<SquaredNorm, Error> squared_norm(const Context &ctx, const std::vector<std::vector<Rational>> &m) {
  if (m.empty() || m.front().empty()) {
    return fail(ErrorCode::misuse, "squared_norm of an empty or ragged matrix");
  }
  return squared_norm(ctx, m, std::vector(m.size(), Rational(1)), std::vector(m.front().size(), Rational(1)));
}

std::expected<SquaredNorm, Error> squared_norm(const Context &ctx, const std::vector<std::vector<Rational>> &m,
                                               const std::vector<Rational> &row_squares,
                                               const std::vector<Rational> &col_squares) {
  MARBLE_TRY(blocks, gram_blocks(ctx, m, row_squares, col_squares));
  return squared_norm(ctx, blocks, col_squares);
}

// The bipartite support graph (rows and columns) gives a block diagonal ordering for the Gram matrix.
std::expected<std::vector<GramBlock>, Error> gram_blocks(const Context &ctx,
                                                         const std::vector<std::vector<Rational>> &matrix,
                                                         std::span<const Rational> row_squares,
                                                         std::span<const Rational> norm_col_squares) {
  if (matrix.empty() || matrix.front().empty() || matrix.size() != row_squares.size() ||
      (!norm_col_squares.empty() && norm_col_squares.size() != matrix.front().size()) ||
      std::ranges::any_of(matrix, [&](const auto &row) { return row.size() != matrix.front().size(); }) ||
      std::ranges::any_of(norm_col_squares, [](const Rational &q) { return q.sign() <= 0; }) ||
      std::ranges::any_of(row_squares, [](const Rational &q) { return q.sign() <= 0; })) {
    return fail(ErrorCode::misuse, "Gram blocks require a rectangular matrix and a positive scale per row");
  }
  const std::size_t cols = matrix.front().size();
  MARBLE_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(matrix.size()) * cols, "reading a dense block's support"));
  MARBLE_TRY(support, MatrixSupport::read(ctx, matrix.size(), cols,
                                          [&](std::size_t r, std::size_t c) { return !matrix[r][c].is_zero(); }));
  std::vector<GramBlock> blocks;
  std::vector<std::size_t> columnPositions(cols);
  for (auto &columns : support.blocks) {
    for (std::size_t i = 0; i < columns.size(); ++i) {
      columnPositions[columns[i]] = i;
    }
    blocks.emplace_back(columns, std::vector<std::vector<Rational>>{});
  }
  const auto &rowColumns = support.rowColumns;
  const auto &columnBlocks = support.columnBlock;
  if (!norm_col_squares.empty()) {
    // Each scaled diagonal is a sum of nonnegative terms. One term gives a lower bound on
    // its numerator's limbs, even after cancellation of the fraction's denominator.
    std::vector<std::uint64_t> largest(blocks.size(), 0);
    for (std::size_t r = 0; r < matrix.size(); ++r) {
      const std::int64_t row = exponent_lower_bound(row_squares[r]);
      for (const std::size_t c : rowColumns[r]) {
        MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
        const std::int64_t exponent =
            row + exponent_lower_bound(norm_col_squares[c]) + 2 * exponent_lower_bound(matrix[r][c]);
        auto &limbs = largest[columnBlocks[c]];
        limbs = std::max(limbs, detail::limbs(static_cast<std::uint64_t>(std::max<std::int64_t>(0, exponent))));
      }
    }
    SaturatingCount unavoidable(0);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      if (blocks[i].columns.size() > 1) {
        unavoidable = unavoidable + fourth(blocks[i].columns.size(), largest[i]);
      }
    }
    detail::Meter &meter = detail::meter_of(ctx);
    if (!meter.affords_ops(unavoidable)) {
      return meter.work_refusal("a characteristic polynomial", unavoidable.dividedBy(kStepOps));
    }
  }
  for (GramBlock &block : blocks) {
    block.entries.assign(block.columns.size(), std::vector<Rational>(block.columns.size()));
  }
  for (std::size_t r = 0; r < matrix.size(); ++r) {
    const auto &columns = rowColumns[r];
    if (columns.empty()) {
      continue;
    }
    auto &gram = blocks[columnBlocks[columns.front()]].entries;
    for (const std::size_t c : columns) {
      const Rational &entry = matrix[r][c];
      MARBLE_RETURN_IF_ERROR(ctx.spend_ops(detail::product_ops(entry, row_squares[r]), "scaling a dense Gram row"));
      const Rational scaled = entry * row_squares[r];
      auto &products = gram[columnPositions[c]];
      for (const std::size_t d : columns) {
        if (d > c) {
          break;
        }
        const Rational &other = matrix[r][d];
        MARBLE_RETURN_IF_ERROR(ctx.spend_ops(detail::product_ops(scaled, other), "forming a dense Gram block"));
        const Rational product = scaled * other;
        Rational &sum = products[columnPositions[d]];
        MARBLE_RETURN_IF_ERROR(ctx.spend_ops(detail::sum_ops(sum, product), "summing a dense Gram block"));
        sum += product;
      }
    }
  }
  for (GramBlock &block : blocks) {
    for (std::size_t i = 0; i < block.columns.size(); ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        block.entries[j][i] = block.entries[i][j];
      }
    }
  }
  return blocks;
}

std::expected<SquaredNorm, Error> squared_norm(const Context &ctx, std::span<const GramBlock> blocks,
                                               std::span<const Rational> col_squares) {
  std::vector<std::vector<std::vector<Rational>>> grams;
  SaturatingCount work(0);
  Rational largestDiagonal;
  for (const GramBlock &block : blocks) {
    if (block.columns.empty() || block.entries.size() != block.columns.size() ||
        std::ranges::any_of(block.entries, [&](const auto &row) { return row.size() != block.columns.size(); }) ||
        std::ranges::any_of(block.columns,
                            [&](std::size_t c) { return c >= col_squares.size() || col_squares[c].sign() <= 0; })) {
      return fail(ErrorCode::misuse, "a dense Gram block requires a square matrix with one positive scale per column");
    }
    if (block.columns.size() == 1) {
      const auto &entry = block.entries.front().front();
      const auto &scale = col_squares[block.columns.front()];
      MARBLE_RETURN_IF_ERROR(ctx.spend_ops(detail::product_ops(scale, entry), "scaling a dense Gram block"));
      largestDiagonal = std::max(largestDiagonal, scale * entry);
      continue; // this entry itself is the block's only eigenvalue
    }
    auto &gram = grams.emplace_back();
    for (std::size_t i = 0; i < block.columns.size(); ++i) {
      auto &row = gram.emplace_back();
      for (const Rational &entry : block.entries[i]) {
        const Rational &scale = col_squares[block.columns[i]];
        MARBLE_RETURN_IF_ERROR(ctx.spend_ops(detail::product_ops(scale, entry), "scaling a dense Gram block"));
        row.push_back(scale * entry);
      }
    }
    work = work + fourth(gram.size(), detail::limbs(gram));
  }
  if (grams.empty()) {
    return SquaredNorm{
        .delta = Integer(1), .squared = QuadraticField::of(std::move(largestDiagonal)), .bound = std::nullopt};
  }
  if (!largestDiagonal.is_zero()) {
    grams.push_back({{largestDiagonal}});
    work = work + detail::built_ops(largestDiagonal);
  }
  MARBLE_TRY(top, detail::top_root(ctx, grams, false, work));
  if (top.exact) {
    return SquaredNorm{.delta = top.delta, .squared = *top.exact, .bound = std::nullopt};
  }
  if (!top.sqrt_bound) {
    return internal_error("a root that is not exact has a bound");
  }
  return SquaredNorm{
      .delta = Integer(1), .squared = QuadraticField::of(*top.sqrt_bound * *top.sqrt_bound), .bound = top.sqrt_bound};
}

std::expected<TopEigenvalue, Error> largest_eigenvalue(const Context &ctx,
                                                       const std::vector<std::vector<Rational>> &s) {
  if (s.empty() || std::ranges::any_of(s, [&](const auto &row) { return row.size() != s.size(); })) {
    return fail(ErrorCode::misuse, "largest_eigenvalue of an empty or non-square matrix");
  }
  for (std::size_t i = 0; i < s.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      if (s[i][j] != s[j][i]) {
        return fail(ErrorCode::misuse, "largest_eigenvalue of a matrix that is not symmetric");
      }
    }
  }
  const std::uint64_t n = s.size();
  const std::uint64_t l = detail::limbs(s);
  MARBLE_TRY(top, detail::top_root(ctx, s, true, fourth(n, l)));
  if (!top.sqrt_bound.has_value()) {
    return internal_error("the bound asked for is made");
  }
  return TopEigenvalue{.delta = top.delta, .exact = top.exact, .sqrt_bound = *top.sqrt_bound};
}

namespace {

// An element of Z[√δ], the ring the fraction-free elimination works in.
struct Ring {
  Integer a;
  Integer b;
  [[nodiscard]] bool zero() const { return a.is_zero() && b.is_zero(); }
};

Ring mul(const Ring &x, const Ring &y, const Integer &delta) {
  return {.a = x.a * y.a + delta * x.b * y.b, .b = x.a * y.b + x.b * y.a};
}

// x / p where p divides x in Z[√δ]: x·conj p over the norm p·conj p, a nonzero integer.
Ring divexact(const Ring &x, const Ring &p, const Integer &delta) {
  const Integer norm = p.a * p.a - delta * p.b * p.b;
  return {.a = math::divexact(x.a * p.a - delta * x.b * p.b, norm), .b = math::divexact(x.b * p.a - x.a * p.b, norm)};
}

Quadratic quadratic(const Ring &x) { return {.a = Rational(x.a), .b = Rational(x.b)}; }

} // namespace

std::expected<std::optional<Ldl>, Error> ldl(const Context &ctx, const QuadraticField &field,
                                             const std::vector<std::vector<Quadratic>> &s) {
  const std::size_t n = s.size();
  MARBLE_RETURN_IF_ERROR(detail::meter_of(ctx).spend_ops(SaturatingCount(n) * n * n, "an LDLᵀ"));
  Ldl out{.l = std::vector(n, std::vector(n, QuadraticField::of(Rational(0)))),
          .d = std::vector(n, QuadraticField::of(Rational(0)))};
  // s scaled by the lcm of its denominators to Z[√δ]; the same L, D scaled by it; then the fraction-free elimination
  // (Bareiss's, on the symmetric lower triangle): m_ij after k pivots is p_k times the Schur complement's entry, p_k
  // the product of the pivots, so that every division is exact.
  Integer scale(1);
  for (const auto &row : s) {
    for (const Quadratic &q : row) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
      scale = math::lcm(math::lcm(scale, q.a.denominator()), q.b.denominator());
    }
  }
  const Integer &delta = field.delta();
  std::vector m(n, std::vector(n, Ring{.a = Integer(0), .b = Integer(0)}));
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
      m[i][j] = {.a = s[i][j].a.numerator() * math::divexact(scale, s[i][j].a.denominator()),
                 .b = s[i][j].b.numerator() * math::divexact(scale, s[i][j].b.denominator())};
    }
  }
  Ring previous{.a = Integer(1), .b = Integer(0)}; // p_k
  const Rational unscale = *Rational::fraction(Integer(1), scale);
  for (std::size_t k = 0; k < n; ++k) {
    const Ring pivot = m[k][k];
    MARBLE_TRY(dk, field.div(quadratic(pivot), quadratic(previous)));
    if (field.sign(dk) < 0) {
      return std::nullopt;
    }
    out.d[k] = {.a = dk.a * unscale, .b = dk.b * unscale};
    out.l[k][k] = QuadraticField::of(Rational(1));
    if (pivot.zero()) { // a positive semidefinite s has the column under a zero pivot 0, and the elimination skips it
      for (std::size_t i = k + 1; i < n; ++i) {
        if (!m[i][k].zero()) {
          return std::nullopt;
        }
      }
      continue;
    }
    for (std::size_t i = k + 1; i < n; ++i) {
      MARBLE_TRY(lik, field.div(quadratic(m[i][k]), quadratic(pivot)));
      out.l[i][k] = lik;
    }
    for (std::size_t i = k + 1; i < n; ++i) {
      for (std::size_t j = k + 1; j <= i; ++j) {
        MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
        const Ring cross = mul(m[i][k], m[j][k], delta);
        const Ring t = mul(pivot, m[i][j], delta);
        m[i][j] = divexact({.a = t.a - cross.a, .b = t.b - cross.b}, previous, delta);
      }
    }
    previous = pivot;
  }
  return out;
}

} // namespace marble::math
