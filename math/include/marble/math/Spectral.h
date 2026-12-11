#pragma once

// Exact spectral questions about a matrix of rationals: its largest singular value σ₁, exactly where σ₁² is a root of
// a factor of degree at most 2 of the characteristic polynomial of MᵀM over Q, otherwise a rational bound A ≥ σ₁
// within a relative 2^−τ of it; the same for the largest eigenvalue of a symmetric one; and LDLᵀ of a symmetric matrix
// over Q(√δ), whose pivots, decided exactly, certify that it is positive semidefinite.

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::math {

// A Vandermonde full-rank witness over a word-sized prime field. Other shapes, collisions or a denominator
// divisible by the prime leave the rank over Q undecided.
std::expected<bool, Error> vandermonde_full_rank(const Context &ctx, const std::vector<std::vector<Rational>> &matrix);

// a + b·√δ in Q(√δ).
struct Quadratic {
  Rational a;
  Rational b;
  friend bool operator==(const Quadratic &, const Quadratic &) = default;
};

// Q(√δ), δ ≥ 1 an integer that is not a square other than 1 (δ = 1: Q, its b always 0). Exact: a + b·√δ is 0 exactly
// when a and b are, and its sign is decided by a's and b's and by a² against b²δ.
class QuadraticField {
public:
  explicit QuadraticField(Integer delta) : delta_(std::move(delta)) {}
  [[nodiscard]] const Integer &delta() const { return delta_; }

  [[nodiscard]] static Quadratic of(Rational r) { return Quadratic{.a = std::move(r), .b = Rational(0)}; }
  [[nodiscard]] static Quadratic add(const Quadratic &p, const Quadratic &q) {
    return {.a = p.a + q.a, .b = p.b + q.b};
  }
  [[nodiscard]] static Quadratic sub(const Quadratic &p, const Quadratic &q) {
    return {.a = p.a - q.a, .b = p.b - q.b};
  }
  [[nodiscard]] Quadratic mul(const Quadratic &p, const Quadratic &q) const;
  // p / q; error.misuse for q = 0.
  [[nodiscard]] std::expected<Quadratic, Error> div(const Quadratic &p, const Quadratic &q) const;
  [[nodiscard]] static bool is_zero(const Quadratic &p) { return p.a.is_zero() && p.b.is_zero(); }
  [[nodiscard]] int sign(const Quadratic &p) const;

private:
  Integer delta_;
};

// σ₁² of m, exactly in Q(√δ) where it has degree at most 2 over Q (δ = 1 where it is rational); otherwise `bound`, a
// rational A ≥ σ₁ with A < σ₁·(1 + 2^−τ), τ the budget's (Budget::tau), whose square is `squared`.
struct SquaredNorm {
  Integer delta;
  Quadratic squared;
  std::optional<Rational> bound;
};
// m's rows, all of one length; error.misuse for a ragged or empty m, error.domain (undecided) where no ball separates
// the roots of two factors. Its work (the characteristic polynomial, its factors, their roots' balls) charged to ctx's
// meter.
std::expected<SquaredNorm, Error> squared_norm(const Context &ctx, const std::vector<std::vector<Rational>> &m);
// The same for diag(√r)·m·diag(√c), r and c positive rationals, one per row and per column (error.misuse otherwise):
// the squares of a scaling by square roots, as a fused sum's core has (its per-component bases' norms). σ₁² is the
// largest root of the characteristic polynomial of diag(c)·mᵀ·diag(r)·m, similar to BᵀB.
std::expected<SquaredNorm, Error> squared_norm(const Context &ctx, const std::vector<std::vector<Rational>> &m,
                                               const std::vector<Rational> &row_squares,
                                               const std::vector<Rational> &col_squares);

// A block of Mᵀ diag(row_squares) M with its original column numbers. For example, two columns that
// never appear together, directly or through other columns of a row, belong to separate blocks.
struct GramBlock {
  std::vector<std::size_t> columns;
  std::vector<std::vector<Rational>> entries;
};
// With column scales, also preflight the ensuing norm computation from support and single diagonal terms.
std::expected<std::vector<GramBlock>, Error> gram_blocks(const Context &ctx,
                                                         const std::vector<std::vector<Rational>> &matrix,
                                                         std::span<const Rational> row_squares,
                                                         std::span<const Rational> norm_col_squares);

// σ₁² of the matrix whose Gram matrix is given by the blocks, with the scales of its columns still to apply.
std::expected<SquaredNorm, Error> squared_norm(const Context &ctx, std::span<const GramBlock> blocks,
                                               std::span<const Rational> col_squares);

// The largest eigenvalue λ of a symmetric s (positive semidefinite, for a Gram matrix): exactly in Q(√δ) where it has
// degree at most 2 over Q (`exact`, δ = 1 where it is rational), and always `sqrt_bound`, a rational A ≥ √λ with
// A < √λ·(1 + 2^−τ) (τ the budget's), so that A² ≥ λ: the certificate that the vectors of a Gram matrix have a stack of
// norm at most A. Where λ is a rational square, A is √λ (0 where λ is 0).
struct TopEigenvalue {
  Integer delta;
  std::optional<Quadratic> exact;
  Rational sqrt_bound;
};
// s square and symmetric (error.misuse otherwise, and where its largest eigenvalue is negative), error.domain
// (undecided) where no ball separates the roots of two factors. Its work charged to ctx's meter as squared_norm's is.
std::expected<TopEigenvalue, Error> largest_eigenvalue(const Context &ctx, const std::vector<std::vector<Rational>> &s);

// LDLᵀ of a symmetric s over `field`, without pivoting: s = L·D·Lᵀ, L unit lower triangular (`l[i][k]` for k < i), D
// diagonal. Where a pivot is 0, the Schur complement's column under it must be 0, as it is for a positive
// semidefinite s. nullopt where s is not one: a negative pivot, or a zero pivot over a nonzero column.
struct Ldl {
  std::vector<std::vector<Quadratic>> l;
  std::vector<Quadratic> d;
};
std::expected<std::optional<Ldl>, Error> ldl(const Context &ctx, const QuadraticField &field,
                                             const std::vector<std::vector<Quadratic>> &s);

} // namespace marble::math
