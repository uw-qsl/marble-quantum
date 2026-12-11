// The dense reduction over V held by row and column scales (Dense.h's ScaledColumns): entry (r, c) = √s_r·√t_c·k_rc
// with s, t and k rational, so a rotation updates rationals instead of compounding radicals.
// The rotation of DenseTree.h on the pair (p the parent, q the other) by column j's (e_p, e_q)/ρ takes a column's
// (x_p, x_q) to ((e_p·x_p + e_q·x_q)/ρ, (e_p·x_q − e_q·x_p)/ρ); with e = √s·√t·k and ρ = √t_j·√N,
// N = s_p·k_pj² + s_q·k_qj², these are √t_c·(s_p·k_pj·k_pc + s_q·k_qj·k_qc)/√N and √t_c·√(s_p·s_q)·(k_pj·k_qc −
// k_qj·k_pc)/√N: the parent's scale is 1/N, the other's s_p·s_q/N, and their k stay rational (column j's become N and
// 0). Each row is then divided by its first nonzero k's modulus μ and its scale multiplied by μ², the entries' values
// kept; a row all 0 takes the scale 1 (any serves). So a row's numbers depend on its entries' values alone.

#include <algorithm>
#include <bit>
#include <format>
#include <limits>

#include "Construct/DenseTree.h"
#include "Construct/Rationals.h"
#include "marble/math/Vectors.h"
#include "llvm/Support/ErrorHandling.h"

namespace marble::construct {
namespace {

using math::Rational;
using math::XId;

// p / q for a q known to be nonzero (a pair's N where its moved entry is nonzero, a row's pivot).
Rational over(const Rational &p, const Rational &q) {
  std::expected<Rational, math::Error> out = math::divide(p, q);
  if (!out.has_value()) {
    // Parents have positive scales and a pair includes a nonzero entry, or normalization has found a nonzero pivot.
    llvm_unreachable("a scaled reduction uses a nonzero divisor");
  }
  return *std::move(out);
}

class Scaled {
public:
  static constexpr bool phased = false; // real entries, read by their signs

  Scaled(math::ExactExprs &x, ScaledColumns v, std::uint64_t limit) : x_(&x), v_(std::move(v)), limit_(limit) {}

  [[nodiscard]] std::uint64_t columns() const { return v_.cols.size(); }
  [[nodiscard]] bool zero(std::uint64_t r, std::uint64_t c) const { return v_.k[r][c].is_zero(); }
  [[nodiscard]] std::optional<int> sign(std::uint64_t r, std::uint64_t c) const { return v_.k[r][c].sign(); }
  // Compares s·k²: the column's scale is common to both and drops out.
  [[nodiscard]] bool smaller(std::uint64_t a, std::uint64_t b, std::uint64_t c) const {
    return square(a, c) < square(b, c);
  }
  [[nodiscard]] std::pair<XId, XId> unit(std::uint64_t lo, std::uint64_t hi, std::uint64_t j, bool toLo) const {
    const Rational n = square(lo, j) + square(hi, j);
    const auto value = [&](std::uint64_t r) { // e_r/ρ = k·√(s/N)
      return x_->mul(x_->number(v_.k[r][j]), x_->sqrt(x_->number(over(v_.rows[r], n))));
    };
    const XId l = value(lo);
    const XId h = value(hi);
    return toLo ? std::pair{l, x_->neg(h)} : std::pair{h, l};
  }
  void rotate(std::uint64_t lo, std::uint64_t hi, std::uint64_t j, bool toLo, const std::vector<bool> &done) {
    const std::uint64_t p = toLo ? lo : hi;
    const std::uint64_t q = toLo ? hi : lo;
    // Charge the work first, at the pair's sizes: two products per k of each row and its scale, a division per k.
    const std::uint64_t size = std::max(rowBits(p), rowBits(q));
    if (!x_->context()
             .spend_products(math::SaturatingCount(6) * done.size(), size, size, "a reduction by its scales")
             .has_value()) {
      refused_ = true;
      return;
    }
    const Rational n = square(p, j) + square(q, j);
    const Rational ep = v_.k[p][j];
    const Rational eq = v_.k[q][j];
    const Rational wp = v_.rows[p] * ep; // s_p·k_pj
    const Rational wq = v_.rows[q] * eq;
    for (std::uint64_t c = 0; c < done.size(); ++c) {
      if (!done[c] || c == j) {
        const Rational kp = v_.k[p][c];
        const Rational kq = v_.k[q][c];
        v_.k[p][c] = (wp * kp) + (wq * kq);
        v_.k[q][c] = (ep * kq) - (eq * kp);
      }
    }
    v_.rows[q] = over(v_.rows[p] * v_.rows[q], n);
    v_.rows[p] = over(Rational(1), n);
    normalize(p);
    normalize(q);
    past_ = rowBits(p) > limit_ || rowBits(q) > limit_;
  }
  [[nodiscard]] std::optional<select::UnfinishedReason> stopReason() const {
    if (refused_)
      return select::UnfinishedReason::budget;
    if (past_)
      return select::UnfinishedReason::numberLimit;
    return std::nullopt;
  }
  [[nodiscard]] bool past() const { return past_; }
  [[nodiscard]] bool refused() const { return refused_; }
  void negate(std::uint64_t r, const std::vector<bool> &done) {
    for (std::uint64_t c = 0; c < done.size(); ++c) {
      if (!done[c]) {
        v_.k[r][c] = Rational(0) - v_.k[r][c];
      }
    }
  }
  void finish(std::uint64_t j, const std::vector<bool> &done) {
    for (std::uint64_t c = 0; c < done.size(); ++c) {
      if (!done[c]) {
        v_.k[j][c] = Rational(0);
      }
    }
  }

private:
  [[nodiscard]] Rational square(std::uint64_t r, std::uint64_t c) const { return v_.rows[r] * v_.k[r][c] * v_.k[r][c]; }
  [[nodiscard]] std::uint64_t rowBits(std::uint64_t r) const {
    return std::max(bitsOf(v_.k[r]), v_.rows[r].numerator_bits() + v_.rows[r].denominator_bits());
  }
  void normalize(std::uint64_t r) {
    const auto pivot = std::ranges::find_if(v_.k[r], [](const Rational &e) { return !e.is_zero(); });
    if (pivot == v_.k[r].end()) {
      v_.rows[r] = Rational(1); // the row is 0: any scale serves
      return;
    }
    const Rational mu = pivot->sign() > 0 ? *pivot : Rational(0) - *pivot;
    for (Rational &e : v_.k[r]) {
      e = over(e, mu);
    }
    v_.rows[r] = v_.rows[r] * mu * mu;
  }

  math::ExactExprs *x_;
  ScaledColumns v_;
  std::uint64_t limit_;
  bool past_ = false;
  bool refused_ = false;
};

} // namespace

std::vector<std::vector<XId>> scaledValues(math::ExactExprs &x, const ScaledColumns &v) {
  std::vector<std::vector<XId>> out(v.k.size(), std::vector<XId>(v.cols.size()));
  for (std::size_t r = 0; r < v.k.size(); ++r) {
    for (std::size_t c = 0; c < v.cols.size(); ++c) {
      out[r][c] = x.mul(x.number(v.k[r][c]), x.sqrt(x.number(v.rows[r] * v.cols[c])));
    }
  }
  return out;
}

ScaledReduction reduce(math::ExactExprs &x, const ScaledColumns &v, unsigned d, bool sparsest, bool *byScales) {
  if (byScales != nullptr) {
    *byScales = true;
  }
  for (const auto &[axis, scales] : {std::pair("row", &v.rows), std::pair("column", &v.cols)}) {
    for (std::size_t i = 0; i < scales->size(); ++i) {
      if ((*scales)[i].sign() <= 0) {
        return std::unexpected(
            math::internal_error(std::format("The scale of {} {} must be positive", axis, i + 1)).error());
      }
    }
  }
  if (d == 0) {
    return std::vector<TwoLevel>{}; // one row: nothing to move
  }
  // The numbers' expected bound: n·(2B + bit_width(n)) bits for n columns of B bits, the Hadamard bound of a minor of
  // V's squares.
  std::uint64_t entry = std::max(bitsOf(v.rows), bitsOf(v.cols));
  std::vector<std::uint64_t> entries(v.cols.size(), 0);
  for (const std::vector<Rational> &row : v.k) {
    entry = std::max(entry, bitsOf(row));
    for (std::size_t c = 0; c < row.size(); ++c) {
      entries[c] += row[c].is_zero() ? 0 : 1;
    }
  }
  const std::uint64_t n = v.cols.size();
  const std::uint64_t limit = n * ((2 * entry) + static_cast<std::uint64_t>(std::bit_width(n)));
  return tree::ordered(entries, sparsest, [&](const std::vector<std::uint64_t> &order) {
    Scaled scaled(x, v, limit);
    std::expected<std::vector<TwoLevel>, select::UnfinishedReason> out = tree::reduceInOrder(x, scaled, d, order);
    if (!scaled.past()) {
      return scaled.refused() ? std::unexpected(select::UnfinishedReason::budget) : out;
    }
    // Past the bound, reduce by V's values, whose signs the decider's enclosures decide; where one is undecided,
    // by the scales again with no bound, the meter then the only limit.
    std::expected<std::vector<TwoLevel>, select::UnfinishedReason> values =
        tree::reduceValues(x, scaledValues(x, v), d, order);
    if (values.has_value()) {
      if (byScales != nullptr) {
        *byScales = false;
      }
      return values;
    }
    Scaled unbounded(x, v, std::numeric_limits<std::uint64_t>::max());
    out = tree::reduceInOrder(x, unbounded, d, order);
    return unbounded.refused() ? std::unexpected(select::UnfinishedReason::budget) : out;
  });
}

mlir::LogicalResult checkReduction(mlir::Location where, const ScaledReduction &result) {
  if (!result) {
    if (const auto *fault = std::get_if<math::Error>(&result.error())) {
      return reportInternalError(where, "reducing a scaled change of basis", *fault);
    }
  }
  return mlir::success();
}

std::optional<ScaledColumns> normalizedColumns(const math::ExactExprs &x, const std::vector<std::vector<XId>> &vectors,
                                               std::size_t rows) {
  ScaledColumns out{.rows = std::vector(rows, Rational(1)),
                    .cols = {},
                    .k = std::vector(rows, std::vector(vectors.size(), Rational(0)))};
  for (std::size_t j = 0; j < vectors.size(); ++j) {
    std::vector<Rational> column;
    column.reserve(vectors[j].size());
    for (std::size_t i = 0; i < vectors[j].size(); ++i) {
      const std::optional<Rational> e = x.rational(vectors[j][i]);
      if (!e.has_value()) {
        return std::nullopt;
      }
      out.k[i][j] = *e;
      column.push_back(*e);
    }
    std::expected<Rational, math::Error> norm = math::squared_norm(x.context(), column, "a change of basis's columns");
    if (!norm.has_value()) {
      return std::nullopt; // past the meter's work
    }
    std::expected<Rational, math::Error> scale = math::divide(Rational(1), *norm);
    if (!scale.has_value()) {
      return std::nullopt;
    }
    out.cols.push_back(*std::move(scale));
  }
  return out;
}

} // namespace marble::construct
