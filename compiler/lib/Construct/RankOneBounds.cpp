// Lower bounds from the two factors of a rank-one realization. Only the sign and
// bit lengths of each rational are read, before the outer product is evaluated.
#include "Construct/FixedStateBounds.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>

#include "marble/math/RealBall.h"
#include <bit>

namespace marble::construct {
namespace {

using math::RealBall;
constexpr long kPrecision = std::numeric_limits<std::uint64_t>::digits;

RealBall powerOfTwo(long exponent) {
  RealBall value;
  arb_one(value.raw());
  arb_mul_2exp_si(value.raw(), value.raw(), exponent);
  return value;
}

// Keep the two positive endpoints apart in products and quotients. Midpoint-radius
// multiplication of two wide balls can enclose zero even when both lower endpoints are positive.
struct Magnitude {
  RealBall lower;
  RealBall upper;
  [[nodiscard]] Magnitude add(const Magnitude &other) const {
    return {.lower = lower.add(other.lower, kPrecision), .upper = upper.add(other.upper, kPrecision)};
  }
  [[nodiscard]] Magnitude mul(const Magnitude &other) const {
    return {.lower = lower.mul(other.lower, kPrecision), .upper = upper.mul(other.upper, kPrecision)};
  }
};

bool zero(const Magnitude &q) { return arb_is_zero(q.upper.raw()) != 0; }

std::optional<std::vector<Magnitude>> squaredMagnitudes(const math::ExactExprs &exact, llvm::ArrayRef<math::XId> factor,
                                                        std::size_t codes) {
  if (factor.empty()) {
    return std::vector(
        codes, Magnitude{.lower = powerOfTwo(0),
                         .upper = powerOfTwo(0)}); // the caller has checked that the uniform state has no padding
  }
  std::vector<Magnitude> result;
  result.reserve(factor.size());
  for (const math::XId id : factor) {
    const auto &node = exact.node(id);
    if (node.op != math::XOp::number) {
      return std::nullopt;
    }
    Magnitude &square = result.emplace_back();
    if (!node.number.is_zero()) {
      const auto exponent =
          static_cast<long>(node.number.numerator_bits()) - static_cast<long>(node.number.denominator_bits());
      square = {.lower = powerOfTwo(2 * exponent - 2), .upper = powerOfTwo(2 * exponent + 2)};
    }
  }
  return result;
}

Magnitude sum(llvm::ArrayRef<Magnitude> squares) {
  Magnitude total;
  for (const Magnitude &square : squares) {
    total = total.add(square);
  }
  return total;
}

bool distinct(const Magnitude &left, const Magnitude &right) {
  return arb_lt(left.upper.raw(), right.lower.raw()) != 0 || arb_lt(right.upper.raw(), left.lower.raw()) != 0;
}

std::uint64_t denseTurns(llvm::ArrayRef<Magnitude> rows, llvm::ArrayRef<Magnitude> columns) {
  if (rows.size() == 1) {
    // For V completing a single row w with norm 1, column j before its turn has
    // at most two coordinates: a carrier in the span of the top row and
    // previous completion rows, and its fresh completion row. Their squared
    // magnitudes are w_j²/S_j and S_{j+1}/S_j, where S_j = Σ_{k≥j} w_k².
    // This follows by successive elimination of the rank-one complement I − wwᵀ.
    Magnitude suffix;
    std::uint64_t generic = 0;
    for (const Magnitude &square : llvm::reverse(columns)) {
      generic += !zero(square) && !zero(suffix) && distinct(square, suffix) ? 1U : 0U;
      suffix = suffix.add(square);
    }
    return generic;
  }
  if (zero(columns.front())) {
    return 0;
  }
  // The first column's bottom half has at most its first completion row
  // (the complement factor is upper triangular). In the top rows' units its
  // square is ||u||²·Σ_{j>0} v_j²/v_0². The reduction merges each row with
  // the suffix below it. A nonzero unequal pair has angle off the π/4 grid
  // after the controlled Ry is split into two half-angle rotations.
  const auto product = sum(rows).mul(sum(columns.drop_front()));
  const auto lower = product.lower.div(columns.front().upper, kPrecision);
  const auto upper = product.upper.div(columns.front().lower, kPrecision);
  if (!lower || !upper) {
    return 0;
  }
  Magnitude suffix{.lower = *lower, .upper = *upper};
  std::uint64_t generic = 0;
  for (const Magnitude &square : llvm::reverse(rows)) {
    generic += !zero(square) && !zero(suffix) && distinct(square, suffix) ? 1U : 0U;
    suffix = suffix.add(square);
  }
  return generic;
}

// A rank-one matrix uvᵀ invariant under an involution has |Pu| = |u|
// and |Pv| = |v|. Distinct pairs of magnitudes rule out every nonidentity
// involution, so compression would use the untransformed bases.
bool noSymmetry(const math::ExactExprs &exact, llvm::ArrayRef<math::XId> rows, llvm::ArrayRef<math::XId> columns) {
  // Equal absolute rational values have the same reduced numerator and denominator bit lengths.
  // Distinct signatures suffice. A collision leaves the exact compression available.
  llvm::DenseSet<std::pair<std::int64_t, std::int64_t>> seen;
  const auto exponent = [&](math::XId value) {
    const auto &q = exact.node(value).number;
    return static_cast<std::int64_t>(q.numerator_bits()) - static_cast<std::int64_t>(q.denominator_bits());
  };
  for (auto [row, col] : llvm::zip_equal(rows, columns)) {
    if (!seen.insert({exponent(row), exponent(col)}).second) {
      return false;
    }
  }
  return true;
}

std::optional<std::uint64_t> frameTurns(std::vector<Magnitude> squares, unsigned width) {
  // Full support means every bit is active. Show that no bit can be factored
  // out by checking that at least two of its pairs have distinct ratios.
  if (width < 2 || std::ranges::any_of(squares, zero)) {
    return std::nullopt;
  }
  for (unsigned q = 0; q < width; ++q) {
    const auto bit = std::size_t{1} << q;
    // The face spanned by this bit and its neighbour witnesses unequal ratios.
    // An inconclusive face leaves the exact factor test in the frame available.
    const auto other = std::size_t{1} << ((q + 1) % width);
    if (!distinct(squares[other].mul(squares[bit]), squares[other | bit].mul(squares[0]))) {
      return std::nullopt;
    }
  }
  // The frame's BFS from zero sets bits from low to high. Each child's
  // parent clears its highest bit. Descending codes fold each parent's
  // children in the same order as reverse BFS, in one visit per edge.
  std::uint64_t generic = 0;
  for (std::size_t child = squares.size(); --child > 0;) {
    auto &onto = squares[child ^ std::bit_floor(child)];
    generic += distinct(onto, squares[child]) ? 1U : 0U;
    onto = onto.add(squares[child]);
  }
  return generic;
}

} // namespace

std::optional<select::Inventory> rankOneDenseFloor(math::ExactExprs &exact, const Leaf &leaf,
                                                   const DenseWidths &widths) {
  const auto &factors = leaf.fixedStateFactors;
  if (!factors || !exact.closed(leaf.alpha)) {
    return std::nullopt;
  }
  const auto rows = squaredMagnitudes(exact, factors->rows, std::size_t{1} << widths.rows);
  const auto columns = squaredMagnitudes(exact, factors->columns, std::size_t{1} << widths.cols);
  if (!rows || !columns) {
    return std::nullopt;
  }
  const auto generic = denseTurns(*rows, *columns);
  if (generic == 0) {
    return std::nullopt;
  }
  const auto support = static_cast<std::uint64_t>(std::ranges::count_if(*rows, [](const auto &q) { return !zero(q); }));
  return rotationFloor(exact, std::max(widths.rows, widths.cols), widths.bits + 1 - std::max(widths.rows, widths.cols),
                       widths.bits, std::max(support - 1, generic), generic);
}

std::optional<select::Inventory> rankOneCompressionFloor(math::ExactExprs &exact, const Leaf &leaf, unsigned width) {
  const auto &factors = leaf.fixedStateFactors;
  if (!factors || factors->rows.empty() || factors->columns.empty() || !exact.closed(leaf.alpha)) {
    return std::nullopt;
  }
  auto rows = squaredMagnitudes(exact, factors->rows, std::size_t{1} << width);
  auto columns = squaredMagnitudes(exact, factors->columns, std::size_t{1} << width);
  if (!rows || !columns || !noSymmetry(exact, factors->rows, factors->columns)) {
    return std::nullopt;
  }
  const auto left = frameTurns(*std::move(rows), width);
  const auto right = frameTurns(*std::move(columns), width);
  if (!left || !right) {
    return std::nullopt;
  }
  // There is one rank-one window, with no residue (a second column).
  // Both frames have at least width − 1 controls per turn and the
  // compression holds at least its scaling qubit and dense ancilla.
  return rotationFloor(exact, width, 2, width - 1, 2 * ((std::uint64_t{1} << width) - 1), *left + *right);
}

} // namespace marble::construct
