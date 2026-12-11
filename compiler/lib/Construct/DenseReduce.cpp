// The dense construction's exact reduction (Dense.h): two-level rotations take V to [I; 0]. A rotation by φ on the
// pair (lo, hi) maps them to (c·lo − s·hi, s·lo + c·hi), c = cos φ, s = sin φ; to move the entry onto its parent, take
// φ = atan2(Y, X), with (X, Y) = (lo, −hi) when the parent is lo and (hi, lo) when it is hi: the parent then holds
// ρ = √(X² + Y²) ≥ 0 and the other 0, and both are set to those values. atan2 needs only one decided sign:
// arcsin(Y/ρ) where X is decided positive, π − arcsin(Y/ρ) where X is decided negative, either where |Y| < |X| is
// decided (arccos is ill-conditioned there); else sign(Y)·arccos(X/ρ) where Y's sign is decided (the two branches at
// Y = 0 differ by 2π in φ, 4π in the angle, the same Ry). An entry decided 0 moves nothing. Column j ends at ±1 on
// row j and 0 elsewhere: its finished rows (those of the columns reduced before it) are 0 by orthogonality to those
// columns, and its row j in the later columns is 0 for the same reason. So each set entry is the exact value of the
// expression it replaces.

#include "Construct/DenseTree.h"

#include "marble/Circuit/Qasm.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/Sorting.h"
#include "marble/math/Vectors.h"
#include <algorithm>
#include <cassert>
#include <numeric>

namespace marble::construct {
namespace {

using math::Truth;
using math::XId;

using Entries = std::vector<std::vector<XId>>; // rows × columns

// The pair of rows (low, high) turned by the rotation of cosine c and sine s on the columns not done:
// (c·low − s·high, s·low + c·high), each entry as an exact value.
void turnPair(math::ExactExprs &x, Entries &v, std::uint64_t low, std::uint64_t high, XId c, XId s,
              const std::vector<bool> &done) {
  for (std::uint64_t col = 0; col < done.size(); ++col) {
    if (!done[col]) {
      const XId l = v[low][col];
      const XId h = v[high][col];
      v[low][col] = x.sub(x.mul(c, l), x.mul(s, h));
      v[high][col] = x.add(x.mul(s, l), x.mul(c, h));
    }
  }
}

// Row j at its column's end: 1 there, 0 on the columns not done (nothing reads row j after).
void finishRow(Entries &v, std::uint64_t j, XId one, XId zero, const std::vector<bool> &done) {
  v[j][j] = one;
  for (std::uint64_t col = 0; col < done.size(); ++col) {
    if (!done[col]) {
      v[j][col] = zero;
    }
  }
}

// The reduction over exact expressions: each rotation's cosine and sine are quotients by ρ, so a column's entries gain
// one radical per rotation (DenseScaled.cpp's do not).
class Values {
public:
  static constexpr bool phased = false; // real entries, read by their signs

  Values(math::ExactExprs &x, Entries v)
      : x_(&x), v_(std::move(v)), zero_(x.number(math::Rational(0))), one_(x.number(math::Rational(1))) {}

  [[nodiscard]] std::uint64_t columns() const { return v_.empty() ? 0 : v_.front().size(); }
  [[nodiscard]] bool zero(std::uint64_t r, std::uint64_t c) const { return decidedZero(*x_, v_[r][c]); }
  [[nodiscard]] std::optional<int> sign(std::uint64_t r, std::uint64_t c) const {
    const Truth isZero = x_->is_zero(v_[r][c]);
    if (isZero != Truth::no) {
      return isZero == Truth::yes ? std::optional(0) : std::nullopt;
    }
    const Truth negative = x_->less(v_[r][c], zero_);
    return negative == Truth::unknown ? std::nullopt : std::optional(negative == Truth::yes ? -1 : 1);
  }
  [[nodiscard]] bool smaller(std::uint64_t a, std::uint64_t b, std::uint64_t c) const {
    return x_->less(x_->mul(v_[a][c], v_[a][c]), x_->mul(v_[b][c], v_[b][c])) == Truth::yes;
  }
  [[nodiscard]] std::pair<XId, XId> unit(std::uint64_t lo, std::uint64_t hi, std::uint64_t j, bool toLo) const {
    const auto [px, py, rho] = pair(lo, hi, j, toLo);
    return {x_->quotient(px, rho), x_->quotient(py, rho)};
  }
  void rotate(std::uint64_t lo, std::uint64_t hi, std::uint64_t j, bool toLo, const std::vector<bool> &done) {
    const auto [px, py, rho] = pair(lo, hi, j, toLo);
    turnPair(*x_, v_, lo, hi, x_->quotient(px, rho), x_->quotient(py, rho), done);
    v_[toLo ? lo : hi][j] = rho;
    v_[toLo ? hi : lo][j] = zero_;
  }
  void negate(std::uint64_t r, const std::vector<bool> &done) {
    for (std::uint64_t col = 0; col < done.size(); ++col) {
      if (!done[col]) {
        v_[r][col] = x_->neg(v_[r][col]);
      }
    }
  }
  [[nodiscard]] static std::optional<select::UnfinishedReason> stopReason() { return std::nullopt; }
  void finish(std::uint64_t j, const std::vector<bool> &done) { finishRow(v_, j, one_, zero_, done); }

private:
  // The rotation's (X, Y, ρ) for column j's pair, as in the file comment: ρ = √(X² + Y²), the Givens rotation's own
  // identity on two real values, its premise the math library's answer that every entry of V is real (reduce),
  // asked once of V rather than of each pair, which would decide realness at every rotation.
  [[nodiscard]] std::array<XId, 3> pair(std::uint64_t lo, std::uint64_t hi, std::uint64_t j, bool toLo) const {
    const XId px = toLo ? v_[lo][j] : v_[hi][j];
    const XId py = toLo ? x_->neg(v_[hi][j]) : v_[lo][j];
    return {px, py, x_->sqrt(x_->add(x_->mul(px, px), x_->mul(py, py)))};
  }

  math::ExactExprs *x_;
  Entries v_;
  XId zero_;
  XId one_;
};

// An entry of a pair's row updated in one column: four products and two sums of exact values built and interned,
// about 100 ns beside what the nodes' numbers charge themselves; what a complex reduction charges for each.
constexpr std::uint64_t kEntryUpdateOps = math::kStepOps / 4;

// The reduction over exact values that may be complex (a change of basis of complex vectors, OrthogonalSum.h). Before
// each rotation the pair's entries in the column are given one phase: Rz(δ) on the pair, δ = arg ⟨v_hi, v_lo⟩ the angle
// between them, where they are not decided to have one phase or opposite ones (then δ is 0 or π and no Rz is needed).
// They are then one phase u times real values (the parent's |v|, the child's ±|v|), and the Ry is the real one of those
// values, the parent left at u·ρ. The column's last entry, e^(iψ) on row j, is then taken to 1 by an Rz on row j and a
// partner. No entry is taken for real: what is read is a modulus, an argument, or the sign of a value decided real.
// Each row update is charged to the meter before it is done; a refusal stops the reduction (stopped()).
// Example: the column (1, i)/√2 takes Rz(−π/2) on its pair (δ = arg(conj(i)·1) = −π/2; the entries become
// e^(iπ/4)·(1, 1)/√2), Ry(−π/2) onto row 0 (e^(iπ/4) there), and Rz(π/2) on rows 0 and 1, which leaves 1.
class PhasedValues {
public:
  static constexpr bool phased = true;

  PhasedValues(math::ExactExprs &x, Entries v)
      : x_(&x), v_(std::move(v)), zero_(x.number(math::Rational(0))), one_(x.number(math::Rational(1))),
        half_(x.number(*math::Rational::fraction(math::Integer(1), math::Integer(2)))) {}

  [[nodiscard]] std::uint64_t columns() const { return v_.empty() ? 0 : v_.front().size(); }
  [[nodiscard]] bool zero(std::uint64_t r, std::uint64_t c) const { return decidedZero(*x_, v_[r][c]); }

  std::optional<tree::PairInOnePhase> align(std::uint64_t low, std::uint64_t high, std::uint64_t column, bool ontoLow,
                                            const std::vector<bool> &done) {
    const std::uint64_t parent = ontoLow ? low : high;
    const std::uint64_t child = ontoLow ? high : low;
    const Truth parentIsZero = x_->is_zero(v_[parent][column]);
    if (parentIsZero == Truth::unknown || x_->is_zero(v_[child][column]) != Truth::no) {
      return std::nullopt; // a modulus or an argument of a value that may be 0 is not read
    }
    const bool parentZero = parentIsZero == Truth::yes;
    tree::PairInOnePhase out{.low = low, .high = high, .column = column, .ontoLow = ontoLow};
    int childSign = 1; // the child's real value against the parent's phase
    if (!parentZero) {
      // ⟨v_high, v_low⟩ = |v_low|·|v_high|·e^(iδ)
      const XId overlap = math::inner_product(*x_, std::span(&v_[high][column], 1), std::span(&v_[low][column], 1));
      if (const std::optional<int> sign = realSign(overlap)) {
        childSign = *sign;
      } else {
        out.turn = x_->arg(overlap); // Rz(δ): low times e^(−iδ/2), high times e^(iδ/2), one phase after
        const XId halfTurn = x_->mul(half_, *out.turn);
        if (!multiply(low, phase(x_->neg(halfTurn)), column, done) || !multiply(high, phase(halfTurn), column, done)) {
          return std::nullopt;
        }
      }
    }
    const XId parentModulus = parentZero ? zero_ : x_->abs(v_[parent][column]);
    const XId childModulus = x_->abs(v_[child][column]);
    const XId childValue = childSign < 0 ? x_->neg(childModulus) : childModulus;
    // (X, Y) as the real reduction reads a pair (DenseTree.h's unit): X the parent's real value, Y the child's, negated
    // where the parent is the low row
    const XId along = parentModulus;
    const XId across = ontoLow ? x_->neg(childValue) : childValue;
    out.radius = x_->sqrt(math::squared_norm(*x_, std::array{along, across}));
    out.phase =
        parentZero ? x_->quotient(v_[child][column], childModulus) : x_->quotient(v_[parent][column], parentModulus);
    out.cosineAndSine = {x_->quotient(along, out.radius), x_->quotient(across, out.radius)};
    out.cosineSign = parentZero ? 0 : 1;
    out.sineSign = ontoLow ? -childSign : childSign;
    out.steep = !parentZero && x_->less(childModulus, parentModulus) == Truth::yes;
    return out;
  }
  void rotate(const tree::PairInOnePhase &pair, const std::vector<bool> &done) {
    if (!charge(done)) {
      return;
    }
    turnPair(*x_, v_, pair.low, pair.high, pair.cosineAndSine.first, pair.cosineAndSine.second, done);
    v_[pair.ontoLow ? pair.low : pair.high][pair.column] = x_->mul(pair.radius, pair.phase);
    v_[pair.ontoLow ? pair.high : pair.low][pair.column] = zero_;
  }
  // ψ where row j's entry is e^(iψ) (ψ decided 0 where it is 1); nullopt where the entry is not decided nonzero.
  [[nodiscard]] std::optional<XId> phaseOfLastEntry(std::uint64_t j) {
    if (x_->is_zero(v_[j][j]) != Truth::no) {
      return std::nullopt;
    }
    return x_->arg(v_[j][j]);
  }
  void turnRow(std::uint64_t j, std::uint64_t partner, XId psi, const std::vector<bool> &done) {
    static_cast<void>(multiply(j, phase(x_->neg(psi)), std::nullopt, done) && // its column j's entry 1 (finish)
                      multiply(partner, phase(psi), std::nullopt, done));     // its column j's entry 0
  }
  [[nodiscard]] std::optional<select::UnfinishedReason> stopReason() const {
    return stopped_ ? std::optional(select::UnfinishedReason::budget) : std::nullopt;
  }
  void finish(std::uint64_t j, const std::vector<bool> &done) { finishRow(v_, j, one_, zero_, done); }

private:
  // e^(i·angle)
  XId phase(XId angle) { return x_->exp(x_->mul(x_->imag(), angle)); }
  // The update of a row's entries on the columns not done (and one more), charged before it; false, and stopped
  // from here, where the meter refuses it (or refused before: its refusal is sticky).
  bool charge(const std::vector<bool> &done, std::uint64_t more = 0) {
    const auto left = static_cast<std::uint64_t>(std::ranges::count(done, false)) + more;
    stopped_ = stopped_ || !x_->context()
                                .spend_ops(math::SaturatingCount(left) * kEntryUpdateOps, "a complex change of basis")
                                .has_value();
    return !stopped_;
  }
  // Row r times `factor` on the columns not done, and on column `also`; false where the meter refuses it.
  bool multiply(std::uint64_t r, XId factor, std::optional<std::uint64_t> also, const std::vector<bool> &done) {
    if (!charge(done, also.has_value() ? 1 : 0)) {
      return false;
    }
    for (std::uint64_t col = 0; col < done.size(); ++col) {
      if (!done[col] || col == also) {
        if (!math::check_for_compilation_stop(x_->context())) {
          stopped_ = true;
          return false;
        }
        v_[r][col] = x_->mul(factor, v_[r][col]);
      }
    }
    return true;
  }
  // The sign of a value decided real and not 0; none otherwise.
  std::optional<int> realSign(XId value) {
    if (x_->is_real(value) != Truth::yes || x_->is_zero(value) != Truth::no) {
      return std::nullopt;
    }
    const Truth negative = x_->less(value, zero_);
    return negative == Truth::unknown ? std::nullopt : std::optional(negative == Truth::yes ? -1 : 1);
  }

  math::ExactExprs *x_;
  Entries v_;
  XId zero_;
  XId one_;
  XId half_;
  bool stopped_ = false;
};

} // namespace

namespace tree {

std::pair<std::vector<std::uint64_t>, std::vector<std::uint64_t>> tree(std::uint64_t j, unsigned d,
                                                                       const std::vector<bool> &finished) {
  const std::uint64_t rows = std::uint64_t{1} << d;
  std::vector<std::uint64_t> order{j};
  std::vector<std::uint64_t> parent(rows, rows);
  parent[j] = j;
  for (std::size_t k = 0; k < order.size(); ++k) {
    for (unsigned bit = 0; bit < d; ++bit) {
      const std::uint64_t next = order[k] ^ (std::uint64_t{1} << bit);
      if (!finished[next] && parent[next] == rows) {
        parent[next] = order[k];
        order.push_back(next);
      }
    }
  }
  return {std::move(order), std::move(parent)};
}

std::optional<XId> atan2(math::ExactExprs &x, std::pair<XId, XId> unit, std::optional<int> sy, std::optional<int> sx,
                         bool steep) {
  // Where both forms serve, take the better conditioned: arcsin(Y/ρ) where |Y| < |X|, since arccos near ±1 loses its
  // digits in IEEE arithmetic.
  if (sy.has_value() && *sy != 0 && !steep) {
    const XId a = x.acos(unit.first);
    return *sy > 0 ? a : x.neg(a);
  }
  if (!sx.has_value() || *sx == 0) {
    return std::nullopt;
  }
  const XId half = x.mul(x.number(*math::Rational::fraction(math::Integer(1), math::Integer(2))), x.pi());
  const XId asin = x.sub(half, x.acos(unit.second));
  return *sx > 0 ? asin : x.sub(x.pi(), asin);
}

std::optional<unsigned> partnerBit(std::uint64_t j, unsigned d, const std::vector<bool> &finished) {
  const unsigned top = d - 1;
  const unsigned preferred = ((j >> top) & 1U) == 0 ? top : static_cast<unsigned>(std::countr_one(j));
  if (preferred < d && !finished[j | (std::uint64_t{1} << preferred)]) {
    return preferred;
  }
  for (unsigned b = 0; b < d; ++b) {
    if (!finished[j ^ (std::uint64_t{1} << b)]) {
      return b;
    }
  }
  return std::nullopt;
}

std::expected<std::vector<TwoLevel>, select::UnfinishedReason> ordered(const std::vector<std::uint64_t> &entries,
                                                                       bool sparsest, const Run &run) {
  std::vector<std::uint64_t> natural(entries.size());
  std::ranges::iota(natural, std::uint64_t{0});
  std::expected<std::vector<TwoLevel>, select::UnfinishedReason> out = run(natural);
  if (!sparsest) {
    return out;
  }
  // Also try the sparsest columns first: a column of k entries takes k − 1 rotations when no earlier one has spread
  // it, so a basis whose two sides share a sparse vector shares its rotations. Keep the order with fewer rotations,
  // the natural one at a tie.
  std::vector<std::uint64_t> order = natural;
  marble::sort(order, {}, [&](std::uint64_t j) { return entries[j]; });
  if (order != natural) {
    std::expected<std::vector<TwoLevel>, select::UnfinishedReason> other = run(order);
    if (other.has_value() && (!out.has_value() || other->size() < out->size())) {
      return other;
    }
  }
  return out;
}

std::expected<std::vector<TwoLevel>, select::UnfinishedReason> reduceValues(math::ExactExprs &x,
                                                                            std::vector<std::vector<XId>> v, unsigned d,
                                                                            const std::vector<std::uint64_t> &order) {
  Values values(x, std::move(v));
  return reduceInOrder(x, values, d, order);
}

} // namespace tree

bool decidedZero(math::ExactExprs &x, XId e) { return e == x.number(math::Rational(0)) || x.is_zero(e) == Truth::yes; }

std::expected<std::vector<TwoLevel>, select::UnfinishedReason>
reduce(math::ExactExprs &x, std::vector<std::vector<XId>> v, unsigned d, bool sparsest) {
  if (d == 0) {
    return std::vector<TwoLevel>{}; // one row: nothing to move
  }
  const std::uint64_t columns = v.empty() ? 0 : v.front().size();
  std::vector<std::uint64_t> entries(columns, 0);
  // An entry decided not real takes the phases' reduction; every other V (real, or of an entry whose realness is not
  // decided) the real one, Ry rotations alone, each angle read from the pair's signs:
  // the real one declines a sign it cannot decide.
  bool complex = false;
  for (const std::vector<XId> &row : v) {
    for (std::uint64_t j = 0; j < columns; ++j) {
      entries[j] += decidedZero(x, row[j]) ? 0 : 1;
    }
    complex = complex || math::is_real(x, row) == Truth::no;
  }
  return tree::ordered(entries, sparsest, [&](const std::vector<std::uint64_t> &order) {
    if (!complex) {
      return tree::reduceValues(x, v, d, order);
    }
    PhasedValues phased(x, v);
    std::expected<std::vector<TwoLevel>, select::UnfinishedReason> out = tree::reduceInOrder(x, phased, d, order);
    // a complex column's angles are arguments of the values it reaches: each one a file writes, either way round (a
    // change of basis is written as it is or inverted), or the list is left to another construction
    const auto writable = [&](const TwoLevel &r) {
      return circuit::writable(x, r.angle, true) && circuit::writable(x, x.neg(r.angle), true);
    };
    if (!out.has_value())
      return out;
    if (!std::ranges::all_of(*out, writable)) {
      return std::expected<std::vector<TwoLevel>, select::UnfinishedReason>(std::unexpected(
          x.context().meter_refused() ? select::UnfinishedReason::budget : select::UnfinishedReason::unwritableAngle));
    }
    return out;
  });
}

} // namespace marble::construct
