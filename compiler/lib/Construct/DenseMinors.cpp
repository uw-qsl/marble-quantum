// The reduction by minors (Dense.h's reduceByMinors): Givens rotations on consecutive rows take V =
// diag(√s)·K·diag(√t) over F = Q(√δ), with m = 2^d rows and n < m orthonormal columns, to the first n unit vectors.
// Column j is cleared by a chain: for p from z_j − 1 (z_j its last nonzero row in the frame of the rotations before)
// down to j, the rotation on rows (p, p + 1) moves the column's tail at p + 1 onto p. V itself is never rotated: every
// angle is read from its minors, so no number grows past the minors' bound. placeTurns then makes each turn's two rows
// one bit apart on the register by CNOTs that it keeps.
//   The lemma (tails): before column j, the frame's vectors at rows ≥ p span E_{t_j(p)} ∩ W_j^⊥, E_t the coordinates
//   ≥ t and W_j the span of the columns before j, where t_0(p) = p and t_{j+1}(q) = t_j(q − 1) for j < q ≤ z_j, t_j(q)
//   for q > z_j. So column j's tail norm from p is t_j·D′_t[j], t = t_j(p), D′_t the pivots of the LDLᵀ of KᵀSK on the
//   rows ≥ t: the truncated column's squared distance from the earlier columns', a ratio of V's minors.
//   Its coordinate at p is ε_p·N/√M: N = √(s_r·t_j)·N′_t[j] with r = t and N′_t = L′_t⁻¹ of row r's k (the column's
//   residual's entry at row r), M = 1 − s_r·Σ_{i<j} N′_t[i]²/D′_t[i] (row r's squared distance from the earlier
//   columns); ε_p ∈ {±1} the frame vector's orientation against row t_j(p): +1 at the start, then after column j
//   ε′_q = −ε_{q−1} for j < q < z_j and −sign(c_j[z_j])·ε_{z_j − 1} at q = z_j (the rotation's child takes its parent's
//   component along that row, negated, the child's own being 0 there). The circuit's own frame, each slot's row and
//   sign, is kept apart from ε: a sign fix (Ry(2π) on rows j and j + 1, where the column holds −1) negates two slots'
//   signs.
// The truncations' LDLᵀ come from rank-one updates, bottom up (one row's s·k·kᵀ a step, O(n²)). Exact checks guard the
// lemma: Gram(V) = I (the last LDLᵀ is I·diag(1/t)·I); t_j·D′(j) = 1; the tail norms do not increase; the frame's
// dimension m − p equals (m − t) − rank; c² = N²/M is the tail norms' difference. Independent checks in balls
// (DenseReplay.h) replay every rotation on V, compare each column's coordinates with their exact values before its
// chain, and require each reduced column to be e_j within 2^−128; then the placed program (placeTurns's CNOTs and
// rotations, the circuit as written) is replayed on V and certified the same, each written angle against its
// rotation's cosine and sine.

#include <algorithm>
#include <bit>
#include <format>
#include <numeric>

#include "Construct/Dense.h"
#include "Construct/DenseReplay.h"
#include "Construct/DenseTree.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/MatrixSupport.h"
#include "marble/math/RealBall.h"
#include "llvm/ADT/ArrayRef.h"

namespace marble::construct {
namespace {

using math::Quadratic;
using math::QuadraticField;
using math::Rational;
using math::RealBall;
using math::XId;

std::uint64_t bitsOf(const Quadratic &q) {
  return std::max<std::uint64_t>(
      {1, q.a.numerator_bits() + q.a.denominator_bits(), q.b.numerator_bits() + q.b.denominator_bits()});
}

// V's rows from t on (Gram′ = Σ_{r≥t} s_r·k_r·k_rᵀ, the column scales aside): its LDLᵀ's pivots, and row t's residual
// against the columns (L′⁻¹·k_t) with the running sums of its squared projections. The chain angles come from these.
struct Truncation {
  std::vector<Quadratic> pivot;     // D′_t
  std::vector<Quadratic> residual;  // N′_t
  std::vector<Quadratic> projected; // Σ_{i<j} N′_t[i]²/D′_t[i], j = 0..n
  std::vector<std::uint64_t> rank;  // the nonzero pivots before j, j = 0..n
};

class Minors {
public:
  Minors(math::ExactExprs &x, const FieldColumns &v, unsigned d)
      : x_(x), v_(v), field_(v.delta), m_(std::uint64_t{1} << d), n_(v.cols.size()), replay_(x, v, m_) {}

  std::expected<std::optional<Placed>, std::string> run() {
    if (v_.rows.size() != m_ || v_.k.size() != m_ || n_ >= m_ ||
        std::ranges::any_of(v_.k, [&](const auto &row) { return row.size() != n_; })) {
      return std::unexpected("the reduction by minors' V is not 2^d rows of n < 2^d columns");
    }
    if (std::ranges::any_of(v_.cols, [](const Rational &t) { return t.sign() <= 0; }) ||
        std::ranges::any_of(v_.rows, [&](const Quadratic &r) { return field_.sign(r) < 0; })) {
      return std::unexpected("the reduction by minors' V has a column scale that is not positive or a "
                             "row scale that is negative");
    }
    if (std::expected<bool, std::string> made = truncations(); !made.has_value() || !*made) {
      return made.has_value() ? std::expected<std::optional<Placed>, std::string>(std::nullopt)
                              : std::unexpected(made.error());
    }
    if (std::expected<void, std::string> started = replay_.start(); !started.has_value()) {
      return std::unexpected(started.error());
    }
    rowOf_.resize(m_);
    std::ranges::iota(rowOf_, std::uint64_t{0});
    slotOf_ = rowOf_;
    sign_.assign(m_, 1);
    std::vector<std::uint64_t> offset(m_); // t_j(p)
    std::ranges::iota(offset, std::uint64_t{0});
    std::vector<int> orientation(m_, 1); // ε_p
    std::vector<Turn> out;
    for (std::uint64_t j = 0; j < n_; ++j) {
      if (std::expected<void, std::string> done = column(j, offset, orientation, out); !done.has_value()) {
        return std::unexpected(done.error());
      }
      if (refused_) {
        return std::optional<Placed>();
      }
    }
    // Each column was certified as its chain ended; the placed program is certified again as written, with the angles
    // the circuit carries (one rotation of every column per turn, charged before it runs).
    std::expected<Placed, std::string> placed = placeTurns(x_, out, static_cast<unsigned>(std::countr_zero(m_)));
    if (!placed.has_value()) {
      return std::unexpected(placed.error());
    }
    if (!spendBalls(6 * n_ * out.size())) {
      return std::optional<Placed>();
    }
    std::expected<bool, std::string> written = replay_.placed(*placed, out);
    if (!written.has_value()) {
      return std::unexpected(written.error());
    }
    if (!*written) { // an angle's nearest double is undecided: decline rather than guess
      return std::optional<Placed>();
    }
    return std::optional(*std::move(placed));
  }

private:
  [[nodiscard]] Quadratic mul(const Quadratic &a, const Quadratic &b) const { return field_.mul(a, b); }
  [[nodiscard]] std::optional<Quadratic> div(const Quadratic &a, const Quadratic &b) const {
    std::expected<Quadratic, math::Error> q = field_.div(a, b);
    return q.has_value() ? std::optional(*std::move(q)) : std::nullopt;
  }
  [[nodiscard]] RealBall ball(const Quadratic &q) const { return replay_.ball(q); }
  [[nodiscard]] XId value(const Quadratic &q) { return fieldValue(x_, q, v_.delta); }

  // Computes every truncation's pivots and row t's residual: the LDLᵀ of the rows ≥ t comes from that of the
  // rows > t by the rank-one update L̄D̄L̄ᵀ = LDLᵀ + s_t·k_t·k_tᵀ (GGMS's method C1). The update is exact and
  // keeps each number a ratio of the Gram's minors, a column of L staying 0 while its pivot is. False where the
  // meter refuses a step, an error where V is not orthonormal.
  std::expected<bool, std::string> truncations() {
    const Quadratic zero = QuadraticField::of(Rational(0));
    const Quadratic one = QuadraticField::of(Rational(1));
    std::vector<std::vector<Quadratic>> l(n_, std::vector<Quadratic>(n_, zero)); // L, unit lower triangular
    std::vector<Quadratic> d(n_, zero);                                          // D
    for (std::uint64_t c = 0; c < n_; ++c) {
      l[c][c] = one;
    }
    trunc_.resize(m_);
    if (!x_.context().spend_ops(math::SaturatingCount(m_) * n_, "reading the support of a reduction by minors")) {
      return false;
    }
    const auto support = math::MatrixSupport::read(x_.context(), m_, n_, [&](std::size_t r, std::size_t c) {
      return !QuadraticField::is_zero(v_.rows[r]) && !QuadraticField::is_zero(v_.k[r][c]);
    });
    if (!support) {
      return false;
    }
    std::vector<std::uint64_t> blockBits(support->blocks.size(), 1);
    for (std::uint64_t t = m_; t-- > 0;) {
      const std::vector<Quadratic> &k = v_.k[t];
      std::uint64_t rowBits = bitsOf(v_.rows[t]);
      llvm::ArrayRef<std::size_t> active;
      std::uint64_t factorBits = 1;
      if (!support->rowColumns[t].empty()) {
        const auto block = support->columnBlock[support->rowColumns[t].front()];
        active = support->blocks[block];
        factorBits = blockBits[block];
      }
      for (const std::size_t c : active) {
        rowBits = std::max(rowBits, bitsOf(k[c]));
      }
      // A row update can change L and D only in its own support component.
      const auto width = active.size();
      if (!spendField(width * width, 2 * width, factorBits, factorBits + rowBits)) {
        return false;
      }
      Quadratic alpha = v_.rows[t];
      std::vector<Quadratic> w = k;
      for (std::size_t i = 0; i < width && !QuadraticField::is_zero(alpha); ++i) {
        const auto j = active[i];
        const Quadratic p = w[j];
        if (QuadraticField::is_zero(p)) {
          continue; // column j unchanged
        }
        const Quadratic dbar = QuadraticField::add(d[j], mul(alpha, mul(p, p))); // > 0: α > 0, p ≠ 0
        const std::optional<Quadratic> beta = div(mul(p, alpha), dbar);
        const std::optional<Quadratic> next = div(mul(d[j], alpha), dbar);
        if (!beta.has_value() || !next.has_value()) {
          return std::unexpected("a pivot of V's Gram did not divide");
        }
        alpha = *next;
        d[j] = dbar;
        for (const std::size_t r : active.drop_front(i + 1)) {
          if (!math::check_for_compilation_stop(x_.context())) {
            return false;
          }
          w[r] = QuadraticField::sub(w[r], mul(p, l[r][j]));
          l[r][j] = QuadraticField::add(l[r][j], mul(*beta, w[r]));
        }
      }
      factorBits = 1;
      for (const std::size_t i : active) {
        factorBits = std::max(factorBits, bitsOf(d[i]));
        for (const std::size_t j : active) {
          if (!math::check_for_compilation_stop(x_.context())) {
            return false;
          }
          factorBits = std::max(factorBits, bitsOf(l[i][j]));
        }
      }
      if (!active.empty()) {
        blockBits[support->columnBlock[active.front()]] = factorBits;
      }
      if (!spendField(width * width, width, factorBits, factorBits + rowBits)) {
        return false;
      }
      numberBits_ = std::max(numberBits_, factorBits);
      Truncation &tr = trunc_[t];
      tr.pivot = d;
      tr.residual.assign(n_, zero);
      tr.projected.assign(n_ + 1, zero);
      tr.rank.assign(n_ + 1, 0);
      // A row of scale 0 gets residual 0: N = √(s·t)·N′ vanishes there anyway, and N′'s premise (k_t in the range of
      // the rows' Gram) holds only for rows with s > 0.
      for (std::size_t j = 0; j < width; ++j) {
        const auto c = active[j];
        Quadratic y = k[c];
        for (const std::size_t i : active.take_front(j)) {
          if (!math::check_for_compilation_stop(x_.context())) {
            return false;
          }
          y = QuadraticField::sub(y, mul(l[c][i], tr.residual[i]));
        }
        tr.residual[c] = std::move(y);
      }
      for (std::size_t c = 0; c < n_; ++c) {
        const Quadratic &y = tr.residual[c];
        numberBits_ = std::max({numberBits_, bitsOf(y), bitsOf(tr.pivot[c]), bitsOf(tr.projected[c])});
        const bool nonzero = !QuadraticField::is_zero(tr.pivot[c]);
        if (!QuadraticField::is_zero(y)) {
          if (!nonzero) {
            return std::unexpected("a residual under a zero pivot is not 0");
          }
          const auto term = div(mul(y, y), tr.pivot[c]);
          if (!term) {
            return std::unexpected("a pivot of V's Gram did not divide");
          }
          tr.projected[c + 1] = QuadraticField::add(tr.projected[c], *term);
        } else {
          tr.projected[c + 1] = tr.projected[c];
        }
        tr.rank[c + 1] = tr.rank[c] + (nonzero ? 1 : 0);
      }
    }
    // Gram(V) = I: KᵀSK over all rows is diag(1/t), whose LDLᵀ (all pivots positive, so unique) is I·diag(1/t)·I.
    for (std::uint64_t a = 0; a < n_; ++a) {
      std::expected<Rational, math::Error> want = math::divide(Rational(1), v_.cols[a]);
      if (!want.has_value() || d[a] != QuadraticField::of(*want)) {
        return std::unexpected(std::format("V's column {} is not a unit vector", a));
      }
      for (std::uint64_t b = 0; b < a; ++b) {
        if (!QuadraticField::is_zero(l[a][b])) {
          return std::unexpected(std::format("V's columns {} and {} are not orthogonal", a, b));
        }
      }
    }
    return true;
  }

  // Column j's tail norm from p over t_j: D′ at its offset, 0 past the last row.
  [[nodiscard]] const Quadratic &tail(std::uint64_t j, std::uint64_t p,
                                      const std::vector<std::uint64_t> &offset) const {
    return p >= m_ ? zero_ : trunc_[offset[p]].pivot[j];
  }

  std::expected<void, std::string> column(std::uint64_t j, std::vector<std::uint64_t> &offset,
                                          std::vector<int> &orientation, std::vector<Turn> &out) {
    const auto failed = [&](std::string_view what, std::uint64_t p) {
      return std::unexpected(std::format("the reduction by minors, column {} at row {}: {}", j, p, what));
    };
    // Charge the exact checks: a few products per row at the truncations' sizes.
    if (!spendField(4 * m_, 0, numberBits_, numberBits_)) {
      return {};
    }
    const Quadratic tj = QuadraticField::of(v_.cols[j]);
    if (mul(tj, tail(j, j, offset)) != QuadraticField::of(Rational(1))) {
      return failed("its norm is not 1", j);
    }
    std::uint64_t z = j;
    for (std::uint64_t p = j; p < m_; ++p) {
      const Quadratic drop = QuadraticField::sub(tail(j, p, offset), tail(j, p + 1, offset));
      if (field_.sign(drop) < 0) {
        return failed("its tail norm increases", p);
      }
      const Truncation &tr = trunc_[offset[p]];
      if (m_ - p != (m_ - offset[p]) - tr.rank[j]) {
        return failed("the frame's dimension is not the lemma's", p);
      }
      z = QuadraticField::is_zero(tail(j, p, offset)) ? z : p;
    }
    // Each coordinate's sign is ε_p·sign(N′); its square c² = N²/M must equal t_j·(D′(p) − D′(p + 1)).
    std::vector<int> sign(m_, 0);
    std::vector<Quadratic> square(m_, QuadraticField::of(Rational(0))); // c²/t_j
    for (std::uint64_t p = j; p <= z; ++p) {
      square[p] = QuadraticField::sub(tail(j, p, offset), tail(j, p + 1, offset));
      if (QuadraticField::is_zero(square[p])) {
        continue;
      }
      const std::uint64_t r = offset[p];
      const Truncation &tr = trunc_[r];
      const Quadratic &s = v_.rows[r];
      const Quadratic far = QuadraticField::sub(QuadraticField::of(Rational(1)), mul(s, tr.projected[j])); // M
      if (field_.sign(far) <= 0 || mul(s, mul(tr.residual[j], tr.residual[j])) != mul(far, square[p])) {
        return failed("its coordinate is not its tail norms' difference", p);
      }
      const bool flipped = compilerFault(CompilerFault::minors_orientation) && p == z && z > j;
      sign[p] = (flipped ? -1 : 1) * orientation[p] * field_.sign(tr.residual[j]);
    }
    // Before the chain, the replay must hold each slot's exact coordinate (times the slot's sign) on its row.
    for (std::uint64_t p = j; p < m_; ++p) {
      const std::optional<RealBall> root = ball(tj).mul(ball(square[p]), replay_.bits()).sqrt(replay_.bits());
      if (!root.has_value()) {
        return failed("its coordinate's square is negative", p);
      }
      const RealBall want = sign[p] * sign_[p] < 0 ? root->neg() : *root;
      if (!replay_.agrees(rowOf_[p], j, want)) {
        return failed("the replay disagrees with its exact coordinate", p);
      }
    }
    // The circuit follows the chain's frame up to signs and places: slot p (frame vector f_p) sits on row
    // rowOf_[p], with f_p = sign_[p]·(that row's vector). A zero coordinate moves nothing: where the chain would
    // swap it past the tail (x = 0), the circuit relabels instead. A merge lands on the parent's row, or on the
    // tail's once that is row j, so the column ends on row j (one extra move where the chain never reaches it).
    for (std::uint64_t p = z; p-- > j;) {
      const int sx = sign[p];                  // x, the chain's coordinate at p
      const int sy = p + 1 == z ? sign[z] : 1; // y at p + 1: its own at z, else the tail moved there (ρ > 0)
      const Quadratic &x2 = square[p];
      const Quadratic &y2 = tail(j, p + 1, offset);
      const std::uint64_t rp = rowOf_[p];
      const std::uint64_t rc = rowOf_[p + 1];
      const int u = sign_[p] * sx;     // the circuit's value on row rp
      const int w = sign_[p + 1] * sy; // and on row rc
      // Merging onto the parent's row lets slots keep their rows, so a dense column's pairs stay consecutive
      // rows, one bit apart under the Gray code; only a tail already on row j takes the merge instead.
      if (sx == 0 && rp != j) { // the chain's swap: a relabeling
        place(p, rc);
        place(p + 1, rp);
        const int sp = sign_[p];
        sign_[p] = sy * sign_[p + 1];
        sign_[p + 1] = -sy * sp;
        continue;
      }
      const bool ontoTail = rc == j && rp != j;
      std::expected<void, std::string> made =
          ontoTail ? merge(j, rc, w, y2, rp, u, x2, out) : merge(j, rp, u, x2, rc, w, y2, out);
      if (!made.has_value()) {
        return std::unexpected(made.error());
      }
      if (refused_) {
        return {}; // declined: the run stops here
      }
      if (ontoTail) { // slot p on the tail's row, slot p + 1 on the parent's
        place(p, rc);
        place(p + 1, rp);
        sign_[p + 1] = -sign_[p] * sign_[p + 1];
      } else {
        sign_[p + 1] = sign_[p] * sign_[p + 1];
      }
      sign_[p] = 1;
    }
    // The column (slot j) now holds ±1 on row rowOf_[j]; one more merge moves it to row j if it is elsewhere.
    const int at = z > j ? 1 : sign[j]; // the chain's value on slot j
    if (const std::uint64_t carrier = rowOf_[j]; carrier != j) {
      const std::uint64_t other = slotOf_[j];
      const int value = sign_[j] * at;
      if (std::expected<void, std::string> made = merge(j, j, 0, zero_, carrier, value, tail(j, j, offset), out);
          !made.has_value()) {
        return std::unexpected(made.error());
      }
      if (refused_) {
        return {}; // declined: the run stops here
      }
      place(j, j);
      place(other, carrier);
      sign_[other] = -sign_[other] * value;
      sign_[j] = at;
    }
    if (sign_[j] * at < 0) { // −1 on row j: Ry(2π) = −I on rows j and j + 1 (row j + 1 holds no finished column)
      if (!spendBalls(6 * n_)) {
        return {};
      }
      const std::uint64_t partner = j + 1; // an unfinished column, so its sign is free
      out.push_back(Turn{.first = j, .second = partner, .angle = x_.mul(x_.number(Rational(2)), x_.pi())});
      replay_.turn(j, partner, RealBall::of(Rational(-1), 1), RealBall::of(Rational(0), 1));
      sign_[j] = -sign_[j];
      sign_[slotOf_[partner]] = -sign_[slotOf_[partner]];
    }
    if (!replay_.onItsRow(j)) {
      return failed("the replay leaves the column off its row", j);
    }
    // The lemma's frame for the next column: rows j < q ≤ z take their parent's offset and its orientation, negated.
    for (std::uint64_t q = z; q > j; --q) {
      const int child = q == z ? sign[z] : 1;
      orientation[q] = -child * orientation[q - 1];
      offset[q] = offset[q - 1];
    }
    return {};
  }

  // Charges `products` Q(√δ) products and `divisions` divisions of numbers of those sizes to the meter in force, one
  // integer product each (Cost.h's model of fmpq arithmetic would price a field product at 14 products and 10 gcds).
  // False (and the run declined) where it refuses.
  bool spendField(std::uint64_t products, std::uint64_t divisions, std::uint64_t bitsA, std::uint64_t bitsB) {
    refused_ = refused_ ||
               !x_.context()
                    .spend_products(math::SaturatingCount(products) + divisions, bitsA, bitsB, "a reduction by minors")
                    .has_value();
    return !refused_;
  }
  // Charges `count` ball products at the replay's precision.
  bool spendBalls(std::uint64_t count) {
    const auto bits = static_cast<std::uint64_t>(replay_.bits());
    refused_ =
        refused_ || !x_.context()
                         .spend_products(math::SaturatingCount(count), bits, bits, "a reduction by minors' replay")
                         .has_value();
    return !refused_;
  }

  void place(std::uint64_t slot, std::uint64_t row) {
    rowOf_[slot] = row;
    slotOf_[row] = slot;
  }

  // The rotation on rows `parent` and `child` (the circuit's values there: signs sP, sC, squares P2, C2 over t_j, not
  // both 0) that moves the pair onto the parent: (P, C) to (ρ, 0); any two rows (placeTurns makes them one bit apart).
  std::expected<void, std::string> merge(std::uint64_t j, std::uint64_t parent, int sP, const Quadratic &p2,
                                         std::uint64_t child, int sC, const Quadratic &c2, std::vector<Turn> &out) {
    const auto failed = [&](std::string_view what) {
      return std::unexpected(
          std::format("the reduction by minors, column {} on rows {} and {}: {}", j, parent, child, what));
    };
    // Charge the exact divisions and angle (a few products at the coordinates' sizes) and the replay's rotation of
    // every column.
    if (!spendBalls(6 * n_) || !spendField(4, 2, numberBits_, numberBits_)) {
      return {};
    }
    const Quadratic rho2 = QuadraticField::add(p2, c2);
    const std::optional<Quadratic> cos2 = div(p2, rho2);
    const std::optional<Quadratic> sin2 = div(c2, rho2);
    if (parent == child || !cos2.has_value() || !sin2.has_value()) {
      return failed("nothing to move");
    }
    // the turn on (parent, child) (DenseTree.h's pair with the parent first): (X, Y) = (parent, −child),
    // (cos φ, sin φ) = (X, Y)/ρ
    const int sX = QuadraticField::is_zero(p2) ? 0 : sP;
    const int sY = QuadraticField::is_zero(c2) ? 0 : -sC;
    const auto signedRoot = [&](int sign, const Quadratic &q) {
      const XId root = x_.sqrt(value(q));
      return sign == 0 ? x_.number(Rational(0)) : sign > 0 ? root : x_.neg(root);
    };
    const bool steep = sX != 0 && field_.sign(QuadraticField::sub(*cos2, *sin2)) > 0; // |Y| < |X|
    const std::optional<XId> phi =
        tree::atan2(x_, {signedRoot(sX, *cos2), signedRoot(sY, *sin2)}, std::optional(sY), std::optional(sX), steep);
    if (!phi.has_value()) {
      return failed("its angle has no sign");
    }
    out.push_back(Turn{.first = parent, .second = child, .angle = x_.mul(x_.number(Rational(2)), *phi)});
    const std::optional<RealBall> rootC = ball(*cos2).sqrt(replay_.bits());
    const std::optional<RealBall> rootS = ball(*sin2).sqrt(replay_.bits());
    if (!rootC.has_value() || !rootS.has_value()) {
      return failed("its cosine's or sine's square is negative");
    }
    const RealBall none = RealBall::of(Rational(0), 1);
    const RealBall c = sX < 0 ? rootC->neg() : sX == 0 ? none : *rootC;
    const RealBall s = sY < 0 ? rootS->neg() : sY == 0 ? none : *rootS;
    // (its written angle is checked against c and s on the placed program: MinorsReplay::placed)
    replay_.turn(parent, child, c, s);
    return {};
  }

  math::ExactExprs &x_;
  const FieldColumns &v_;
  QuadraticField field_;
  std::uint64_t m_;
  std::uint64_t n_;
  MinorsReplay replay_; // the independent check
  Quadratic zero_ = QuadraticField::of(Rational(0));
  std::uint64_t numberBits_ = 1; // the truncations' numbers' largest size, for the meter
  std::vector<Truncation> trunc_;
  std::vector<std::uint64_t> rowOf_;  // each slot's row
  std::vector<std::uint64_t> slotOf_; // each row's slot
  std::vector<int> sign_;             // each slot's vector against its row's
  bool refused_ = false;              // the meter refused a step: the reduction is declined
};

} // namespace

std::expected<std::optional<Placed>, std::string> reduceByMinors(math::ExactExprs &x, const FieldColumns &v,
                                                                 unsigned d) {
  return Minors(x, v, d).run();
}

} // namespace marble::construct
