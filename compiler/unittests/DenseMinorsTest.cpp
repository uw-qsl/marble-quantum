// The reduction by minors (Construct/Dense.h's reduceByMinors): its
// turns, placed on the register (each rotation's CNOTs before it, the relabeling's undoing after) and simulated here
// in doubles independently of its own replay (Ry(θ) taking (lo, hi) to (c·lo − s·hi, s·lo + c·hi), c = cos θ/2),
// take V to the identity's first columns on Cayley's rational orthogonal matrices (dense, and their first columns,
// up to Dense's largest core, 64 rows of 32 columns), the same spread over rows of zeros and permuted and signed
// (sparse: zeros the chain relabels past instead of rotating), signed permutations (moves and sign fixes only),
// Q(√2)'s blocks, rows of zeros, one column, scales other than 1 (the same V, the same turns), a V that is already
// the identity's (no turn, no CNOT); at most the generic count of rotations, and on sparse columns one a nonzero
// entry; the same V twice the same program. The placement: Gray codes where they take fewer CNOTs.

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <random>

#include <gtest/gtest.h>

#include "Construct/Dense.h"
#include "Construct/DenseReplay.h"
#include "marble/math/ExactExpr.h"

namespace marble::construct {
namespace {

using math::Quadratic;
using math::QuadraticField;
using math::Rational;
using math::XId;
using Matrix = std::vector<std::vector<Rational>>;

// Q = (I − A)(I + A)⁻¹ for A skew with entries in [−k, k]: rational, orthogonal
Matrix cayley(std::size_t n, std::int64_t k, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<std::int64_t> pick(-k, k);
  Matrix a(n, std::vector(n, Rational(0)));
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      a[i][j] = Rational(pick(rng));
      a[j][i] = Rational(0) - a[i][j];
    }
  }
  Matrix left(n, std::vector(n, Rational(0)));
  Matrix right(n, std::vector(n, Rational(0)));
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const Rational id(i == j ? 1 : 0);
      left[i][j] = id + a[i][j];
      right[i][j] = id - a[i][j];
    }
  }
  for (std::size_t c = 0; c < n; ++c) { // Gauss–Jordan: (I + A)⁻¹(I − A)
    std::size_t p = c;
    while (left[p][c].is_zero()) {
      ++p;
    }
    std::swap(left[p], left[c]);
    std::swap(right[p], right[c]);
    const Rational inverse = *math::divide(Rational(1), left[c][c]);
    for (std::size_t j = 0; j < n; ++j) {
      left[c][j] = left[c][j] * inverse;
      right[c][j] = right[c][j] * inverse;
    }
    for (std::size_t r = 0; r < n; ++r) {
      if (r != c && !left[r][c].is_zero()) {
        const Rational f = left[r][c];
        for (std::size_t j = 0; j < n; ++j) {
          left[r][j] = left[r][j] - (f * left[c][j]);
          right[r][j] = right[r][j] - (f * right[c][j]);
        }
      }
    }
  }
  return right;
}

// q's first `cols` columns on `rows` rows, its row i at place[i] (the others 0), negated where `sign` says
FieldColumns placed(const Matrix &q, std::size_t rows, std::size_t cols, const std::vector<std::size_t> &place,
                    const std::vector<int> &sign) {
  const Quadratic zero = QuadraticField::of(Rational(0));
  FieldColumns v{.delta = math::Integer(1),
                 .rows = std::vector(rows, QuadraticField::of(Rational(1))),
                 .cols = std::vector(cols, Rational(1)),
                 .k = std::vector(rows, std::vector(cols, zero))};
  for (std::size_t i = 0; i < q.size(); ++i) {
    for (std::size_t c = 0; c < cols; ++c) {
      v.k[place[i]][c] = QuadraticField::of(sign[i] < 0 ? Rational(0) - q[i][c] : q[i][c]);
    }
  }
  return v;
}

std::vector<std::size_t> identityPlace(std::size_t n) {
  std::vector<std::size_t> out(n);
  std::ranges::iota(out, std::size_t{0});
  return out;
}

class DenseMinorsTest : public ::testing::Test {
protected:
  [[nodiscard]] double value(const Quadratic &q, const math::Integer &delta) const {
    return q.a.to_double() + (q.b.to_double() * std::sqrt(Rational(delta).to_double()));
  }

  // The placed rotations applied to V in doubles, their CNOTs as the permutations of rows they are: the identity's
  // first columns.
  void expectIdentity(const FieldColumns &v, const Placed &placed) {
    const std::size_t m = v.k.size();
    const std::size_t n = v.cols.size();
    std::vector<std::vector<double>> a(m, std::vector<double>(n));
    for (std::size_t r = 0; r < m; ++r) {
      for (std::size_t c = 0; c < n; ++c) {
        a[r][c] = value(v.k[r][c], v.delta) * std::sqrt(value(v.rows[r], v.delta) * v.cols[c].to_double());
      }
    }
    const auto cnots = [&](const std::vector<std::pair<unsigned, unsigned>> &list) {
      for (const auto &[control, target] : list) {
        std::vector<std::vector<double>> b(m);
        for (std::size_t r = 0; r < m; ++r) {
          b[r ^ (((r >> control) & 1U) << target)] = a[r];
        }
        a = std::move(b);
      }
    };
    for (const TwoLevel &t : placed.rotations) {
      cnots(t.before);
      const std::uint64_t lo = t.at;
      const std::uint64_t hi = t.at | (std::uint64_t{1} << t.bit);
      ASSERT_EQ((lo >> t.bit) & 1U, 0U) << "`at` is the pair's row with 0 at its bit";
      const double half = x.approx(t.angle).real() / 2;
      for (std::size_t c = 0; c < n; ++c) {
        const double l = a[lo][c];
        const double h = a[hi][c];
        a[lo][c] = (std::cos(half) * l) - (std::sin(half) * h);
        a[hi][c] = (std::sin(half) * l) + (std::cos(half) * h);
      }
    }
    cnots(placed.after);
    // the CNOTs alone multiply to the identity: a control in force that is off leaves them, uncontrolled
    std::vector<std::size_t> label(m);
    std::ranges::iota(label, std::size_t{0});
    const auto relabel = [&](const std::vector<std::pair<unsigned, unsigned>> &list) {
      for (const auto &[control, target] : list) {
        for (std::size_t &l : label) {
          l ^= ((l >> control) & 1U) << target;
        }
      }
    };
    for (const TwoLevel &t : placed.rotations) {
      relabel(t.before);
    }
    relabel(placed.after);
    for (std::size_t r = 0; r < m; ++r) {
      EXPECT_EQ(label[r], r) << "the CNOTs do not multiply to the identity";
    }
    for (std::size_t r = 0; r < m; ++r) {
      for (std::size_t c = 0; c < n; ++c) {
        EXPECT_NEAR(a[r][c], r == c ? 1.0 : 0.0, 1e-9) << r << ", " << c;
      }
    }
  }

  // The reduction's program, checked; the same V twice the same program.
  Placed reducedProgram(const FieldColumns &v) {
    const auto d = static_cast<unsigned>(std::countr_zero(v.k.size()));
    std::expected<std::optional<Placed>, std::string> out = reduceByMinors(x, v, d);
    EXPECT_TRUE(out.has_value()) << (out.has_value() ? "" : out.error());
    if (!out.has_value() || !out->has_value()) {
      ADD_FAILURE() << "declined";
      return {};
    }
    const Placed &placed = **out;
    expectIdentity(v, placed);
    std::expected<std::optional<Placed>, std::string> again = reduceByMinors(x, v, d);
    EXPECT_TRUE(again.has_value() && again->has_value() && (*again)->rotations.size() == placed.rotations.size());
    for (std::size_t i = 0; again.has_value() && again->has_value() && i < placed.rotations.size(); ++i) {
      const TwoLevel &a = (*again)->rotations[i];
      const TwoLevel &b = placed.rotations[i];
      EXPECT_EQ(a.at, b.at);
      EXPECT_EQ(a.bit, b.bit);
      EXPECT_EQ(a.angle, b.angle);
      EXPECT_EQ(a.before, b.before);
    }
    EXPECT_TRUE(again.has_value() && again->has_value() && (*again)->after == placed.after);
    return placed;
  }
  std::vector<TwoLevel> reduced(const FieldColumns &v) { return reducedProgram(v).rotations; }

  static std::size_t cnots(const Placed &p) {
    std::size_t out = p.after.size();
    for (const TwoLevel &r : p.rotations) {
      out += r.before.size();
    }
    return out;
  }

  math::Context ctx;
  math::Formulas formulas;
  math::ExactExprs x{ctx, formulas};
};

// Cayley's dense rational orthogonal matrices, their first k columns on twice the rows: at most the generic count,
// Σ_{j<k} (n − 1 − j) rotations for n rows of entries, and a sign fix a column (the chain takes the generic
// count).
TEST_F(DenseMinorsTest, CayleysColumns) {
  for (const std::size_t n : {2, 4, 8}) {
    for (const std::size_t cols : {std::size_t{1}, n / 2, n - 1}) {
      const std::size_t k = std::max<std::size_t>(cols, 1);
      std::size_t generic = 0;
      for (std::size_t j = 0; j < k; ++j) {
        generic += n - 1 - j;
      }
      for (std::uint32_t seed = 0; seed < 3; ++seed) {
        const FieldColumns v = placed(cayley(n, 2, seed), 2 * n, k, identityPlace(n), std::vector<int>(n, 1));
        EXPECT_LE(reduced(v).size(), generic + k) << n << " rows, " << k << " columns, seed " << seed;
      }
    }
  }
}

// The same columns spread over rows of zeros, permuted and signed: the zeros between a column's entries cost no
// rotation (the chain relabels past them), so each column takes at most one rotation for each of its entries in the
// frame of those before, plus a move and a sign fix.
TEST_F(DenseMinorsTest, SparseColumnsAmongZeros) {
  for (const std::size_t n : {2, 4}) {
    for (std::uint32_t seed = 0; seed < 4; ++seed) {
      std::mt19937 rng(seed + 100);
      const std::size_t rows = 8 * n;
      std::vector<std::size_t> all(rows);
      std::ranges::iota(all, std::size_t{0});
      std::ranges::shuffle(all, rng);
      const std::vector<std::size_t> place(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(n));
      std::vector<int> sign(n);
      for (int &s : sign) {
        s = (rng() & 1U) != 0 ? 1 : -1;
      }
      const FieldColumns v = placed(cayley(n, 3, seed), rows, n - 1, place, sign);
      const std::vector<TwoLevel> r = reduced(v);
      EXPECT_LE(r.size(), (n - 1) * (n + 1)) << "seed " << seed; // n entries a column: n − 1 merges, a move, a fix
    }
  }
}

// A signed permutation's columns: no merge at all, only the moves of the columns not on their rows and the sign
// fixes of those at −1.
TEST_F(DenseMinorsTest, SignedPermutations) {
  for (std::uint32_t seed = 0; seed < 6; ++seed) {
    std::mt19937 rng(seed);
    const std::size_t rows = 16;
    const std::size_t cols = 5;
    std::vector<std::size_t> target(rows);
    std::ranges::iota(target, std::size_t{0});
    std::ranges::shuffle(target, rng);
    Matrix q(rows, std::vector(cols, Rational(0)));
    std::size_t moved = 0;
    for (std::size_t c = 0; c < cols; ++c) {
      q[target[c]][c] = Rational((rng() & 1U) != 0 ? 1 : -1);
      moved += target[c] != c ? 1 : 0;
    }
    const FieldColumns v = placed(q, rows, cols, identityPlace(rows), std::vector<int>(rows, 1));
    const std::vector<TwoLevel> r = reduced(v);
    EXPECT_LE(r.size(), moved + cols) << "seed " << seed;
  }
}

// Q(√2): blocks [[a, −b], [b, a]] with a = 2√2/3, b = 1/3, on rows 0..3 and 6, 7 of 8, their rows scaled by 1/2
// (√(1/2)·k): V by its scales over Q(√2).
TEST_F(DenseMinorsTest, QuadraticBlocks) {
  const Quadratic a{.a = Rational(0), .b = *Rational::fraction(math::Integer(2), math::Integer(3))};
  const Quadratic b = QuadraticField::of(*Rational::fraction(math::Integer(1), math::Integer(3)));
  const Quadratic zero = QuadraticField::of(Rational(0));
  const Quadratic minus = QuadraticField::sub(zero, b);
  FieldColumns v{.delta = math::Integer(2),
                 .rows = std::vector(8, QuadraticField::of(Rational(1))),
                 .cols = std::vector(3, Rational(1)),
                 .k = std::vector(8, std::vector(3, zero))};
  // column 0 and 1: the block on rows 0, 3; column 2: the block's second column on rows 6, 7, scaled by 1/2 there
  v.k[0][0] = a;
  v.k[3][0] = b;
  v.k[0][1] = minus;
  v.k[3][1] = a;
  v.rows[6] = QuadraticField::of(*Rational::fraction(math::Integer(1), math::Integer(2)));
  v.rows[7] = v.rows[6];
  v.k[6][2] = QuadraticField::of(Rational(1));
  v.k[7][2] = QuadraticField::of(Rational(-1));
  reduced(v);
}

// Rows of zeros (scale 0) among the rows, and one column alone; a row of scale 0 whose k is not 0 (V's entries there
// are 0 all the same: its residual is 0, not "a residual under a zero pivot", the check's premise being the rows' of
// scale above 0).
TEST_F(DenseMinorsTest, ZeroRowsAndOneColumn) {
  const Matrix q = cayley(4, 2, 7);
  FieldColumns v = placed(q, 8, 2, {1, 3, 4, 6}, {1, -1, 1, 1});
  v.rows[0] = QuadraticField::of(Rational(0));
  v.rows[5] = QuadraticField::of(Rational(0));
  reduced(v);
  FieldColumns k = v;
  k.k[7][0] = QuadraticField::of(Rational(5)); // the last row, of scale 0 below, its k not 0
  k.k[7][1] = QuadraticField::of(Rational(-3));
  k.rows[7] = QuadraticField::of(Rational(0));
  reduced(k);
  reduced(placed(q, 8, 1, {7, 2, 5, 0}, {-1, 1, 1, -1}));
}

// Dense's largest core (Budget::value_size' default: n³ ≤ 2^15, n = 32): a Cayley matrix's first 32 columns on 64 rows,
// dense, where the replay's radii grow the most (Π_j √(64 − j)), certified at the precision derived for them.
TEST_F(DenseMinorsTest, TheLargestCore) {
  const FieldColumns v = placed(cayley(64, 1, 5), 64, 32, identityPlace(64), std::vector<int>(64, 1));
  std::size_t generic = 0;
  for (std::size_t j = 0; j < 32; ++j) {
    generic += 63 - j;
  }
  EXPECT_LE(reduced(v).size(), generic + 32);
}

// The same V by other scales (a column's k doubled and its scale a quarter, a row's k tripled and its scale a ninth):
// the same turns, at the same angles.
TEST_F(DenseMinorsTest, ScalesOtherThanOne) {
  const FieldColumns v = placed(cayley(4, 2, 1), 8, 3, {0, 2, 5, 7}, {1, 1, -1, 1});
  FieldColumns w = v;
  const Rational two(2);
  const Rational three(3);
  for (std::size_t r = 0; r < 8; ++r) {
    w.k[r][1] = QuadraticField::of(two * w.k[r][1].a);
  }
  w.cols[1] = *math::divide(w.cols[1], Rational(4));
  for (std::size_t c = 0; c < 3; ++c) {
    w.k[5][c] = QuadraticField::of(three * w.k[5][c].a);
  }
  w.rows[5] = QuadraticField::of(*math::divide(Rational(1), Rational(9)));
  const std::vector<TwoLevel> a = reduced(v);
  const std::vector<TwoLevel> b = reduced(w);
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].at, b[i].at);
    EXPECT_EQ(a[i].bit, b[i].bit);
    EXPECT_NEAR(x.approx(a[i].angle).real(), x.approx(b[i].angle).real(), 1e-12) << i;
  }
}

// A V that is the identity's first columns already: no turn, and no CNOT (the natural labels, not Gray's ladder).
TEST_F(DenseMinorsTest, NothingToTurn) {
  Matrix q(4, std::vector(2, Rational(0)));
  q[0][0] = Rational(1);
  q[1][1] = Rational(1);
  const Placed p = reducedProgram(placed(q, 4, 2, identityPlace(4), std::vector<int>(4, 1)));
  EXPECT_TRUE(p.rotations.empty());
  EXPECT_EQ(cnots(p), 0U);
}

// Turns on rows (7, 0) and then (0, 3) of 8: three bits apart and two in V's own labels, one and one in Gray codes, so
// the Gray start (its ladder before the first rotation, d − 1 CNOTs, and the ladder reversed after the last) takes 4
// CNOTs against the natural labels' 6 and is the one placed, each rotation on its turn's rows' Gray codes. (On a
// chain of consecutive rows the natural labels' kept CNOTs tie with it: the same count.)
TEST_F(DenseMinorsTest, ScatteredTurnsArePlacedOnGrayCodes) {
  const XId angle = x.number(*Rational::fraction(math::Integer(1), math::Integer(3)));
  const std::vector<Turn> turns{Turn{.first = 7, .second = 0, .angle = angle},
                                Turn{.first = 0, .second = 3, .angle = angle}};
  const std::expected<Placed, std::string> p = placeTurns(x, turns, 3);
  ASSERT_TRUE(p.has_value()) << p.error();
  ASSERT_EQ(p->rotations.size(), turns.size());
  EXPECT_EQ(p->rotations[0].before, (std::vector<std::pair<unsigned, unsigned>>{{1, 0}, {2, 1}}));
  EXPECT_TRUE(p->rotations[1].before.empty());
  EXPECT_EQ(p->after, (std::vector<std::pair<unsigned, unsigned>>{{2, 1}, {1, 0}}));
  const auto gray = [](std::uint64_t r) { return r ^ (r >> 1U); };
  for (std::size_t k = 0; k < turns.size(); ++k) {
    const TwoLevel &r = p->rotations[k];
    const std::uint64_t hi = r.at | (std::uint64_t{1} << r.bit);
    EXPECT_TRUE((r.at == gray(turns[k].first) && hi == gray(turns[k].second)) ||
                (r.at == gray(turns[k].second) && hi == gray(turns[k].first)))
        << k;
  }
  EXPECT_EQ(cnots(*p), 4U);
  // a chain of consecutive rows of 16: one bit apart in Gray codes, d − 1 CNOTs each way; the natural labels' kept
  // CNOTs take as few
  std::vector<Turn> consecutive;
  for (std::uint64_t q = 15; q-- > 0;) {
    consecutive.push_back(Turn{.first = q, .second = q + 1, .angle = angle});
  }
  const std::expected<Placed, std::string> c = placeTurns(x, consecutive, 4);
  ASSERT_TRUE(c.has_value()) << c.error();
  EXPECT_EQ(cnots(*c), 6U);
}

// The placed program's replay (DenseReplay.h) catches a placement that is not its turns': V = e₃ on 4 rows, one turn
// taking row 3 onto row 0 (cosine 0, sine −1: Ry(−π) on (0, 3)), placed (rows 0 and 3 are two bits apart: a CNOT before
// it, its undoing after), certified; then the same program with the rotation's angle negated, a CNOT dropped, the undo
// dropped, or a CNOT off the register, each an internal error.
TEST_F(DenseMinorsTest, ThePlacedReplayCatchesAWrongPlacement) {
  const Quadratic zero = QuadraticField::of(Rational(0));
  FieldColumns v{.delta = math::Integer(1),
                 .rows = std::vector(4, QuadraticField::of(Rational(1))),
                 .cols = {Rational(1)},
                 .k = std::vector(4, std::vector(1, zero))};
  v.k[3][0] = QuadraticField::of(Rational(1));
  const std::vector<Turn> turns{Turn{.first = 0, .second = 3, .angle = x.neg(x.pi())}};
  const auto replayed = [&](const Placed &program) {
    MinorsReplay replay(x, v, 4);
    EXPECT_TRUE(replay.start().has_value());
    replay.turn(0, 3, math::RealBall::of(Rational(0), 1), math::RealBall::of(Rational(-1), 1));
    EXPECT_TRUE(replay.onItsRow(0));
    return replay.placed(program, turns);
  };
  const std::expected<Placed, std::string> good = placeTurns(x, turns, 2);
  ASSERT_TRUE(good.has_value()) << good.error();
  ASSERT_FALSE(good->rotations.front().before.empty()) << "two bits apart: a CNOT before";
  ASSERT_FALSE(good->after.empty()) << "and its undoing after";
  const std::expected<bool, std::string> ok = replayed(*good);
  ASSERT_TRUE(ok.has_value()) << ok.error();
  EXPECT_TRUE(*ok);
  // each rejected by its own check, named in the message
  const auto expectError = [&](const Placed &program, const std::string &what, std::string_view check) {
    const std::expected<bool, std::string> bad = replayed(program);
    ASSERT_FALSE(bad.has_value()) << what;
    EXPECT_NE(bad.error().find(check), std::string::npos) << what << ": " << bad.error();
  };
  Placed negated = *good;
  negated.rotations.front().angle = x.neg(negated.rotations.front().angle);
  expectError(negated, "the angle negated", "angle is not its turn's");
  Placed dropped = *good;
  dropped.rotations.front().before.pop_back();
  expectError(dropped, "a CNOT before the rotation dropped", "is not on its turn's rows");
  Placed undone = *good;
  undone.after.clear();
  expectError(undone, "the undo dropped", "CNOTs do not multiply to the identity");
  Placed off = *good;
  off.after.emplace_back(0, 2);
  expectError(off, "a CNOT off the register", "off its register");
  // an angle 2^-52 off its turn's: its cosine and sine are within a double's rounding of the turn's, but it is not the
  // turn's angle, so the turn's replay would certify another gate than the one written
  Placed nudged = *good;
  const XId tiny = x.number(*Rational::fraction(math::Integer(1), math::power2(52)));
  nudged.rotations.front().angle = x.add(nudged.rotations.front().angle, tiny);
  expectError(nudged, "the angle 2^-52 off", "angle is not its turn's");
}

// A turn that is the identity (angle 0: cosine 1, sine 0) written as Ry(2^-52), whose
// sine entry is near 2^-53. The written angle is checked against its turn's exactly, so it is an error, never
// certified by the replay of the turn's own cosine and sine.
TEST_F(DenseMinorsTest, AWrittenAngleIsItsTurnsExactly) {
  const Quadratic zero = QuadraticField::of(Rational(0));
  FieldColumns v{.delta = math::Integer(1),
                 .rows = std::vector(2, QuadraticField::of(Rational(1))),
                 .cols = {Rational(1)},
                 .k = std::vector(2, std::vector(1, zero))};
  v.k[0][0] = QuadraticField::of(Rational(1));
  const std::vector<Turn> turns{Turn{.first = 0, .second = 1, .angle = x.number(Rational(0))}};
  const auto replayed = [&](XId written) {
    MinorsReplay replay(x, v, 2);
    EXPECT_TRUE(replay.start().has_value());
    replay.turn(0, 1, math::RealBall::of(Rational(1), 1), math::RealBall::of(Rational(0), 1));
    return replay.placed(Placed{.rotations = {TwoLevel{.at = 0, .bit = 0, .angle = written}}}, turns);
  };
  const std::expected<bool, std::string> same = replayed(x.number(Rational(0)));
  ASSERT_TRUE(same.has_value()) << same.error();
  EXPECT_TRUE(*same);
  const std::expected<bool, std::string> off =
      replayed(x.number(*Rational::fraction(math::Integer(1), math::power2(52))));
  ASSERT_FALSE(off.has_value()) << "Ry(2^-52) certified as the identity";
  EXPECT_NE(off.error().find("angle is not its turn's"), std::string::npos) << off.error();
}

// Not orthonormal: an internal error, never a circuit.
TEST_F(DenseMinorsTest, AnInputThatIsNotOrthonormalIsAnError) {
  FieldColumns v = placed(cayley(4, 2, 3), 8, 2, identityPlace(4), std::vector<int>(4, 1));
  v.k[0][0] = QuadraticField::add(v.k[0][0], QuadraticField::of(Rational(1)));
  const std::expected<std::optional<Placed>, std::string> out = reduceByMinors(x, v, 3);
  ASSERT_FALSE(out.has_value());
  EXPECT_NE(out.error().find("is not a unit vector"), std::string::npos) << out.error();
}

// A column scale that is not positive: an internal error (the input's contract), never a division by 0.
TEST_F(DenseMinorsTest, AScaleThatIsNotPositiveIsAnError) {
  FieldColumns v = placed(cayley(4, 2, 3), 8, 2, identityPlace(4), std::vector<int>(4, 1));
  v.cols[1] = Rational(0);
  const std::expected<std::optional<Placed>, std::string> out = reduceByMinors(x, v, 3);
  ASSERT_FALSE(out.has_value());
  EXPECT_NE(out.error().find("a column scale that is not positive"), std::string::npos) << out.error();
  FieldColumns w = placed(cayley(4, 2, 3), 8, 2, identityPlace(4), std::vector<int>(4, 1));
  w.rows[2] = QuadraticField::of(Rational(-1));
  EXPECT_FALSE(reduceByMinors(x, w, 3).has_value());
}

} // namespace
} // namespace marble::construct
