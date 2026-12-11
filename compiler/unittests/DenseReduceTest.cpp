// The reduction by V's scales (Construct/Dense.h's ScaledColumns): rational
// orthogonal columns (Cayley transforms of integer skew matrices, rational Gram–Schmidt vectors over their norms), and
// the same V by its values, reduced to the same rotations; each list simulated in doubles with the writer's semantics
// (Ry(θ) takes (lo, hi) to (c·lo − s·hi, s·lo + c·hi), c = cos θ/2, s = sin θ/2, on the rows that differ at `bit` and
// agree with `at` elsewhere) to the first columns of the identity, and the route each took asserted (`byScales`):
// Cayley's dense matrices on 8 rows pass the bound (their heights grow a column at a time) and are reduced by their
// values, the same rotations; on 4 rows by their scales. A cancellation decided 0 skips its rotation; a sign fix; rows
// 0; both orders.

#include <bit>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <numbers>
#include <random>

#include <gtest/gtest.h>

#include "Construct/Dense.h"
#include "Construct/DenseTree.h"
#include "marble/Circuit/Qasm.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Vectors.h"

namespace marble::construct {
namespace {

using math::Rational;
using math::XId;
using Matrix = std::vector<std::vector<Rational>>;

class DenseReduceTest : public ::testing::Test {
protected:
  // Q = (I − A)(I + A)⁻¹ for A skew with entries in [−k, k]: rational, orthogonal
  static Matrix cayley(std::size_t n, std::int64_t k, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::int64_t> pick(-k, k);
    Matrix a(n, std::vector(n, Rational(0)));
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i + 1; j < n; ++j) {
        a[i][j] = Rational(pick(rng));
        a[j][i] = Rational(0) - a[i][j];
      }
    }
    // (I + A)·X = (I − A), by Gauss–Jordan: X = (I + A)⁻¹(I − A), which commutes with the other order
    Matrix left(n, std::vector(n, Rational(0)));
    Matrix right(n, std::vector(n, Rational(0)));
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const Rational id(i == j ? 1 : 0);
        left[i][j] = id + a[i][j];
        right[i][j] = id - a[i][j];
      }
    }
    for (std::size_t c = 0; c < n; ++c) {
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

  // the rotations applied to V in doubles: the first columns of the identity
  void expectIdentity(const ScaledColumns &v, const std::vector<TwoLevel> &rotations) {
    std::vector<std::vector<double>> m(v.k.size(), std::vector<double>(v.cols.size()));
    for (std::size_t r = 0; r < v.k.size(); ++r) {
      for (std::size_t c = 0; c < v.cols.size(); ++c) {
        m[r][c] = v.k[r][c].to_double() * std::sqrt((v.rows[r] * v.cols[c]).to_double());
      }
    }
    for (const TwoLevel &t : rotations) {
      const std::uint64_t mask = std::uint64_t{1} << t.bit;
      const std::uint64_t lo = t.at & ~mask;
      const double half = x.approx(t.angle).real() / 2;
      for (std::size_t c = 0; c < v.cols.size(); ++c) {
        const double l = m[lo][c];
        const double h = m[lo | mask][c];
        m[lo][c] = (std::cos(half) * l) - (std::sin(half) * h);
        m[lo | mask][c] = (std::sin(half) * l) + (std::cos(half) * h);
      }
    }
    for (std::size_t r = 0; r < v.k.size(); ++r) {
      for (std::size_t c = 0; c < v.cols.size(); ++c) {
        EXPECT_NEAR(m[r][c], r == c ? 1.0 : 0.0, 1e-9) << r << ", " << c;
      }
    }
  }

  // both forms' rotations: the same rows and bits, the same angles; the scales' route the one `scales` says
  void expectBoth(const ScaledColumns &v, unsigned d, bool scales, bool sparsest = false) {
    bool byScales = false;
    const ScaledReduction scaled = reduce(x, v, d, sparsest, &byScales);
    const std::expected<std::vector<TwoLevel>, select::UnfinishedReason> plain =
        reduce(x, scaledValues(x, v), d, sparsest);
    EXPECT_EQ(byScales, scales);
    ASSERT_TRUE(scaled.has_value());
    ASSERT_TRUE(plain.has_value());
    ASSERT_EQ(scaled->size(), plain->size());
    for (std::size_t i = 0; i < scaled->size(); ++i) {
      EXPECT_EQ((*scaled)[i].at, (*plain)[i].at);
      EXPECT_EQ((*scaled)[i].bit, (*plain)[i].bit);
      EXPECT_NEAR(x.approx((*scaled)[i].angle).real(), x.approx((*plain)[i].angle).real(), 1e-9) << i;
    }
    expectIdentity(v, *scaled);
  }

  math::Context ctx;
  math::Formulas formulas;
  math::ExactExprs x{ctx, formulas};
};

using DenseReduceDeathTest = DenseReduceTest;

TEST_F(DenseReduceDeathTest, NonpositiveScalesReturnAFault) {
  mlir::MLIRContext context(mlir::MLIRContext::Threading::DISABLED);
  context.getOrLoadDialect<MarbleDialect>();
  const mlir::Location where = mlir::FileLineColLoc::get(&context, "basis.mb", 8, 5);
  for (const Rational &scale : {Rational(0), Rational(-1)}) {
    for (const bool row : {false, true}) {
      EXPECT_EXIT(([&] {
                    ScaledColumns v{
                        .rows = {Rational(1), Rational(1)}, .cols = {Rational(1)}, .k = {{Rational(3)}, {Rational(4)}}};
                    (row ? v.rows : v.cols).front() = scale;
                    const bool rejected = mlir::failed(checkReduction(where, reduce(x, v, 1)));
                    (row ? v.rows : v.cols).front() = Rational(1);
                    std::_Exit(rejected && reduce(x, v, 1).has_value() ? 0 : 1);
                  }()),
                  ::testing::ExitedWithCode(0),
                  "basis.mb.*8:5.*compiler fault.*The scale of (row|column) 1 must be positive");
    }
  }
}

ScaledColumns unscaled(const Matrix &q, std::size_t rows) {
  ScaledColumns v{.rows = std::vector(rows, Rational(1)),
                  .cols = std::vector(q.front().size(), Rational(1)),
                  .k = std::vector(rows, std::vector(q.front().size(), Rational(0)))};
  for (std::size_t r = 0; r < q.size(); ++r) {
    v.k[r] = q[r];
  }
  return v;
}

// A reflection has determinant -1, so Ry gates cannot finish its square frame. Padding supplies a partner for
// the sign correction; the angle itself (2*pi) is writable in either case.
TEST_F(DenseReduceTest, AMissingSignPartnerIsAScopeRestriction) {
  for (const unsigned width : {1U, 2U}) {
    const std::size_t n = std::size_t{1} << width;
    Matrix q(n, std::vector<Rational>(n, Rational(0)));
    for (std::size_t i = 0; i < n; ++i)
      q[i][i] = Rational(i + 1 == n ? -1 : 1);
    const ScaledColumns square = unscaled(q, n);
    const auto scaled = reduce(x, square, width);
    const auto plain = reduce(x, scaledValues(x, square), width);
    ASSERT_FALSE(scaled.has_value());
    ASSERT_FALSE(plain.has_value());
    EXPECT_EQ(std::get<select::UnfinishedReason>(scaled.error()), select::UnfinishedReason::scopeRestriction);
    EXPECT_EQ(plain.error(), select::UnfinishedReason::scopeRestriction);
    expectBoth(unscaled(q, 2 * n), width + 1, true);
  }
}

// Cayley's orthogonal matrices on 4 rows, square and their first two columns (a row left 0 after a column takes the
// scale 1, so that its stale scale does not pass the bound), by their scales, both
// orders; on 8 rows, dense, past the bound, by their values
TEST_F(DenseReduceTest, RationalOrthogonalColumns) {
  for (const std::size_t n : {4, 8}) {
    for (std::uint32_t seed = 0; seed < 4; ++seed) {
      const Matrix q = cayley(n, 2, seed);
      const auto d = static_cast<unsigned>(std::bit_width(n - 1));
      expectBoth(unscaled(q, n), d, n == 4);
      Matrix first(n);
      for (std::size_t r = 0; r < n; ++r) {
        first[r].assign(q[r].begin(), q[r].begin() + static_cast<std::ptrdiff_t>(n / 2));
      }
      expectBoth(unscaled(first, n), d, n == 4);
      expectBoth(unscaled(first, n), d, n == 4, true);
    }
  }
}

// orthogonal rational vectors over their norms (a column scale each) and rows scaled 1/2 and 2 (k doubled and halved):
// the scales are the entries' square roots
TEST_F(DenseReduceTest, ScalesOfRowsAndColumns) {
  // (1, 1, 1, 1), (1, −1, 2, −2), (2, −2, −1, 1): orthogonal, squared norms 4, 10, 10
  const ScaledColumns v{.rows = {Rational(1), Rational(1), Rational(1), Rational(1)},
                        .cols = {*math::divide(Rational(1), Rational(4)), *math::divide(Rational(1), Rational(10)),
                                 *math::divide(Rational(1), Rational(10))},
                        .k = {{Rational(1), Rational(1), Rational(2)},
                              {Rational(1), Rational(-1), Rational(-2)},
                              {Rational(1), Rational(2), Rational(-1)},
                              {Rational(1), Rational(-2), Rational(1)}}};
  expectBoth(v, 2, true);
  expectBoth(v, 2, true, true);
  ScaledColumns rescaled = v;
  rescaled.rows[1] = *math::divide(Rational(1), Rational(4)); // √(1/4)·(2k) = k
  rescaled.rows[2] = Rational(4);                             // √4·(k/2) = k
  for (std::size_t c = 0; c < 3; ++c) {
    rescaled.k[1][c] = rescaled.k[1][c] * Rational(2);
    rescaled.k[2][c] = *math::divide(rescaled.k[2][c], Rational(2));
  }
  expectBoth(rescaled, 2, true);
}

// H⊗H/2: column 1 is 0 on the rows column 0's rotations leave it, each skipped (decided 0, not only literal)
TEST_F(DenseReduceTest, ACancellationIsDecidedZero) {
  Matrix h(4, std::vector(4, Rational(1)));
  for (std::size_t r = 0; r < 4; ++r) {
    for (std::size_t c = 0; c < 4; ++c) {
      h[r][c] = Rational(std::popcount(r & c) % 2 == 0 ? 1 : -1);
    }
  }
  ScaledColumns v = unscaled(h, 4);
  v.cols.assign(4, *math::divide(Rational(1), Rational(4)));
  expectBoth(v, 2, true);
  const ScaledReduction rotations = reduce(x, v, 2);
  ASSERT_TRUE(rotations.has_value());
  EXPECT_EQ(rotations->size(), 5U); // n(n − 1)/2 = 6 moves but one, an entry 0 after column 0's
}

// sixteen dense columns of Cayley's (entries in [−4, 4]): the scales' heights pass n·(2B + ⌈log₂ n⌉) bits (2896
// here), and the same V is reduced by its values (the same rotations)
TEST_F(DenseReduceTest, PastTheBoundByItsValues) {
  const Matrix q = cayley(16, 4, 7);
  expectBoth(unscaled(q, 16), 4, false);
}

// a column −e_j that no rotation moves: Ry(2π) on rows j and a partner (the sign fix negates both rows' columns left);
// rows 0 from the start (their scale 1 as given); both columns on rows 1 and 2 only
TEST_F(DenseReduceTest, ASignFixAndZeroRows) {
  const ScaledColumns minus{.rows = std::vector(4, Rational(1)),
                            .cols = {Rational(1), Rational(1)},
                            .k = {{Rational(-1), Rational(0)},
                                  {Rational(0), Rational(1)},
                                  {Rational(0), Rational(0)},
                                  {Rational(0), Rational(0)}}};
  expectBoth(minus, 2, true);
  const ScaledReduction fixed = reduce(x, minus, 2);
  ASSERT_TRUE(fixed.has_value());
  ASSERT_EQ(fixed->size(), 1U); // the sign fix alone
  EXPECT_NEAR(x.approx(fixed->front().angle).real(), 2 * std::numbers::pi, 1e-12);
  // (3, 4)/5 and (−4, 3)/5 on rows 1 and 2: each column's moves only, the rows 0 and 3 untouched
  const ScaledColumns pair{.rows = std::vector(4, Rational(1)),
                           .cols = {*math::divide(Rational(1), Rational(25)), *math::divide(Rational(1), Rational(25))},
                           .k = {{Rational(0), Rational(0)},
                                 {Rational(3), Rational(-4)},
                                 {Rational(4), Rational(3)},
                                 {Rational(0), Rational(0)}}};
  expectBoth(pair, 2, true);
  expectBoth(pair, 2, true, true);
}

// Complex orthonormal columns (a change of basis of complex vectors): Ry and Rz rotations, simulated in doubles with
// the writer's semantics (Ry as above; Rz(θ) multiplies lo by e^(−iθ/2) and hi by e^(iθ/2)), take V to the first
// columns of the identity. (1, i)/√2 takes the three rotations of PhasedValues' example; (1, i) and (1, −i), orthogonal
// only with the conjugate; columns of the Fourier transform on 8 rows; (1, i/2, 1)/(3/2) on disjoint rows; products of
// drawn 2 × 2 unitaries of eighth roots of unity on 4 and 8 rows, in both orders. Phases that are no rational multiple
// of π (2 + i): each list reduced to the identity or declined, never an angle a file cannot write. A real V takes Ry
// rotations alone.
class ComplexReduceTest : public DenseReduceTest {
protected:
  using Columns = std::vector<std::vector<XId>>; // rows × columns
  XId q(std::int64_t p, std::int64_t d) {
    return x.number(*math::Rational::fraction(math::Integer(p), math::Integer(d)));
  }
  XId complex(XId a, XId b) { return x.add(a, x.mul(b, x.imag())); }

  // V's columns as given, each over its norm (its Hermitian one, math::squared_norm)
  Columns normalized(const Columns &v) {
    Columns out = v;
    for (std::size_t c = 0; c < v.front().size(); ++c) {
      std::vector<XId> column;
      for (const std::vector<XId> &row : v) {
        column.push_back(row[c]);
      }
      const XId norm = x.sqrt(math::squared_norm(x, column));
      for (std::size_t r = 0; r < v.size(); ++r) {
        out[r][c] = x.quotient(v[r][c], norm);
      }
    }
    return out;
  }

  // the rotations applied to V in doubles: the first columns of the identity; the count of Rz rotations (where
  // `declines`, a reduction declined is none)
  std::size_t expectIdentity(const Columns &v, unsigned d, bool sparsest = false, bool declines = false) {
    const ScaledReduction rotations = reduce(x, v, d, sparsest);
    EXPECT_TRUE(declines || rotations.has_value());
    if (!rotations.has_value()) {
      return 0;
    }
    std::vector<std::vector<std::complex<double>>> m(v.size(), std::vector<std::complex<double>>(v.front().size()));
    for (std::size_t r = 0; r < v.size(); ++r) {
      for (std::size_t c = 0; c < v.front().size(); ++c) {
        m[r][c] = x.approx(v[r][c]);
      }
    }
    std::size_t turns = 0;
    for (const TwoLevel &t : *rotations) {
      EXPECT_EQ(x.is_real(t.angle), math::Truth::yes) << x.text(t.angle);
      EXPECT_TRUE(circuit::writable(x, t.angle, true) && circuit::writable(x, x.neg(t.angle), true)) << x.text(t.angle);
      const std::uint64_t mask = std::uint64_t{1} << t.bit;
      const std::uint64_t lo = t.at & ~mask;
      const double half = x.approx(t.angle).real() / 2;
      turns += t.gate == TwoLevelGate::rz ? 1 : 0;
      for (std::size_t c = 0; c < v.front().size(); ++c) {
        const std::complex<double> l = m[lo][c];
        const std::complex<double> h = m[lo | mask][c];
        if (t.gate == TwoLevelGate::rz) {
          m[lo][c] = std::polar(1.0, -half) * l;
          m[lo | mask][c] = std::polar(1.0, half) * h;
        } else {
          m[lo][c] = (std::cos(half) * l) - (std::sin(half) * h);
          m[lo | mask][c] = (std::sin(half) * l) + (std::cos(half) * h);
        }
      }
    }
    for (std::size_t r = 0; r < v.size(); ++r) {
      for (std::size_t c = 0; c < v.front().size(); ++c) {
        EXPECT_NEAR(std::abs(m[r][c] - std::complex<double>(r == c ? 1.0 : 0.0)), 0.0, 1e-9) << r << ", " << c;
      }
    }
    return turns;
  }

  // a 2 × 2 unitary [a, −conj b; b, conj a]/‖(a, b)‖: a and b drawn among 1, 2 and 0 times eighth roots of unity,
  // or where `gaussian`, Gaussian integers (2 + i: phases no rational multiple of π)
  Columns unitary(std::mt19937 &rng, bool gaussian = false) {
    std::uniform_int_distribution<std::int64_t> pick(-2, 2);
    std::uniform_int_distribution<std::int64_t> turn(0, 7);
    const auto draw = [&] {
      return gaussian ? complex(x.number(Rational(pick(rng))), x.number(Rational(pick(rng))))
                      : x.mul(x.number(Rational(pick(rng))),
                              x.root(*math::Rational::fraction(math::Integer(turn(rng)), math::Integer(8))));
    };
    XId a = draw();
    const XId b = draw();
    if (x.is_zero(a) == math::Truth::yes && x.is_zero(b) == math::Truth::yes) {
      a = x.number(Rational(1));
    }
    return normalized({{a, x.neg(x.conj(b))}, {b, x.conj(a)}});
  }
  // the Kronecker product of two blocks, its first `columns` columns
  static Columns kron(math::ExactExprs &x, const Columns &a, const Columns &b, std::size_t columns) {
    Columns out(a.size() * b.size(), std::vector<XId>(columns));
    for (std::size_t r = 0; r < out.size(); ++r) {
      for (std::size_t c = 0; c < columns; ++c) {
        out[r][c] = x.mul(a[r / b.size()][c / b.front().size()], b[r % b.size()][c % b.front().size()]);
      }
    }
    return out;
  }
};

TEST_F(ComplexReduceTest, TheExample) {
  const Columns v = normalized({{x.number(Rational(1))}, {x.imag()}});
  EXPECT_EQ(expectIdentity(v, 1), 2U); // Rz on the pair, Ry, Rz taking e^(iπ/4) to 1
  const ScaledReduction rotations = reduce(x, v, 1);
  ASSERT_TRUE(rotations.has_value());
  ASSERT_EQ(rotations->size(), 3U);
  EXPECT_EQ((*rotations)[0].gate, TwoLevelGate::rz);
  EXPECT_NEAR(x.approx((*rotations)[0].angle).real(), -std::numbers::pi / 2, 1e-12);
  EXPECT_EQ((*rotations)[1].gate, TwoLevelGate::ry);
  EXPECT_NEAR(x.approx((*rotations)[1].angle).real(), -std::numbers::pi / 2, 1e-12);
  EXPECT_EQ((*rotations)[2].gate, TwoLevelGate::rz);
  EXPECT_NEAR(x.approx((*rotations)[2].angle).real(), std::numbers::pi / 2, 1e-12);
}

// (1, i) and (1, −i) on rows 0 and 1 of four (a row left for the last column's phase: a full basis, as many columns as
// rows, has none, and declines, as a real one's −1 does)
TEST_F(ComplexReduceTest, OrthogonalOnlyWithTheConjugate) {
  const XId one = x.number(Rational(1));
  const XId zero = x.number(Rational(0));
  expectIdentity(normalized({{one, one}, {x.imag(), x.neg(x.imag())}, {zero, zero}, {zero, zero}}), 2);
  expectIdentity(normalized({{one, one}, {x.imag(), x.neg(x.imag())}, {zero, zero}, {zero, zero}}), 2, true);
}

TEST_F(ComplexReduceTest, FourierColumns) {
  Columns v(8, std::vector<XId>(3));
  for (std::size_t r = 0; r < 8; ++r) {
    for (std::size_t c = 0; c < 3; ++c) {
      v[r][c] = x.quotient(
          x.root(*math::Rational::fraction(math::Integer(static_cast<std::int64_t>((r * c) % 8)), math::Integer(8))),
          x.sqrt(x.number(Rational(8))));
    }
  }
  EXPECT_GT(expectIdentity(v, 3), 0U);
  expectIdentity(v, 3, true);
}

TEST_F(ComplexReduceTest, DisjointColumnsOfAnImaginaryEntry) {
  const XId zero = x.number(Rational(0));
  const XId one = x.number(Rational(1));
  const XId half = x.mul(q(1, 2), x.imag());
  Columns v(8, std::vector<XId>(2, zero));
  for (std::size_t r = 0; r < 3; ++r) {
    v[r][0] = r == 1 ? half : one;
    v[r + 4][1] = r == 1 ? half : one;
  }
  expectIdentity(normalized(v), 3, true);
}

TEST_F(ComplexReduceTest, ProductsOfDrawnUnitaries) {
  std::mt19937 rng(3); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int round = 0; round < 6; ++round) {
    const Columns a = unitary(rng);
    const Columns b = unitary(rng);
    expectIdentity(kron(x, a, b, 2), 2);
    expectIdentity(kron(x, a, b, 3), 2, true);
    expectIdentity(kron(x, kron(x, a, b, 4), unitary(rng), 3), 3);
  }
}

TEST_F(ComplexReduceTest, PhasesNoRationalMultipleOfPiAreRightOrDeclined) {
  std::mt19937 rng(4); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int round = 0; round < 6; ++round) {
    const Columns a = unitary(rng, true);
    const Columns b = unitary(rng, true);
    expectIdentity(kron(x, a, b, 2), 2, false, true);
    expectIdentity(kron(x, kron(x, a, b, 4), unitary(rng, true), 3), 3, false, true);
  }
}

// Short lists of phases that are no rational multiple of π are reduced, not only declined: (2 + i, 1)/√6 alone, with
// (1, −2 + i)/√6 (orthogonal) on rows 0 and 1 of four, and the two columns of drawn Gaussian 2 × 2 unitaries there.
TEST_F(ComplexReduceTest, ShortListsOfArbitraryPhasesAreReduced) {
  const XId one = x.number(Rational(1));
  const XId zero = x.number(Rational(0));
  const XId twoAndI = complex(x.number(Rational(2)), one);
  expectIdentity(normalized({{twoAndI}, {one}}), 1);
  expectIdentity(normalized({{twoAndI, one}, {one, complex(x.number(Rational(-2)), one)}, {zero, zero}, {zero, zero}}),
                 2);
  std::mt19937 rng(6); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int round = 0; round < 6; ++round) {
    Columns v = unitary(rng, true);
    v.push_back({zero, zero});
    v.push_back({zero, zero});
    expectIdentity(v, 2);
  }
}

// A refused meter stops a complex reduction where it is refused: in a scope of one step, the reduction of sixteen
// rows and four columns of the Fourier transform declines, and builds under a tenth of the exact nodes the whole
// reduction builds (counted work, each run on a fresh store of its own).
TEST_F(ComplexReduceTest, ARefusedMeterStopsAComplexReduction) {
  const auto built = [](bool refused) {
    math::Context c;
    math::Formulas f;
    math::ExactExprs e(c, f);
    std::vector<std::vector<XId>> v(16, std::vector<XId>(4));
    for (std::size_t r = 0; r < 16; ++r) {
      for (std::size_t col = 0; col < 4; ++col) {
        v[r][col] = e.quotient(e.root(*math::Rational::fraction(
                                   math::Integer(static_cast<std::int64_t>((r * col) % 16)), math::Integer(16))),
                               e.number(Rational(4)));
      }
    }
    const std::size_t before = e.size();
    if (refused) {
      const math::MeterScope scope(c, math::ScopeKind::attempt, 1);
      const auto result = reduce(e, v, 4);
      EXPECT_FALSE(result.has_value());
      if (!result)
        EXPECT_EQ(result.error(), select::UnfinishedReason::budget);
      EXPECT_TRUE(scope.refusal().has_value());
    } else {
      EXPECT_TRUE(reduce(e, v, 4).has_value());
    }
    return e.size() - before;
  };
  const std::size_t whole = built(false);
  EXPECT_LT(10 * built(true), whole);
}

// A column whose realness is not decided takes the real reduction (Ry alone, as before complex columns were taken):
// (1, √z) with z = arccos(1/3) − π/4 − arccos(4√2/9)/2, which is 0 but whose sign no precision decides.
TEST_F(ComplexReduceTest, AColumnNotDecidedRealTakesTheRealReduction) {
  const std::expected<XId, math::Error> z = x.parse("arccos(1/3) - 1/4 * pi - 1/2 * arccos(4/9 * sqrt(2))");
  ASSERT_TRUE(z.has_value());
  const XId root = x.sqrt(*z);
  ASSERT_EQ(x.is_real(root), math::Truth::unknown);
  const Columns v{{x.number(Rational(1))}, {root}};
  const std::expected<std::vector<TwoLevel>, select::UnfinishedReason> real = tree::reduceValues(x, v, 1, {0});
  const ScaledReduction got = reduce(x, v, 1);
  ASSERT_TRUE(real.has_value());
  ASSERT_TRUE(got.has_value());
  ASSERT_EQ(got->size(), real->size());
  for (std::size_t k = 0; k < got->size(); ++k) {
    EXPECT_EQ((*got)[k].gate, TwoLevelGate::ry);
    EXPECT_EQ((*got)[k].angle, (*real)[k].angle);
  }
}

TEST_F(ComplexReduceTest, ARealVectorTakesRyAlone) {
  const XId one = x.number(Rational(1));
  const XId zero = x.number(Rational(0));
  EXPECT_EQ(expectIdentity(normalized({{one, one}, {one, x.number(Rational(-1))}, {zero, zero}, {zero, zero}}), 2), 0U);
  EXPECT_EQ(expectIdentity(normalized({{x.sqrt(x.number(Rational(2)))}, {one}, {x.number(Rational(-1))}, {one}}), 2),
            0U);
}

// A change of basis's rational columns over their norms: the squared norms' arithmetic is charged where it is done,
// its steps growing with the entries' digits (a column of 64 entries of 2,000 and of 8,000 digits).
TEST(DenseScaledWorkTest, TheColumnsNormsAreCharged) {
  const auto steps = [](std::size_t digits) {
    math::Context c(math::Domain(), math::Budget{.compilation_steps = std::uint64_t{1} << 60U});
    math::Formulas f;
    math::ExactExprs e(c, f);
    const math::Integer big = math::Integer::from_decimal("1" + std::string(digits, '0')).value();
    std::vector<std::vector<XId>> vectors(1);
    for (std::int64_t k = 0; k < 64; ++k) {
      vectors.front().push_back(e.number(Rational(big + math::Integer(k))));
    }
    const std::uint64_t before = c.work_spent();
    EXPECT_TRUE(normalizedColumns(e, vectors, 64).has_value());
    return c.work_spent() - before;
  };
  const std::uint64_t small = steps(2000);
  EXPECT_GT(small, 0U);
  EXPECT_GT(steps(8000), 2 * small);
}

// a value that is not rational: no scales (the change of basis keeps its values)
TEST_F(DenseReduceTest, NoScalesForAnIrrationalValue) {
  const XId half = x.number(*math::Rational::fraction(math::Integer(1), math::Integer(2)));
  const std::vector<std::vector<XId>> vectors{{half, x.sqrt(x.number(Rational(3)))}};
  EXPECT_FALSE(normalizedColumns(x, vectors, 2).has_value());
  const std::vector<std::vector<XId>> rational{{half, x.number(Rational(1))}};
  const std::optional<ScaledColumns> scaled = normalizedColumns(x, rational, 2);
  ASSERT_TRUE(scaled.has_value());
  EXPECT_EQ(scaled->cols.front(), *math::divide(Rational(4), Rational(5))); // 1/‖(1/2, 1)‖²
}

} // namespace
} // namespace marble::construct
