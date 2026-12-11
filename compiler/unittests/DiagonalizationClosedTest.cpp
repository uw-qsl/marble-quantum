// The diagonalization's sum in closed form (DiagonalizationClosed.cpp) against the per-size sum (`energies`, the
// oracle): Σ_k |ε(k)| equal at every side 4 to 64 for each stencil the closed form claims (an axis, a primitive offset,
// the nearest neighbours of either sign, a unimodular basis, the diagonals, any of them scaled by 2 and 3 and 4), and
// none claimed for a stencil whose zero set is a curve (unequal coefficients, three classes, a constant term, a side
// too small). The diagonalization is lowered at sides that are powers of 2 only, so those are the sides compared.

#include "CompileFixture.h"
#include "Construct/Diagonalization.h"

namespace marble::compile::testing {
namespace {

using construct::DiagonalizationTerm;
using construct::FourierStencil;

class DiagonalizationClosedTest : public CompileFixture {
protected:
  struct Pair {
    std::int64_t dx;
    std::int64_t dy;
    math::XId h;
  };
  math::ExactExprs &x() { return MarbleDialect::of(&context_).exact(); }
  math::XId num(std::int64_t p, std::int64_t q = 1) {
    return x().number(*math::Rational::fraction(math::Integer(p), math::Integer(q)));
  }
  // the stencil of the pairs ±d, each term h
  static FourierStencil plan(const std::vector<Pair> &pairs) {
    FourierStencil out;
    out.lanes = 1;
    for (const Pair &p : pairs) {
      out.terms.push_back(DiagonalizationTerm{.dx = p.dx, .dy = p.dy, .h = p.h});
      out.terms.push_back(DiagonalizationTerm{.dx = -p.dx, .dy = -p.dy, .h = p.h});
    }
    return out;
  }
  static math::Integer side(std::uint64_t bits) { return math::Integer(static_cast<std::int64_t>(bits)); }
  // the per-size sum of |ε| at the side 2^bits
  math::XId perSize(const FourierStencil &p, std::uint64_t bits) {
    const auto all = construct::energies(x(), p, std::uint64_t{1} << bits);
    EXPECT_TRUE(all.has_value()) << (all.has_value() ? "" : all.error());
    std::vector<math::XId> moduli{num(0)};
    if (all) {
      for (const construct::Energy &e : *all) {
        moduli.push_back(e.weight);
      }
    }
    return x().add(moduli);
  }
  // closed − per-size is zero: by its form if the engine proves it, else below 10^-30 (a ball)
  void expectEqual(const FourierStencil &p, std::uint64_t bits, const std::string &what) {
    const std::optional<math::XId> closed = construct::closedSum(x(), p, side(bits));
    ASSERT_TRUE(closed.has_value()) << what << " at side 2^" << bits;
    const math::XId diff = x().abs(x().sub(*closed, perSize(p, bits)));
    if (x().is_zero(diff) == math::Truth::yes) {
      return;
    }
    const math::XId tiny = x().number(*math::Rational::fraction(math::Integer(1), math::power2(100)));
    EXPECT_EQ(x().less(diff, tiny), math::Truth::yes) << what << " at side 2^" << bits << ": " << x().text(diff);
  }
  void expectAllSides(const std::vector<Pair> &pairs, const std::string &what, std::uint64_t first = 2,
                      std::uint64_t last = 6) {
    for (std::uint64_t bits = first; bits <= last; ++bits) {
      expectEqual(plan(pairs), bits, what);
    }
  }
};

TEST_F(DiagonalizationClosedTest, AnAxis) {
  expectAllSides({{.dx = 1, .dy = 0, .h = num(1)}}, "x axis");
  expectAllSides({{.dx = 0, .dy = 1, .h = num(-3, 2)}}, "y axis, negative coefficient");
  expectAllSides({{.dx = 1, .dy = 1, .h = num(2)}}, "a diagonal alone");
  expectAllSides({{.dx = 2, .dy = 1, .h = num(1, 3)}}, "offset (2, 1)");
  expectAllSides({{.dx = 3, .dy = -2, .h = num(1)}}, "offset (3, -2)");
}

TEST_F(DiagonalizationClosedTest, TheNearestNeighbours) {
  expectAllSides({{.dx = 1, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 1, .h = num(1)}}, "nearest neighbours");
  expectAllSides({{.dx = 1, .dy = 0, .h = num(-3, 2)}, {.dx = 0, .dy = 1, .h = num(-3, 2)}}, "negative coefficient");
  expectAllSides({{.dx = 1, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 1, .h = num(-1)}}, "opposite signs");
  expectAllSides({{.dx = 1, .dy = 0, .h = x().sqrt(num(2))}, {.dx = 0, .dy = 1, .h = x().sqrt(num(2))}},
                 "an irrational coefficient");
  expectAllSides({{.dx = 1, .dy = 0, .h = num(1)}, {.dx = 1, .dy = 1, .h = num(-1)}}, "a unimodular basis");
  expectAllSides({{.dx = 2, .dy = 1, .h = num(1)}, {.dx = 1, .dy = 1, .h = num(1)}}, "another basis");
}

TEST_F(DiagonalizationClosedTest, TheDiagonals) {
  expectAllSides({{.dx = 1, .dy = 1, .h = num(1)}, {.dx = 1, .dy = -1, .h = num(1)}}, "diagonals");
  expectAllSides({{.dx = 1, .dy = 1, .h = num(1)}, {.dx = 1, .dy = -1, .h = num(-1)}}, "diagonals of opposite signs");
  expectAllSides({{.dx = 2, .dy = 1, .h = num(1)}, {.dx = 0, .dy = 1, .h = num(1)}}, "a determinant of 2");
  expectAllSides({{.dx = 3, .dy = 1, .h = num(1)}, {.dx = 1, .dy = 1, .h = num(-1)}},
                 "a determinant of 2, odd offsets, opposite signs");
}

// An odd determinant (not only ±1) is a unit mod 2^m: the nearest neighbours' value
TEST_F(DiagonalizationClosedTest, AnOddDeterminant) {
  expectAllSides({{.dx = 1, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 3, .h = num(1)}}, "(1, 0) and (0, 3)");
  expectAllSides({{.dx = 3, .dy = 1, .h = num(1)}, {.dx = 1, .dy = 2, .h = num(-1)}}, "a determinant of 5");
}

// Offsets near 2^62: the determinant is taken in 128 bits (no overflow), the class is a closed form or none
TEST_F(DiagonalizationClosedTest, HugeOffsetsDoNotOverflow) {
  const auto big = static_cast<std::int64_t>(std::uint64_t{1} << 62U);
  // its value too: the per-size sum reduces the offsets mod L first, so the oracle is cheap at side 64
  expectEqual(plan({{.dx = big + 1, .dy = 0, .h = num(1)}, {.dx = 0, .dy = big + 1, .h = num(1)}}), 6,
              "huge offsets, an odd determinant");
  EXPECT_FALSE(construct::closedSum(x(), plan({{big, 1, num(1)}, {2, big, num(1)}}), side(6)).has_value())
      << "a determinant 2 (mod 4) with d₁ + d₂ of mixed parity has no form";
}

TEST_F(DiagonalizationClosedTest, AScaledStencil) {
  expectAllSides({{.dx = 2, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 2, .h = num(1)}}, "range 2", 3);
  expectAllSides({{.dx = 4, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 4, .h = num(1)}}, "range 4", 4, 6);
  expectAllSides({{.dx = 3, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 3, .h = num(1)}}, "range 3: odd");
  expectAllSides({{.dx = 2, .dy = 2, .h = num(1)}, {.dx = 2, .dy = -2, .h = num(1)}}, "range 2 diagonals", 3, 6);
  expectAllSides({{.dx = 2, .dy = 0, .h = num(1)}}, "range 2 axis", 3, 6);
}

TEST_F(DiagonalizationClosedTest, WhatHasNoClosedFormIsLeftToTheSum) {
  const auto none = [&](const std::vector<Pair> &pairs, std::uint64_t bits, const std::string &what) {
    EXPECT_FALSE(construct::closedSum(x(), plan(pairs), side(bits)).has_value()) << what;
  };
  none({{.dx = 1, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 1, .h = num(2)}}, 4,
       "unequal coefficients: the zero set is a curve");
  none({{.dx = 1, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 1, .h = num(1)}, {.dx = 1, .dy = 1, .h = num(1)}}, 4,
       "three classes");
  none({{.dx = 1, .dy = 0, .h = num(1)}, {.dx = 2, .dy = 0, .h = num(1)}}, 4, "parallel offsets");
  none({{.dx = 0, .dy = 0, .h = num(1)}, {.dx = 1, .dy = 0, .h = num(1)}}, 4, "a constant term");
  none({{.dx = 1, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 1, .h = num(1)}}, 1, "a side below 4");
  none({{.dx = 4, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 4, .h = num(1)}}, 3, "range 4 on a side of 8");
  none({{.dx = 2, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 1, .h = num(1)}}, 4,
       "a determinant of 2 with d₁ + d₂ odd (8|H| against the true 16|H| at L = 4)");
  none({{.dx = 2, .dy = 1, .h = num(1)}, {.dx = 0, .dy = 2, .h = num(1)}}, 4, "a determinant of 4");
  // a coefficient that is zero is no class: the nearest neighbours of x alone
  EXPECT_TRUE(construct::closedSum(x(), plan({{1, 0, num(1)}, {0, 1, num(0)}}), side(4)).has_value());
}

// 2^100: the sum is an expression of a few nodes, not L² terms
TEST_F(DiagonalizationClosedTest, AtTwoToTheHundred) {
  // the work is that of a handful of nodes: against side 2^4 it grows with the bits of the angle (sin and cos of
  // π/2^m), not with L² (a factor of 25 in m, 4 for slack; the sum at 2^100 would be 2^200 terms)
  const auto spent = [&](std::uint64_t bits) {
    const std::uint64_t before = x().context().work_spent();
    const std::optional<math::XId> closed =
        construct::closedSum(x(), plan({{.dx = 1, .dy = 0, .h = num(1)}, {.dx = 0, .dy = 1, .h = num(1)}}), side(bits));
    EXPECT_TRUE(closed.has_value());
    EXPECT_EQ(closed.has_value() ? x().less(num(0), *closed) : math::Truth::no, math::Truth::yes);
    return x().context().work_spent() - before;
  };
  const std::uint64_t small = spent(4);
  EXPECT_LE(spent(100), std::uint64_t{4} * (100 / 4) * std::max<std::uint64_t>(small, 1));
}

} // namespace
} // namespace marble::compile::testing
