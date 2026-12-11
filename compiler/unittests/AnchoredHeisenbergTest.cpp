// The J1–J2 Heisenberg model on an L × L torus as local pieces (eval/programs/j1j2_heisenberg_torus.mb). Each bond
// is shared by two plaquettes, so the family is reindexed and averaged to the plaquette's window of four spins
// α = L²·σ₁(plaquette) = 12 / 13.6 / 16.8 at L = 4, J2 = 1/2 / 3/10 / 7/10.

#include "AnchoredFixture.h"

namespace marble::compile::testing {
namespace {

std::string heisenberg() {
  Program p("L >= 2", "2 ^ (L * L)", "  marble.const @J1\n  marble.const @J2\n");
  const std::string at = "$x * L + $y";
  const std::string right = "(($x + 1) mod L * L) + $y";
  const std::string up = "$x * L + (($y + 1) mod L)";
  const std::string both = "(($x + 1) mod L * L) + (($y + 1) mod L)";
  // S·S = ¼ (X X + Y Y + Z Z) on the spins at the positions a and b
  const auto spins = [&](const std::string &a, const std::string &b) {
    return p.scale("1/4", p.add({p.matmul({p.comp(pauliX(a)), p.comp(pauliX(b))}),
                                 p.matmul({p.comp(pauliY(a)), p.comp(pauliY(b))}),
                                 p.matmul({p.comp(pauliZ(a)), p.comp(pauliZ(b))})}));
  };
  const std::string result = p.add(
      {p.sum("x", "L",
             [&] { return p.sum("y", "L", [&] { return p.scale("@J1", p.add({spins(at, right), spins(at, up)})); }); }),
       p.sum("x", "L", [&] {
         return p.sum("y", "L", [&] { return p.scale("@J2", p.add({spins(at, both), spins(right, up)})); });
       })});
  return p.finish(result);
}

// the operator on basis states: S·S is +¼ on equal spins, −¼ on unequal ones with ½ to the swapped state
Matrix oracle(std::int64_t l, double j1, double j2) {
  return [=](const Value &row, const Value &col) -> std::complex<double> {
    const std::int64_t c = col[0];
    double total = 0;
    const auto bond = [&](std::int64_t a, std::int64_t b, double j) {
      const bool equal = bitOf(c, a) == bitOf(c, b);
      if (row[0] == c) {
        total += j * (equal ? 0.25 : -0.25);
      } else if (!equal && row[0] == bitxor(c, pow2(a) + pow2(b))) {
        total += j * 0.5;
      }
    };
    const auto s = [&](std::int64_t x, std::int64_t y) { return (((x + l) % l) * l) + ((y + l) % l); };
    for (std::int64_t x = 0; x < l; ++x) {
      for (std::int64_t y = 0; y < l; ++y) {
        bond(s(x, y), s(x + 1, y), j1);
        bond(s(x, y), s(x, y + 1), j1);
        bond(s(x, y), s(x + 1, y + 1), j2);
        bond(s(x + 1, y), s(x, y + 1), j2);
      }
    }
    return total;
  };
}

// α = L²·σ₁(plaquette) at L = 4; as written (the bonds of one cell) the window gives 15.3137 / 15.4263 / 16.8
TEST_F(AnchoredTest, J1J2PlaquetteAtHalf) {
  consts_ = {{"J1", "1"}, {"J2", "1/2"}};
  expectAlpha(heisenberg(), {{"L", "4"}}, 12.0);
}

TEST_F(AnchoredTest, J1J2PlaquetteBelowHalf) {
  consts_ = {{"J1", "1"}, {"J2", "3/10"}};
  expectAlpha(heisenberg(), {{"L", "4"}}, 13.6);
}

TEST_F(AnchoredTest, J1J2PlaquetteAboveHalf) {
  consts_ = {{"J1", "1"}, {"J2", "7/10"}};
  expectAlpha(heisenberg(), {{"L", "4"}}, 16.8);
}

TEST_F(AnchoredTest, J1J2Circuits) {
  consts_ = {{"J1", "1"}, {"J2", "1/2"}};
  expectOperator(heisenberg(), {{"L", 2}}, pow2(4), oracle(2, 1.0, 0.5));
  EXPECT_GT(deviation(heisenberg(), {{"L", 2}}, 16, oracle(2, 1.0, -0.5)), 0.1);
  consts_ = {{"J1", "1"}, {"J2", "3/10"}};
  expectOperator(heisenberg(), {{"L", 3}}, pow2(9), oracle(3, 1.0, 0.3), {0, 77});
}

} // namespace
} // namespace marble::compile::testing
