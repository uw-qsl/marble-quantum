// The weighted blocks: block matrices of dense blocks encoded at α = A ≈ ‖M‖₂, M the blocks'
// α, in place of the LCU's Σ α_k; each case's headline holds the blocks combinator, and every circuit is simulated.

#include "BlocksFixture.h"

namespace marble::compile::testing {
namespace {

// 2 × 2 levels, every block present: M's norm, and the LCU's sum above it.
TEST_F(BlocksTest, TwoByTwoFull) {
  expectBlocks(2, {{0, 0, random(2, 2, 1)}, {0, 1, random(2, 2, 2)}, {1, 0, random(2, 2, 3)}, {1, 1, random(2, 2, 4)}});
  expectBlocks(2, {{0, 0, random(2, 2, 5)}, {0, 1, random(2, 2, 6)}, {1, 0, random(2, 2, 7)}, {1, 1, random(2, 2, 8)}});
}

// Where σ₁ and the Perron vectors are rational, A is ‖M‖₂ exactly: identity blocks give M = all ones, A = 2.
TEST_F(BlocksTest, ExactWhereRational) {
  const Block id{{1, 0}, {0, 1}};
  const compiler::ResultReport head = expectBlocks(2, {{0, 0, id}, {0, 1, id}, {1, 0, id}, {1, 1, id}}, false, true);
  EXPECT_EQ(head.alpha.expression, "2");
  const Block two{{2, 0}, {0, 2}};
  expectBlocks(2, {{0, 0, id}, {0, 1, two}, {1, 0, two}, {1, 1, id}}, false, true); // M = [[1, 2], [2, 1]]: 3
}

// The Carleman matrix's shape: 3 × 3 levels, the diagonal and the three above it.
TEST_F(BlocksTest, UpperTriangularThree) {
  std::uint32_t seed = 10;
  std::vector<Term> terms;
  for (const auto &[r, c] : std::vector<std::pair<int, int>>{{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}}) {
    terms.push_back({r, c, random(2, 2, seed++)});
  }
  expectBlocks(3, terms);
}

TEST_F(BlocksTest, FullThree) {
  std::uint32_t seed = 20;
  std::vector<Term> terms;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      terms.push_back({r, c, random(2, 2, seed++)});
    }
  }
  expectBlocks(3, terms);
}

// A pattern with a block missing, and one with only two blocks (a pair that shares neither a row nor a column: two
// components of the pattern's graph, A their larger norm).
TEST_F(BlocksTest, AMissingBlock) {
  std::uint32_t seed = 30;
  std::vector<Term> terms;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      if (r != 2 || c != 1) {
        terms.push_back({r, c, random(2, 2, seed++)});
      }
    }
  }
  expectBlocks(3, terms);
  expectBlocks(3, {{0, 2, random(2, 2, 40)}, {1, 0, random(2, 2, 41)}});
  expectBlocks(3, {{0, 0, random(2, 2, 42)}, {2, 2, random(2, 2, 43)}, {0, 2, random(2, 2, 44)}});
}

// One block shape repeated, several scales, a negative one.
TEST_F(BlocksTest, RepeatedBlockShape) {
  const Block b = random(2, 2, 50);
  expectBlocks(2, {{0, 0, b}, {0, 1, b}, {1, 1, b}});
  expectBlocks(3, {{0, 0, b}, {1, 1, b}, {2, 2, b}, {0, 1, b}, {1, 2, b}});
}

TEST_F(BlocksTest, ScaledTerms) { // rectangular: a square site block's compression would reach σ₁ below the blocks
  setNodes(kWideNodes);
  const Block b = random(2, 3, 60);
  expectBlocks(2, {{0, 0, b, "3/2", 1.5}, {0, 1, random(2, 3, 61)}, {1, 1, b, "-2", -2.0}});
  expectBlocks(2, {{0, 0, random(2, 3, 62)}, {1, 0, random(2, 3, 63), "1/3", 1.0 / 3.0}});
}

// A term scaled by 1: its class holds the scale node over itself once normalization's 1·X = X is merged in, a cycle the
// block reader walked into forever.
TEST_F(BlocksTest, AUnitScale) {
  const Block b = random(2, 2, 64);
  expectBlocks(2, {{0, 0, b, "1", 1.0}, {0, 1, random(2, 2, 65)}, {1, 1, b, "1", 1.0}});
}

// Rectangular blocks, both ways.
TEST_F(BlocksTest, RectangularBlocks) {
  setNodes(kWideNodes);
  expectBlocks(
      3, {{0, 0, random(2, 3, 70)}, {0, 1, random(2, 3, 71)}, {1, 1, random(2, 3, 72)}, {2, 2, random(2, 3, 76)}});
  expectBlocks(
      3, {{0, 0, random(3, 2, 73)}, {1, 0, random(3, 2, 74)}, {1, 1, random(3, 2, 75)}, {2, 0, random(3, 2, 77)}});
}

// A summand that is not a block of the pattern (a dense table of the whole matrix) is summed to the blocks.
TEST_F(BlocksTest, ASummandOutsideThePattern) {
  const compiler::ResultReport head =
      expectBlocks(2, {{0, 0, random(2, 2, 80)}, {0, 1, random(2, 2, 81)}, {1, 1, random(2, 2, 82)}}, true);
}

// What the blocks do not take: a block whose α reads N (a ramp, α = N: the weights are numbers fixed at compile time),
// a pair repeated (an LCU of the two, merged), and one block alone.
TEST_F(BlocksTest, WhatItLeavesToTheLCU) {
  const std::string level = R"(!marble.matrix<["2"], ["2"]>)";
  const std::string ramp = R"(!marble.matrix<["N"], ["N"]>)";
  const std::string whole = R"(!marble.matrix<["2", "N"], ["2", "N"]>)";
  const std::string text = R"mb(marble.program "N >= 1" {
    %e0 = marble.comp "i", "j" (#marble.scalar<"[$i == 0] * [$j == 0]">) : )mb" +
                           level + R"mb(
    %e1 = marble.comp "i", "j" (#marble.scalar<"[$i == 1] * [$j == 1]">) : )mb" +
                           level + R"mb(
    %w = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($i + 1)">) : )mb" +
                           ramp + R"mb(
    %k0 = marble.kron %e0, %w : ()mb" +
                           level + ", " + ramp + ") -> " + whole + R"mb(
    %k1 = marble.kron %e1, %w : ()mb" +
                           level + ", " + ramp + ") -> " + whole + R"mb(
    %s = marble.add %k0, %k1 : ()mb" +
                           whole + ", " + whole + ") -> " + whole + R"mb(
    marble.return %s : )mb" +
                           whole + "\n}";
  EXPECT_EQ(headline(text, {{"N", 3}}).find("blocks⟨Schur"), std::string::npos);
}

} // namespace
} // namespace marble::compile::testing
