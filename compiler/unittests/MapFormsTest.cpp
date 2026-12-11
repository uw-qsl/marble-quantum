// The map's constants and equated tracks: a row component pinned to a constant (the
// state z of the Carleman matrix), a column component pinned to one (z†), and a row built from several column
// components that must agree (the sites' copies). Every case: the map at α = 1, the lemma's counts the circuit's, the
// circuit the matrix on every column, at several sizes, with padding.

#include "MapFormsFixture.h"

namespace marble::compile::testing {
namespace {

// Qubits n × Range 3 ← Unit: the basis state |0⟩, at every n, its padding both in the rows and none in the columns.
TEST_F(MapFormsTest, ConstantRows) {
  const std::string z = program("[$a.1 == 0] * [$a.2 == 0]", {"2^n", "3"}, {});
  for (const std::int64_t n : {1, 2, 3, 4}) {
    expectMap(z, {{"n", n}}, {pow2(n), 3}, {},
              [](const Value &row, const Value &) { return eq(row[0] == 0 && row[1] == 0); });
  }
  // the constant is not 0, and not one stored value: every k from 0 to past the shape on Range 5 × Range 3; a k outside
  // the shape makes the matrix ⟦0⟧, which normalization sees before a construction does
  for (const std::int64_t k : {0, 1, 4, 5, 7, 8, 9}) {
    for (const std::int64_t j : {0, 2, 3}) {
      const std::string text =
          program("[$a.1 == " + std::to_string(k) + "] * [$a.2 == " + std::to_string(j) + "]", {"5", "3"}, {});
      const Matrix matrix = [=](const Value &row, const Value &) { return eq(row[0] == k && row[1] == j); };
      if (k < 5 && j < 3) {
        expectMap(text, {{"n", 1}}, {5, 3}, {}, matrix);
      } else {
        expectEncodesAt(text, {{"n", 1}}, {5, 3}, {}, matrix);
      }
    }
  }
  expectMap(program("[$a.2 == 1] * [$a.1 == 2^n - 1] * [$a.3 == 0]", {"2^n", "3", "4"}, {}), {{"n", 3}}, {8, 3, 4}, {},
            [](const Value &row, const Value &) { return eq(row[0] == 7 && row[1] == 1 && row[2] == 0); });
  // a weight beside the pins: α = |c|
  expectEncodesAt(program("-3 * [$a.1 == 1] * [$a.2 == 1]", {"4", "3"}, {}), {{"n", 1}}, {4, 3}, {},
                  [](const Value &row, const Value &) { return -3.0 * eq(row[0] == 1 && row[1] == 1); });
}

// Its mirror, z†: a column pinned to a constant; a constant past a padded component's codes is padding the flag
// removes.
TEST_F(MapFormsTest, ConstantColumns) {
  const std::string zt = program("[$b.1 == 0] * [$b.2 == 0]", {}, {"2^n", "3"});
  for (const std::int64_t n : {1, 2, 3, 4}) {
    expectMap(zt, {{"n", n}}, {}, {pow2(n), 3},
              [](const Value &, const Value &col) { return eq(col[0] == 0 && col[1] == 0); });
  }
  for (const std::int64_t k : {0, 2, 3, 4, 7, 8}) {
    const std::string kText = std::to_string(k);
    const Matrix one = [=](const Value &, const Value &col) { return eq(col[0] == k); };
    const Matrix two = [=](const Value &, const Value &col) { return eq(col[0] == k && col[1] == 2); };
    if (k < 3) {
      expectMap(program("[$b == " + kText + "]", {}, {"3"}), {{"n", 1}}, {}, {3}, one);
    } else {
      expectEncodesAt(program("[$b == " + kText + "]", {}, {"3"}), {{"n", 1}}, {}, {3}, one);
    }
    if (k < 5) {
      expectMap(program("[$b.1 == " + kText + "] * [$b.2 == 2]", {}, {"5", "3"}), {{"n", 1}}, {}, {5, 3}, two);
    } else {
      expectEncodesAt(program("[$b.1 == " + kText + "] * [$b.2 == 2]", {}, {"5", "3"}), {{"n", 1}}, {}, {5, 3}, two);
    }
  }
}

// Constants beside the maps they do not touch: a row and a column pinned together, a copy and a pinned column.
TEST_F(MapFormsTest, ConstantsBesideAMap) {
  const auto at = [](std::int64_t n) { return Point{{"n", n}}; };
  for (const std::int64_t n : {1, 2, 3}) {
    expectMap(program("[$a.1 == $b.1] * [$a.2 == 2] * [$b.2 == 0]", {"2^n", "3"}, {"2^n", "3"}), at(n), {pow2(n), 3},
              {pow2(n), 3},
              [](const Value &row, const Value &col) { return eq(row[0] == col[0] && row[1] == 2 && col[1] == 0); });
    expectMap(program("[$a == $b.1] * [$b.2 == 1]", {"2^n"}, {"2^n", "3"}), at(n), {pow2(n)}, {pow2(n), 3},
              [](const Value &row, const Value &col) { return eq(row[0] == col[0] && col[1] == 1); });
    expectMap(program("[$a.1 == 3 - $b.2] * [$a.2 == $b.1 xor 1] * [$b.3 == 1]", {"4", "2^n"}, {"2^n", "4", "3"}),
              at(n), {4, pow2(n)}, {pow2(n), 4, 3}, [](const Value &row, const Value &col) {
                return eq(row[0] == 3 - col[1] && row[1] == bitxor(col[0], 1) && col[2] == 1);
              });
  }
}

// a ← b.1 = b.2: the site's copy, with the lower copy hosting the row so that nothing moves.
TEST_F(MapFormsTest, SiteCopies) {
  for (const std::int64_t n : {1, 2, 3, 4}) {
    expectMap(program("[$a == $b.1] * [$a == $b.2]", {"2^n"}, {"2^n", "2^n"}), {{"n", n}}, {pow2(n)},
              {pow2(n), pow2(n)},
              [](const Value &row, const Value &col) { return eq(row[0] == col[0] && row[0] == col[1]); });
  }
  for (const std::int64_t n : {1, 2, 3}) {
    expectMap(program("[$a == $b.1] * [$a == $b.2] * [$a == $b.3]", {"2^n"}, {"2^n", "2^n", "2^n"}), {{"n", n}},
              {pow2(n)}, {pow2(n), pow2(n), pow2(n)}, [](const Value &row, const Value &col) {
                return eq(row[0] == col[0] && row[0] == col[1] && row[0] == col[2]);
              });
  }
}

// The copy on shapes that are padded, or differ: a flag on a column only where equality does not confine it.
TEST_F(MapFormsTest, CopiesWithPadding) {
  const auto copy = [&](const std::string &rows, const std::string &c1, const std::string &c2, std::int64_t m,
                        std::int64_t m1, std::int64_t m2) {
    expectMap(program("[$a == $b.1] * [$a == $b.2]", {rows}, {c1, c2}), {{"n", 1}}, {m}, {m1, m2},
              [](const Value &row, const Value &col) { return eq(row[0] == col[0] && row[0] == col[1]); });
  };
  copy("5", "5", "5", 5, 5, 5);
  copy("3", "3", "5", 3, 3, 5);
  copy("5", "3", "5", 5, 3, 5); // b.2's values 3 and 4 are b.1's past its shape: confined by b.1's flag
  copy("5", "5", "3", 5, 5, 3); // b.2 = 3 is padding that b.1 = 3 equals: b.2's own flag
  copy("6", "5", "7", 6, 5, 7);
  copy("4", "5", "3", 4, 5, 3);
  expectMap(
      program("[$a == $b.1] * [$a == $b.2] * [$a == $b.3]", {"5"}, {"5", "3", "7"}), {{"n", 1}}, {5}, {5, 3, 7},
      [](const Value &row, const Value &col) { return eq(row[0] == col[0] && row[0] == col[1] && row[0] == col[2]); });
}

// A track on either side of the equation, a modular step, a constant row equated with a column, two components copied.
TEST_F(MapFormsTest, EquatedTracks) {
  expectMap(program("[$a == $b.1 + 1] * [$a == $b.2 xor 1]", {"6"}, {"5", "5"}), {{"n", 1}}, {6}, {5, 5},
            [](const Value &row, const Value &col) { return eq(row[0] == col[0] + 1 && row[0] == bitxor(col[1], 1)); });
  expectMap(program("[$a == $b.1] * [$a == ($b.2 + 2) mod 5]", {"5"}, {"5", "5"}), {{"n", 1}}, {5}, {5, 5},
            [](const Value &row, const Value &col) { return eq(row[0] == col[0] && row[0] == (col[1] + 2) % 5); });
  expectMap(program("[$a == 5 - $b.1] * [$a == $b.2 + 3]", {"6"}, {"2^n", "4"}), {{"n", 2}}, {6}, {4, 4},
            [](const Value &row, const Value &col) { return eq(row[0] == 5 - col[0] && row[0] == col[1] + 3); });
  // a constant row equated with a track: [a = k][a = b + 1], and with a plain column, the interval diagonal's
  for (const std::int64_t k : {0, 3, 4, 6}) {
    const std::string text = program("[$a == " + std::to_string(k) + "] * [$a == $b + 1]", {"5"}, {"5"});
    const Matrix matrix = [=](const Value &row, const Value &col) { return eq(row[0] == k && row[0] == col[0] + 1); };
    if (k >= 1 && k < 5) {
      expectMap(text, {{"n", 1}}, {5}, {5}, matrix);
    } else {
      expectEncodesAt(text, {{"n", 1}}, {5}, {5}, matrix); // k = 0 equates b with −1, k past the shape: ⟦0⟧
    }
    expectOtherwise(program("[$a == " + std::to_string(k) + "] * [$a == $b]", {"5"}, {"5"}), {{"n", 1}}, {5}, {5},
                    [=](const Value &row, const Value &col) { return eq(row[0] == k && row[0] == col[0]); });
  }
  for (const std::int64_t n : {1, 2}) {
    expectMap(program("[$a.1 == $b.1] * [$a.1 == $b.3] * [$a.2 == $b.2] * [$a.2 == $b.4]", {"2^n", "3"},
                      {"2^n", "3", "2^n", "3"}),
              {{"n", n}}, {pow2(n), 3}, {pow2(n), 3, pow2(n), 3}, [](const Value &row, const Value &col) {
                return eq(row[0] == col[0] && row[0] == col[2] && row[1] == col[1] && row[1] == col[3]);
              });
  }
  // the rows' order against the columns': the copy of the first row component from the second column component
  expectMap(program("[$a.1 == $b.2] * [$a.1 == $b.3] * [$a.2 == $b.1]", {"3", "2^n"}, {"2^n", "3", "3"}), {{"n", 2}},
            {3, 4}, {4, 3, 3}, [](const Value &row, const Value &col) {
              return eq(row[0] == col[1] && row[0] == col[2] && row[1] == col[0]);
            });
}

// A constant not decided against the shape (n against Range 5 over every n of the domain): the row's flag, which
// removes a k past it, for a row, a column and an equation. Compiled at several sizes at once, the circuit at n = 6 and
// 8 is zero.
TEST_F(MapFormsTest, ConstantsAgainstAParameter) {
  const std::vector<std::int64_t> sizes{1, 3, 4, 6, 8};
  Request request;
  for (const std::int64_t n : sizes) {
    request.targets.push_back({{"n", std::to_string(n)}});
  }
  const auto expectAt = [&](const std::string &text, const std::vector<std::int64_t> &rows,
                            const std::vector<std::int64_t> &cols, const std::function<Matrix(std::int64_t)> &matrix) {
    mlir::FailureOr<std::unique_ptr<Compiled>> compiled = compile(text, request);
    ASSERT_TRUE(mlir::succeeded(compiled)) << diagnostics_;
    const Compiled &c = **compiled;
    ASSERT_FALSE(c.failed()) << diagnostics_;
    EXPECT_EQ(c.report().frontier[0].realization.rfind("map⟨", 0), 0U) << c.report().frontier[0].realization;
    EXPECT_EQ(c.report().frontier[0].alpha.at.front(), "1");
    expectCounted(c.report());
    for (std::size_t k = 0; k < sizes.size(); ++k) {
      expectBlock(c, k, rows, cols, matrix(sizes[k]), "n = " + std::to_string(sizes[k]));
    }
  };
  expectAt(program("[$a == n]", {"5"}, {}), {5}, {},
           [](std::int64_t n) { return [=](const Value &row, const Value &) { return eq(row[0] == n); }; });
  expectAt(program("[$b == n]", {}, {"5"}), {}, {5},
           [](std::int64_t n) { return [=](const Value &, const Value &col) { return eq(col[0] == n); }; });
  expectAt(program("[$a == n] * [$a == $b + 1]", {"5"}, {"5"}), {5}, {5}, [](std::int64_t n) {
    return [=](const Value &row, const Value &col) { return eq(row[0] == n && row[0] == col[0] + 1); };
  });
  expectAt(program("[$a.1 == n] * [$a.2 == $b]", {"5", "3"}, {"3"}), {5, 3}, {3}, [](std::int64_t n) {
    return [=](const Value &row, const Value &col) { return eq(row[0] == n && row[1] == col[0]); };
  });
}

// Under a sum every gate takes the branch's control: the copies' CNOTs, the constants' swaps, the register adders and
// the lookups (which multiply to the identity and take none) are priced as written (expectCounted).
TEST_F(MapFormsTest, UnderASum) {
  for (const std::int64_t n : {1, 2, 3}) {
    const std::int64_t m = pow2(n);
    SCOPED_TRACE("n = " + std::to_string(n));
    expectEncodesAt(sumProgram("[$a.1 == 0] * [$a.2 == 1]", "[$a.1 == 1] * [$a.2 == 2]", {"2^n", "3"}, {}), {{"n", n}},
                    {m, 3}, {}, [=](const Value &row, const Value &) {
                      return eq(row[0] == 0 && row[1] == 1) + eq(row[0] == 1 && row[1] == 2);
                    });
    expectEncodesAt(
        sumProgram("[$a == $b.1] * [$a == $b.2]", "[$a == $b.1] * [$a == $b.2 + 1]", {"2^n"}, {"2^n", "2^n"}),
        {{"n", n}}, {m}, {m, m}, [=](const Value &row, const Value &col) {
          return eq(row[0] == col[0] && row[0] == col[1]) + eq(row[0] == col[0] && row[0] == col[1] + 1);
        });
    expectEncodesAt(sumProgram("[$b.1 == 0] * [$b.2 == 1]", "[$b.1 == 1] * [$b.2 == 2]", {}, {"2^n", "3"}), {{"n", n}},
                    {}, {m, 3}, [=](const Value &, const Value &col) {
                      return eq(col[0] == 0 && col[1] == 1) + eq(col[0] == 1 && col[1] == 2);
                    });
  }
}

// The adjoint of a copy is a fan-out, not built: the pieces the other constructions make are right, and not the map.
// A column read by two row components: the second a copy of it, by CNOTs from the kept column.
// A row read through two columns beside a row that reads one of them bare: one map whatever the factors' order (the
// planner takes the factors that read fewer columns first, so the bare one is its row's source before the other row
// chooses its track).
TEST_F(MapFormsTest, APlanIsTheFactorsWhateverTheirOrder) {
  const auto matrix = [](const Value &row, const Value &col) {
    const auto bits = [](std::int64_t v) { return static_cast<std::uint64_t>(v); };
    return eq(bits(row[0]) == (bits(col[0]) ^ bits(col[1])) && row[1] == col[0]);
  };
  for (const char *formula : {"[$a.1 == $b.1 xor $b.2] * [$a.2 == $b.1]", "[$a.2 == $b.1] * [$a.1 == $b.1 xor $b.2]",
                              "[$a.1 == $b.2 xor $b.1] * [$a.2 == $b.1]"}) {
    expectMapInside(program(formula, {"4", "4"}, {"4", "4"}), {{"n", 1}}, {4, 4}, {4, 4}, matrix);
  }
}

TEST_F(MapFormsTest, AColumnReadTwiceIsCopied) {
  expectMapInside(program("[$a.1 == $b] * [$a.2 == $b]", {"4", "4"}, {"4"}), {{"n", 1}}, {4, 4}, {4},
                  [](const Value &row, const Value &col) { return eq(row[0] == col[0] && row[1] == col[0]); });
}

// A product by an odd number u is a step, in place (circuit::multiplyOdd): mod 2^m where the image is (u·y + k) mod
// 2^m, in any spelling ((y + 1)·3 + 2, 1 − 3·y), and in the ring for c·y with c = ±2^s·u (·u, then the shift, then
// 0 − y), a value past the rows' extent flagged. Each is a step, not the per-value entry loader. Its lemma counted
// against the circuit (expectCounted) at each size.
TEST_F(MapFormsTest, AnOddProductIsAStep) {
  // a row read twice, through a product and as a component: two tracks of one value
  expectMapInside(program("[$a == 3 * $b.1] * [$a == $b.2]", {"9"}, {"3", "9"}), {{"n", 1}}, {9}, {3, 9},
                  [](const Value &row, const Value &col) { return eq(row[0] == 3 * col[0] && row[0] == col[1]); });
  for (const std::int64_t n : {1, 2, 3, 4}) {
    const auto m = static_cast<std::int64_t>(std::uint64_t{1} << static_cast<std::uint64_t>(n));
    const auto mod = [m](std::int64_t v) { return ((v % m) + m) % m; };
    expectMap(program("[$a == (3 * $b) mod 2^n]", {"2^n"}, {"2^n"}, "", "n >= 1"), {{"n", n}}, {m}, {m},
              [&](const Value &row, const Value &col) { return eq(row[0] == mod(3 * col[0])); });
    expectMap(program("[$a == ($b * 5 + 3) mod 2^n]", {"2^n"}, {"2^n"}, "", "n >= 1"), {{"n", n}}, {m}, {m},
              [&](const Value &row, const Value &col) { return eq(row[0] == mod(5 * col[0] + 3)); });
    expectMap(program("[$a == (($b + 1) * 3 + 2) mod 2^n]", {"2^n"}, {"2^n"}, "", "n >= 1"), {{"n", n}}, {m}, {m},
              [&](const Value &row, const Value &col) { return eq(row[0] == mod(3 * col[0] + 5)); });
    expectMap(program("[$a == (1 - 3 * $b) mod 2^n]", {"2^n"}, {"2^n"}, "", "n >= 1"), {{"n", n}}, {m}, {m},
              [&](const Value &row, const Value &col) { return eq(row[0] == mod(1 - 3 * col[0])); });
  }
  expectMapInside(program("[$a == 3 * $b]", {"10"}, {"4"}), {{"n", 1}}, {10}, {4},
                  [](const Value &row, const Value &col) { return eq(row[0] == 3 * col[0]); });
  expectMapInside(program("[$a == 6 * $b + 1]", {"20"}, {"5"}), {{"n", 1}}, {20}, {5},
                  [](const Value &row, const Value &col) { return eq(row[0] == 6 * col[0] + 1); });
  expectMapInside(program("[$a == 9 - 3 * $b]", {"10"}, {"5"}), {{"n", 1}}, {10}, {5},
                  [](const Value &row, const Value &col) { return eq(row[0] == 9 - 3 * col[0]); });
  // an even product mod 2^m is no map (two columns to a row), nor one mod a modulus not a power of 2 (gcd(3, N) = 1
  // is not decided for a parameter N)
  expectOtherwise(program("[$a == (2 * $b) mod 8]", {"8"}, {"8"}), {{"n", 1}}, {8}, {8},
                  [](const Value &row, const Value &col) { return eq(row[0] == (2 * col[0]) % 8); });
}

TEST_F(MapFormsTest, NegativeControls) {
  // a column used twice (b.1 equated with itself through two images), a free column component, a free row component
  expectOtherwise(program("[$a == $b.1] * [$a == $b.1 + 1]", {"4"}, {"4", "2"}), {{"n", 1}}, {4}, {4, 2},
                  [](const Value &row, const Value &col) { return eq(row[0] == col[0] && row[0] == col[0] + 1); });
  expectOtherwise(program("[$a == $b.1]", {"4"}, {"4", "2"}), {{"n", 1}}, {4}, {4, 2},
                  [](const Value &row, const Value &col) { return eq(row[0] == col[0]); });
  expectOtherwise(program("[$a.1 == $b]", {"4", "2"}, {"4"}), {{"n", 1}}, {4, 2}, {4},
                  [](const Value &row, const Value &col) { return eq(row[0] == col[0]); });
  // an image that is not a step, a constant that is not an index
  expectOtherwise(program("[$a == $b.1 * $b.1] * [$a == $b.2]", {"9"}, {"3", "9"}), {{"n", 1}}, {9}, {3, 9},
                  [](const Value &row, const Value &col) { return eq(row[0] == col[0] * col[0] && row[0] == col[1]); });
  expectOtherwise(program("[$a == $b] * [$b == 2]", {"4"}, {"4"}), {{"n", 1}}, {4}, {4},
                  [](const Value &row, const Value &col) { return eq(row[0] == col[0] && col[0] == 2); });
}

} // namespace
} // namespace marble::compile::testing
