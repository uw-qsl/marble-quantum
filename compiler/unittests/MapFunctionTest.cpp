// A function of a register in a map's step (MapOperands.cpp, MapRegister.cpp): the step adds f(z), z a component the
// map keeps or a family's index over a parameter-free extent and f any formula of it alone (z·z, 2·z + 1; a table's
// entry the case f = T[z]), its values tabulated and each reduced mod M, the modular register adder's addend under a
// modulus past powers of 2. Each map at α = 1, its lemma counted against the circuit, the circuit simulated on every
// column.

#include <format>

#include "MapFormsFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

class MapFunctionTest : public MapFormsTest {};

// a.1 = (b.1 ± f(b.2)) mod M, a.2 = b.2, on Range M × Range 3: z·z, 2·z + 1 and 3·z (a register's multiple, read as
// a function of it), and a table with a negative entry (its residue M − 1), mod 6, mod 7 and mod 2^n, added and
// subtracted.
TEST_F(MapFunctionTest, OfAKeptComponent) {
  const std::vector<std::pair<std::string, std::function<std::int64_t(std::int64_t)>>> functions{
      {"$b.2 * $b.2", [](std::int64_t z) { return z * z; }},
      {"2 * $b.2 + 1", [](std::int64_t z) { return (2 * z) + 1; }},
      {"3 * $b.2", [](std::int64_t z) { return 3 * z; }},
      {"@c[$b.2]", [](std::int64_t z) { return std::vector<std::int64_t>{1, -1, 0}[static_cast<std::size_t>(z)]; }},
  };
  const std::string tables = R"(    marble.table @c : index ["3"] = ["1", "-1", "0"])"
                             "\n";
  for (const auto &[f, value] : functions) {
    for (const std::string sign : {"+", "-"}) {
      const std::int64_t s = sign == "+" ? 1 : -1;
      for (const std::string modulus : {"6", "7", "2 ^ n"}) {
        for (const std::int64_t n :
             modulus == "2 ^ n" ? std::vector<std::int64_t>{2, 3} : std::vector<std::int64_t>{2}) {
          const std::int64_t m = modulus == "2 ^ n" ? pow2(n) : reportInteger<std::int64_t>(modulus);
          const std::string extent = modulus == "2 ^ n" ? "2^n" : modulus;
          SCOPED_TRACE(std::format("{} {} mod {}", sign, f, m));
          expectMap(program(std::format("[$a.2 == $b.2] * [$a.1 == ($b.1 {} ({})) mod {}]", sign, f, modulus),
                            {extent, "3"}, {extent, "3"}, tables, "n >= 2"),
                    {{"n", n}}, {m, 3}, {m, 3}, [&](const Value &row, const Value &col) {
                      return eq(row[1] == col[1] && row[0] == floorMod(col[0] + (s * value(col[1])), m));
                    });
        }
      }
    }
  }
}

// A family's index: ⊕ and Σ over Range 3 of the shift by a·a mod 2^n (and the mirror, its values negated), and Σ over
// Range 3 of the shift by a·a mod N on Range N (the catalog's sum_shift_squares).
TEST_F(MapFunctionTest, OfAFamilysIndex) {
  for (const std::int64_t n : {2, 3}) {
    const std::int64_t m = pow2(n);
    SCOPED_TRACE("n = " + std::to_string(n));
    expectMapInside(family("dsum", {"3"}, "[$i == ($j + $a * $a) mod 2 ^ n]", ""), {{"n", n}}, {3, m}, {3, m},
                    [=](const Value &row, const Value &col) {
                      return eq(row[0] == col[0] && row[1] == floorMod(col[1] + (col[0] * col[0]), m));
                    });
    expectMapInside(family("dsum", {"3"}, "[($i + $a * $a) mod 2 ^ n == $j]", ""), {{"n", n}}, {3, m}, {3, m},
                    [=](const Value &row, const Value &col) {
                      return eq(row[0] == col[0] && col[1] == floorMod(row[1] + (row[0] * row[0]), m));
                    });
    expectMapInside(family("sum", {"3"}, "[$i == ($j + $a * $a) mod 2 ^ n]", "", true), {{"n", n}}, {m}, {m},
                    [=](const Value &row, const Value &col) {
                      double sum = 0;
                      for (std::int64_t a = 0; a < 3; ++a) {
                        sum += eq(row[0] == floorMod(col[0] + (a * a), m));
                      }
                      return sum;
                    });
  }
  const std::string body = R"(!marble.matrix<["N"], ["N"]>)";
  const std::string squares =
      "marble.program \"N >= 5\" {\n    %0 = marble.sum \"a\" : !marble.shape<[\"3\"]> {\n"
      "      %1 = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == ($j + $a * $a) mod N]\">) : " +
      body + "\n      marble.yield %1 : " + body + "\n    } : " + body + "\n    marble.return %0 : " + body + "\n  }";
  for (const std::int64_t n : {5, 6, 7}) {
    expectMapInside(squares, {{"N", n}}, {n}, {n}, [=](const Value &row, const Value &col) {
      double sum = 0;
      for (std::int64_t a = 0; a < 3; ++a) {
        sum += eq(row[0] == (col[0] + (a * a)) % n);
      }
      return sum;
    });
  }
}

// What it leaves, simulated right: a function of an index over a parametric extent (⊕ a : Range n of the shift by
// 2^a: its values never enumerated), and a value past two moduli (8·z·z mod 4 at n = 2: 32).
TEST_F(MapFunctionTest, WhatItLeaves) {
  for (const std::int64_t n : {2, 3}) {
    const std::int64_t m = pow2(n);
    const std::string text =
        "marble.program \"n >= 2\" {\n    %0 = marble.dsum \"a\" : !marble.shape<[\"n\"]> {\n"
        "      %1 = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == ($j + 2 ^ $a) mod 2 ^ n]\">) : "
        "!marble.matrix<[\"2^n\"], [\"2^n\"]>\n      marble.yield %1 : "
        "!marble.matrix<[\"2^n\"], [\"2^n\"]>\n    } : !marble.matrix<[\"n\", \"2^n\"], [\"n\", "
        "\"2^n\"]>\n    marble.return %0 : !marble.matrix<[\"n\", \"2^n\"], [\"n\", \"2^n\"]>\n  }";
    expectEncodesAt(text, {{"n", n}}, {n, m}, {n, m}, [=](const Value &row, const Value &col) -> std::complex<double> {
      return eq(row[0] == col[0] && row[1] == (col[1] + pow2(col[0])) % m);
    });
  }
  expectOtherwise(program("[$a.2 == $b.2] * [$a.1 == ($b.1 + 8 * $b.2 * $b.2) mod 2 ^ n]", {"2^n", "3"}, {"2^n", "3"},
                          "", "n >= 2"),
                  {{"n", 2}}, {4, 3}, {4, 3}, [](const Value &row, const Value &col) {
                    return eq(row[1] == col[1] && row[0] == col[0]); // 8·z·z ≡ 0 mod 4
                  });
}

} // namespace
} // namespace marble::compile::testing
