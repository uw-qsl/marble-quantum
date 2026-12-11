// The diagonal of a function of a small register (RegisterDiagonal.h): a few bits of x at closed places (one bit
// the case m = 1, in any spelling of the bit), x's low bits under a residue mod 2^m, and a residue (a·x + b) mod M
// computed into fresh qubits; each small diagonal built by a loading class. Every circuit simulated against its
// diagonal (padded registers too) and its lemma counted against it, gates too across sizes.

#include <bit>
#include <complex>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

using Point = std::map<std::string, std::int64_t>;
using Weight = std::function<std::complex<double>(std::int64_t)>;

std::string program(const std::string &weight, const std::string &shape = R"("N")", const std::string &decls = "",
                    const std::string &domain = "N >= 5") {
  return R"mb(marble.program ")mb" + domain + R"mb(" {
    )mb" +
         decls + R"mb(
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * )mb" +
         weight + R"mb(">) : !marble.matrix<[)mb" + shape + "], [" + shape + R"mb(]>
    marble.return %0 : !marble.matrix<[)mb" +
         shape + "], [" + shape + R"mb(]>
  })mb";
}

double bit(std::int64_t x, int k) { return static_cast<double>(shr(x, static_cast<unsigned>(k)) % 2); }
std::int64_t mod(std::int64_t x, std::int64_t m) { return ((x % m) + m) % m; }

class DiagonalRegisterTest : public CompileFixture {
protected:
  // The diagonal t at `point` on Range m: every column simulated, the lemma counted, the headline the register's or
  // a product of them (the rule `diagonal factors`) (`kind` its first word: "bits", "low bits", "mod 3") at α.
  void expectRegister(const std::string &text, const Point &point, std::int64_t m, const Weight &t, double alpha,
                      const std::string &kind) {
    expectEncodesAt(text, point, {m}, {m}, [t](const Value &row, const Value &col) -> std::complex<double> {
      return row == col ? t(row[0]) : 0.0;
    });
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : point) {
      target.emplace(name, std::to_string(value));
    }
    const std::optional<compiler::ResultReport> head = report(text, target);
    ASSERT_TRUE(head.has_value()) << diagnostics_;
    EXPECT_NE(head->realization.find("diagonal⟨" + kind + "⟨"), std::string::npos) << text << ": " << head->realization;
    EXPECT_TRUE(head->efficient && countsExactAtEverySize(*head)) << text;
    EXPECT_NEAR(reportDecimal(head->alpha.decimal.front()), alpha, 1e-9 * std::max(1.0, alpha)) << text;
  }
};

// One bit: its value, s to it, in each of the language's spellings (bitOf): x mod 2, (x div 2) mod 2,
// (x >> 1) mod 2, a bracket or an if of the bit; on padded registers. Bit 2 is the register's where 2^2 < N is decided:
// at N ≥ 5, not on Range N ≥ 3.
TEST_F(DiagonalRegisterTest, OneBit) {
  const std::vector<std::tuple<std::string, Weight, double>> cases{
      {"(($i >> 1) & 1)", [](std::int64_t x) { return bit(x, 1); }, 1.0},
      {"(-3.0) ^ (($i >> 1) & 1)", [](std::int64_t x) { return bit(x, 1) != 0 ? -3.0 : 1.0; }, 3.0},
      {"(-1.0) ^ ($i & 1)", [](std::int64_t x) { return bit(x, 0) != 0 ? -1.0 : 1.0; }, 1.0},
      {"[$i mod 2 == 0]", [](std::int64_t x) { return 1.0 - bit(x, 0); }, 1.0},
      {"(1 - ($i mod 2))", [](std::int64_t x) { return 1.0 - bit(x, 0); }, 1.0},
      {"($i div 2 mod 2)", [](std::int64_t x) { return bit(x, 1); }, 1.0},
      {"(($i >> 1) mod 2)", [](std::int64_t x) { return bit(x, 1); }, 1.0},
      {"($i div 2 ^ 1 mod 2 * 3 - 1)", [](std::int64_t x) { return 3 * bit(x, 1) - 1; }, 2.0},
      {"(if $i & 1 == 1 then 0.5 else -2)", [](std::int64_t x) { return bit(x, 0) != 0 ? 0.5 : -2.0; }, 2.0},
      {"(($i >> 2) & 1)", [](std::int64_t x) { return bit(x, 2); }, 1.0},
  };
  for (const std::int64_t n : {5, 8}) {
    for (const auto &[weight, t, alpha] : cases) {
      expectRegister(program(weight), {{"N", n}}, n, t, alpha, "bits");
    }
  }
  const std::string far = program("(($i >> 2) & 1)", R"("N")", "", "N >= 3");
  EXPECT_FALSE(headline(far, {{"N", 3}}).starts_with("diagonal⟨bits")) << "bit 2 of Range 3";
  expectEncodesAt(far, {{"N", 3}}, {3}, {3},
                  [](const Value &row, const Value &col) -> std::complex<double> { return 0.0 * (row == col); });
}

// A function of a few bits at closed places: the CZ (−1)^(x₀·x₁), x₀ and x₂, [x₀ = x₁], an if of two, a complex phase
// of two, three bits, bits read from y (the same under [x = y]), and the top bit n − 1 of Qubits n.
TEST_F(DiagonalRegisterTest, FewBits) {
  const std::vector<std::tuple<std::string, Weight, double>> cases{
      {"(-1) ^ (($i & 1) * ($i >> 1 & 1))", [](std::int64_t x) { return bit(x, 0) * bit(x, 1) != 0 ? -1.0 : 1.0; },
       1.0},
      {"(-1) ^ (($i & 1) * ($i >> 2 & 1))", [](std::int64_t x) { return bit(x, 0) * bit(x, 2) != 0 ? -1.0 : 1.0; },
       1.0},
      {"[($i & 1) == ($i >> 1 & 1)]", [](std::int64_t x) { return bit(x, 0) == bit(x, 1) ? 1.0 : 0.0; }, 1.0},
      {"(if ($i & 1) == 1 and ($i >> 1 & 1) == 0 then 2 else 1 / 2)",
       [](std::int64_t x) { return bit(x, 0) == 1 && bit(x, 1) == 0 ? 2.0 : 0.5; }, 2.0},
      {"phase(($i & 1) + 2 * ($i >> 2 & 1), 8)",
       [](std::int64_t x) { return std::polar(1.0, 2 * M_PI * (bit(x, 0) + 2 * bit(x, 2)) / 8); }, 1.0},
      {"(1 + ($j & 1) + 2 * ($j >> 1 & 1)) * (1 + 4 * ($i >> 2 & 1)) / 5",
       [](std::int64_t x) { return (1 + bit(x, 0) + 2 * bit(x, 1)) * (1 + 4 * bit(x, 2)) / 5; }, 4.0},
  };
  for (const auto &[weight, t, alpha] : cases) {
    for (const std::int64_t n : {5, 6, 9}) {
      expectRegister(program(weight), {{"N", n}}, n, t, alpha, "bits");
    }
    for (const std::int64_t n : {3, 4}) {
      expectRegister(program(weight, R"("2 ^ n")", "", "n >= 3"), {{"n", n}}, pow2(n), t, alpha, "bits");
    }
  }
  for (const std::int64_t n : {3, 4, 5}) {
    const auto top = static_cast<int>(n - 1);
    expectRegister(
        program("(-2.0) ^ ($i >> (n - 1) & 1)", R"("2 ^ n")", "", "n >= 3"), {{"n", n}}, pow2(n),
        [top](std::int64_t x) { return bit(x, top) != 0 ? -2.0 : 1.0; }, 2.0, "bits");
  }
}

// A residue mod a power of 2, x's low bits: [x mod 4 = 1], x mod 4, x & 3, (3x + 1) mod 4, and x mod 8 beside bit 1.
TEST_F(DiagonalRegisterTest, LowBits) {
  const std::vector<std::tuple<std::string, Weight, double>> cases{
      {"[$i mod 4 == 1]", [](std::int64_t x) { return mod(x, 4) == 1 ? 1.0 : 0.0; }, 1.0},
      {"($i mod 4)", [](std::int64_t x) { return static_cast<double>(mod(x, 4)); }, 3.0},
      {"($i & 3)", [](std::int64_t x) { return static_cast<double>(mod(x, 4)); }, 3.0},
      {"((3 * $i + 1) mod 4)", [](std::int64_t x) { return static_cast<double>(mod(3 * x + 1, 4)); }, 3.0},
      {"($i mod 8) * (-1) ^ ($i >> 1 & 1)",
       [](std::int64_t x) { return static_cast<double>(mod(x, 8)) * (bit(x, 1) != 0 ? -1.0 : 1.0); }, 7.0},
  };
  for (const auto &[weight, t, alpha] : cases) {
    for (const std::int64_t n : {9, 12}) {
      expectRegister(program(weight, R"("N")", "", "N >= 8"), {{"N", n}}, n, t, alpha, "low bits");
    }
    expectRegister(program(weight, R"("2 ^ n")", "", "n >= 3"), {{"n", 4}}, 16, t, alpha, "low bits");
  }
}

// A residue mod M not a power of 2, computed: x mod 3 (by value, a table's entry, a bracket, a sum of brackets, a
// phase), (2x + 1) mod 6, x mod 5 and (−x) mod 3, on Range N and Qubits n.
TEST_F(DiagonalRegisterTest, Residues) {
  const std::string table = R"(marble.table @t : scalar ["3"] = ["1", "-2", "3"])";
  const std::vector<std::tuple<std::string, Weight, double, std::string>> cases{
      {"($i mod 3)", [](std::int64_t x) { return static_cast<double>(mod(x, 3)); }, 2.0, "mod 3"},
      {"@t{$i mod 3}", [](std::int64_t x) { return std::vector<double>{1, -2, 3}[mod(x, 3)]; }, 3.0, "mod 3"},
      {"[$i mod 3 == 0]", [](std::int64_t x) { return mod(x, 3) == 0 ? 1.0 : 0.0; }, 1.0, "mod 3"},
      {"(sum $1 : Range 3. $1 * [$i mod 3 == $1])", [](std::int64_t x) { return static_cast<double>(mod(x, 3)); }, 2.0,
       "mod 3"},
      // another modulus: phase($i mod 3, 3) is phase($i, 3) (math::formula), the phase class's
      {"phase($i mod 3, 6)",
       [](std::int64_t x) { return std::polar(1.0, 2 * M_PI * static_cast<double>(mod(x, 3)) / 6); }, 1.0, "mod 3"},
      {"((2 * $i + 1) mod 6)", [](std::int64_t x) { return static_cast<double>(mod(2 * x + 1, 6)); }, 5.0, "mod 6"},
      {"($i mod 5)", [](std::int64_t x) { return static_cast<double>(mod(x, 5)); }, 4.0, "mod 5"},
      {"((-$i) mod 3)", [](std::int64_t x) { return static_cast<double>(mod(-x, 3)); }, 2.0, "mod 3"},
  };
  for (const auto &[weight, t, alpha, kind] : cases) {
    for (const std::int64_t n : {5, 8}) {
      expectRegister(program(weight, R"("N")", table), {{"N", n}}, n, t, alpha, kind);
    }
    expectRegister(program(weight, R"("2 ^ n")", table, "n >= 3"), {{"n", 3}}, 8, t, alpha, kind);
  }
}

// The lemma is the circuit, gates too, across sizes: a residue's additions by their classes mod the order of 2 (mod
// 3: order 2; mod 5: order 4; mod 6: tz 1 then order 2), a few bits, the low bits.
TEST_F(DiagonalRegisterTest, TheLemmaIsTheCircuit) {
  for (const std::string weight :
       {"($i mod 3)", "($i mod 5)", "((2 * $i + 1) mod 6)", "(-1) ^ (($i & 1) * ($i >> 2 & 1))", "[$i mod 4 == 1]"}) {
    for (const std::int64_t n : {5, 7, 8, 13, 16, 33, 100}) {
      Request request;
      request.targets.push_back({{"N", std::to_string(n)}});
      std::optional<std::unique_ptr<Compiled>> c = compile(program(weight, R"("N")", "", "N >= 5"), request);
      ASSERT_TRUE(c.has_value()) << diagnostics_;
      const compiler::Report &report = (*c)->report();
      ASSERT_EQ(report.circuits.size(), 1U);
      const compiler::ResultReport &h = report.frontier.front();
      const compiler::CircuitReport &circuit = report.circuits[0];
      ASSERT_TRUE(h.realization.starts_with("diagonal⟨")) << h.realization;
      EXPECT_TRUE(countsExactAtEverySize(h)) << weight;
      EXPECT_EQ(std::to_string(circuit.t), h.t.at.front()) << weight << " at N = " << n;
      EXPECT_EQ(std::to_string(circuit.r), h.r.at.front()) << weight << " at N = " << n;
      EXPECT_EQ(std::to_string(circuit.qubits), h.qubits.at.front()) << weight << " at N = " << n;
      EXPECT_EQ(std::to_string(circuit.gates), h.gates.at.front()) << weight << " at N = " << n;
    }
  }
}

// Under a sum's branch control, its lemma counted: a residue and a few bits beside I.
// Every kind of coordinates in the verbs (a bit at a place, the low bits, a residue computed with an offset), each with
// a positive and a negative scalar, on padded registers and on a full one: simulated, and its price exact at every
// size. The class of a fault found in the rewrite: a list whose padding and weight were priced as one flat stretch
// dropped the padding's peak (written 7 qubits, counted 5); the padding and the weight are stretches of their own.
TEST_F(DiagonalRegisterTest, EveryKindOfCoordinatesIsPricedAsWrittenOnPaddedRegisters) {
  struct Case {
    std::string weight;
    Weight t;
    double alpha;
    std::string kind;
  };
  for (const double scalar : {1.0, -2.0}) {
    const std::string s = scalar < 0 ? "(-2.0) * " : "";
    const std::vector<Case> cases{
        {.weight = s + "(1 + (($i >> 2) & 1))",
         .t = [=](std::int64_t x) { return scalar * (1 + bit(x, 2)); },
         .alpha = 2 * std::abs(scalar),
         .kind = "bits"},
        {.weight = s + "(1 + ($i mod 4))",
         .t = [=](std::int64_t x) { return scalar * static_cast<double>(1 + mod(x, 4)); },
         .alpha = 4 * std::abs(scalar),
         .kind = "low bits"},
        {.weight = s + "(1 + ((2 * $i + 3) mod 5))",
         .t = [=](std::int64_t x) { return scalar * static_cast<double>(1 + mod(2 * x + 3, 5)); },
         .alpha = 5 * std::abs(scalar),
         .kind = "mod 5"},
        {.weight = s + "(2 + (($i + 1) mod 3))",
         .t = [=](std::int64_t x) { return scalar * static_cast<double>(2 + mod(x + 1, 3)); },
         .alpha = 4 * std::abs(scalar),
         .kind = "mod 3"},
    };
    for (const auto &c : cases)
      for (const std::int64_t n : {5, 8, 11})
        expectRegister(program(c.weight, R"("N")", "", "N >= 5"), {{"N", n}}, n, c.t, c.alpha, c.kind);
  }
}

TEST_F(DiagonalRegisterTest, UnderASum) {
  for (const std::int64_t n : {5, 8}) {
    expectEncodesAt(sumOf("[$i == $j] * ($i mod 3)", "[$i == $j] * (-1) ^ (($i & 1) * ($i >> 1 & 1))", R"("N")",
                          R"("N")", "N >= 5"),
                    {{"N", n}}, {n}, {n}, [](const Value &row, const Value &col) -> std::complex<double> {
                      return row == col ? static_cast<double>(mod(row[0], 3)) +
                                              (bit(row[0], 0) * bit(row[0], 1) != 0 ? -1.0 : 1.0)
                                        : 0.0;
                    });
  }
}

// What it leaves: two residues mod numbers past powers of 2 (two registers), a residue beside a bit, a bit not decided
// inside the register, two places not decided apart (n − 1 is 2 at n = 3), a parameter-free register (the table's).
TEST_F(DiagonalRegisterTest, WhatItLeaves) {
  for (const auto &[text, point] : std::vector<std::pair<std::string, Point>>{
           {program("($i mod 3) * ($i mod 5)"), {{"N", 7}}},
           {program("($i mod 3) * ($i & 1)"), {{"N", 7}}},
           {program("($i >> 3 & 1)"), {{"N", 7}}},
           {program("($i >> (n - 1) & 1) * 2 + ($i >> 2 & 1)", R"("2 ^ n")", "", "n >= 3"), {{"n", 4}}},
           {program("($i mod 3)", R"("8")", "", "N >= 1"), {{"N", 1}}}}) {
    const std::string realization = headline(text, point);
    EXPECT_FALSE(realization.starts_with("diagonal⟨bits") || realization.starts_with("diagonal⟨mod") ||
                 realization.starts_with("diagonal⟨low bits"))
        << text << ": " << realization;
  }
}

// Efficient at sizes no circuit is written for: N = 2^100 and n = 100.
TEST_F(DiagonalRegisterTest, Large) {
  for (const std::string weight : {"($i mod 3)", "(-1) ^ (($i & 1) * ($i >> 1 & 1))", "[$i mod 4 == 1]"}) {
    const std::optional<compiler::ResultReport> head =
        report(program(weight), {{"N", "1267650600228229401496703205376"}});
    ASSERT_TRUE(head.has_value()) << diagnostics_;
    EXPECT_TRUE(head->efficient) << weight << ": " << head->realization;
    EXPECT_TRUE(head->realization.starts_with("diagonal⟨")) << head->realization;
  }
}

} // namespace
} // namespace marble::compile::testing
