// The dense construction (DenseCircuit.h): the ten blocks, each a table read as
// @m{x·C + y} so that no other class of the catalogue builds it, simulated against its block at α = σ₁ (or a
// certified rational A ≥ σ₁ within 2^−τ where σ₁² has degree past 2), its lemma counted against its circuit, and at
// most (3n² − n)/2 two-level rotations.

#include <cmath>
#include <random>

#include "CompileFixture.h"
#include "ReportText.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Dialect/Circuit/CircuitOps.h"

namespace marble::compile::testing {
namespace {

using Block = std::vector<std::vector<std::int64_t>>;

constexpr double kDecimal = 1e-9; // the report's α to 10 significant digits; A ≥ σ₁ within 2^−32 below that

std::string program(const Block &m) {
  const std::size_t r = m.size();
  const std::size_t c = m.front().size();
  std::string values;
  for (const std::vector<std::int64_t> &row : m) {
    for (const std::int64_t v : row) {
      values += (values.empty() ? "\"" : ", \"") + std::to_string(v) + "\"";
    }
  }
  const std::string shape = "[\"" + std::to_string(r) + "\"], [\"" + std::to_string(c) + "\"]";
  return R"mb(marble.program "" {
    marble.table @m : scalar [")mb" +
         std::to_string(r * c) + R"mb("] = [)mb" + values + R"mb(]
    %0 = marble.comp "i", "j" (#marble.scalar<"@m{$i * )mb" +
         std::to_string(c) + R"mb( + $j}">) : !marble.matrix<)mb" + shape + R"mb(>
    marble.return %0 : !marble.matrix<)mb" +
         shape + R"mb(>
  })mb";
}

// σ₁ by the power method on MᵀM, in doubles: the test's oracle.
double sigma(const Block &m) {
  const std::size_t c = m.front().size();
  std::vector<double> v(c, 1.0);
  double norm = 0;
  for (int it = 0; it < 5000; ++it) {
    std::vector<double> w(c, 0.0);
    for (const std::vector<std::int64_t> &row : m) {
      double dot = 0;
      for (std::size_t j = 0; j < c; ++j) {
        dot += static_cast<double>(row[j]) * v[j];
      }
      for (std::size_t j = 0; j < c; ++j) {
        w[j] += static_cast<double>(row[j]) * dot;
      }
    }
    double size = 0;
    for (const double x : w) {
      size += x * x;
    }
    size = std::sqrt(size);
    double before = 0;
    for (const double x : v) {
      before += x * x;
    }
    norm = size / std::sqrt(before);
    for (std::size_t j = 0; j < c; ++j) {
      v[j] = w[j] / size;
    }
  }
  return std::sqrt(norm);
}

Block random(std::size_t r, std::size_t c, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<std::int64_t> pick(-4, 4);
  Block out(r, std::vector<std::int64_t>(c));
  for (std::vector<std::int64_t> &row : out) {
    for (std::int64_t &v : row) {
      do {
        v = pick(rng);
      } while (v == 0);
    }
  }
  return out;
}

class DenseTest : public CompileFixture {
protected:
  // The block built by dense, simulated; its α against σ₁; its rotations counted. The headline's report entry.
  compiler::ResultReport expectDense(const Block &m) {
    const std::string text = program(m);
    const auto r = static_cast<std::int64_t>(m.size());
    const auto c = static_cast<std::int64_t>(m.front().size());
    Request request;
    request.targets.push_back({});
    std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
    if (!compiled || (*compiled)->failed()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    const Compiled &out = **compiled;
    expectCounted(out.report());
    expectBlock(
        out, 0, {r}, {c},
        [&](const Value &row, const Value &col) -> std::complex<double> {
          return static_cast<double>(m[row[0]][col[0]]);
        },
        text);
    const compiler::ResultReport head = out.report().frontier.front();
    EXPECT_EQ(head.realization.rfind("dense", 0), 0U) << head.realization;
    const double alpha = reportDecimal(head.alpha.decimal.front());
    const double s = sigma(m);
    EXPECT_GE(alpha, s * (1 - kDecimal)) << head.realization; // the report's decimal, rounded
    EXPECT_LE(alpha, s * (1 + kDecimal)) << head.realization;
    std::uint64_t g = 0;
    circuit::CircuitOp circuit = out.circuits().front();
    circuit.walk([&](circuit::RyOp) { ++g; });
    const unsigned d0 = std::max({static_cast<unsigned>(math::register_width(math::Integer(r))),
                                  static_cast<unsigned>(math::register_width(math::Integer(c))), 1U});
    const std::uint64_t n = std::uint64_t{1} << d0;
    EXPECT_LE(g, (3 * n * n - n) / 2) << text;
    rotations_ = g;
    return head;
  }
  std::uint64_t rotations_ = 0;
};

// Random blocks: 1 × 1 to 5 × 5, rectangles both ways. 2 × 2 and every block whose MᵀM has a factor of degree ≤ 2 for
// σ₁² at σ₁ exactly; the others at a certified bound, whose literals pass double's range from about 4 × 4 (the
// LDLᵀ's and the reduction's radicals), written in chunks and radicands within it: dense
// keeps them all.
TEST_F(DenseTest, RandomBlocks) {
  const std::vector<std::pair<std::size_t, std::size_t>> shapes = {{1, 1}, {2, 2}, {3, 2}, {3, 3}, {2, 4},
                                                                   {4, 4}, {4, 4}, {4, 4}, {5, 5}, {1, 3}};
  std::uint32_t seed = 1;
  for (const auto &[r, c] : shapes) {
    const compiler::ResultReport head = expectDense(random(r, c, seed++));
    if (r <= 2 && c <= 2) {
      EXPECT_EQ(head.realization, "dense⟨σ₁⟩") << r << " × " << c; // σ₁ exactly
    }
  }
  EXPECT_EQ(expectDense({{5}}).realization, "dense⟨σ₁⟩");
  EXPECT_EQ(rotations_, 0U); // V's one reachable column is e₀ (its padding column, which no input reaches, unreduced)
  expectDense({{-5}});
  EXPECT_EQ(rotations_, 1U); // a sign fix
}

// −I: two sign fixes, all Clifford; [[0, 2], [1, 0]] at σ₁ = 2, 2 R; diag(3, 1) at 3.
TEST_F(DenseTest, S1sSmallBlocks) {
  const compiler::ResultReport minus = expectDense({{-1, 0}, {0, -1}});
  EXPECT_EQ(minus.t.at.front(), "0");
  EXPECT_EQ(minus.r.at.front(), "0");
  EXPECT_EQ(minus.alpha.expression, "1");
  const compiler::ResultReport swap = expectDense({{0, 2}, {1, 0}});
  EXPECT_EQ(swap.alpha.expression, "2");
  EXPECT_EQ(swap.r.at.front(), "2");
  const compiler::ResultReport diagonal = expectDense({{3, 0}, {0, 1}});
  EXPECT_EQ(diagonal.alpha.expression, "3");
  expectDense({{1, 1}, {0, 1}});                  // σ₁ = (1 + √5)/2
  expectDense({{1, 2, 3}});                       // a row
  expectDense({{1}, {-2}, {2}});                  // a column, padded to 4 rows
  expectDense({{2, 0, 0}, {0, 2, 0}, {0, 0, 2}}); // 2·I on Range 3, padded
}

// Only the columns an input reaches are reduced: a 16 × 1 column needs no rotation for the 15 columns
// its |0⟩ qubits never hold. Its rows past the columns are `out`'s own, |0⟩ (Construction.h): no fresh qubits moved
// onto them by swaps (12 qubits and 6 for the 3 × 1 column, its rows' width more than once).
TEST_F(DenseTest, OnlyReachableColumns) {
  Block column;
  for (std::int64_t k = 1; k <= 16; ++k) {
    column.push_back({k % 3 == 0 ? -k : k});
  }
  const compiler::ResultReport head = expectDense(column);
  EXPECT_EQ(rotations_, 15U);
  EXPECT_EQ(head.qubits.at.front(), "8"); // 4 rows, the core's ancilla, 3 for the multi-controlled rotations
  EXPECT_EQ(head.t.at.front(), "180");
  const compiler::ResultReport three = expectDense({{1}, {-2}, {2}});
  EXPECT_EQ(rotations_, 2U);
  EXPECT_EQ(three.qubits.at.front(), "4");
}

// Ill-conditioned blocks (H4's, scaled to integers): the Givens angle is arcsin(Y/ρ) at |Y| ≪ |X| (arccos(X/ρ)
// would lose its digits in IEEE double), and a − b·√δ is written over a − b's one-signed terms
// (ExactExprs::spellable), so dense builds them rather than leaving them to the entry loader at twice σ₁.
TEST_F(DenseTest, IllConditionedBlocks) {
  expectDense({{2'000'000, 1}, {0, 1'000'000}});
  expectDense({{2'000'000'000, 1}, {0, 1'000'000'000}});
  expectDense({{1'000'000, 1}, {1, -1'000'000}});
  expectDense({{1, 1'000'000}, {0, 1}});
  expectDense({{1, 0, 0}, {0, 1'000'000, 0}, {0, 1, 1}});
}

// What dense leaves to others: a parametric shape, an irrational entry, a zero block.
TEST_F(DenseTest, LeavesWhatItDoesNotBuild) {
  EXPECT_NE(headline(R"mb(marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i * $j + 1">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                     {{"N", 3}})
                .rfind("dense", 0),
            0U);
  EXPECT_NE(headline(R"mb(marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sqrt(2.0) ^ ($i * 2 + $j)">) : !marble.matrix<["2"], ["2"]>
    marble.return %0 : !marble.matrix<["2"], ["2"]>
  })mb",
                     {})
                .rfind("dense", 0),
            0U);
}

// A const is fixed data (its value is given at compile): (M + I)/τ − I at τ = 3/5, the shape of a
// collision block, is built by dense at σ₁ and simulated, where reading @tau would leave it to an LCU over its terms; a
// diagonal over a const is the table class's.
TEST_F(DenseTest, AConstIsFixedData) {
  const Block m = {{1, -2, 0}, {3, 1, -1}, {0, 2, 2}};
  const std::string text = R"mb(marble.program "" {
    marble.const @tau
    marble.table @m : scalar ["9"] = ["1", "-2", "0", "3", "1", "-1", "0", "2", "2"]
    %0 = marble.comp "i", "j" (#marble.scalar<"(@m{$i * 3 + $j} + [$i == $j]) / @tau - [$i == $j]">) : !marble.matrix<["3"], ["3"]>
    marble.return %0 : !marble.matrix<["3"], ["3"]>
  })mb";
  consts_ = {{"tau", "3/5"}};
  {
    Request request;
    request.targets.push_back({});
    std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
    ASSERT_TRUE(compiled && !(*compiled)->failed()) << diagnostics_;
    const Compiled &out = **compiled;
    EXPECT_EQ(out.report().frontier.front().realization.rfind("dense", 0), 0U)
        << out.report().frontier.front().realization;
    expectCounted(out.report());
    expectBlock(
        out, 0, {3}, {3},
        [&](const Value &row, const Value &col) -> std::complex<double> {
          const double one = row[0] == col[0] ? 1.0 : 0.0;
          return (static_cast<double>(m[row[0]][col[0]]) + one) * 5.0 / 3.0 - one;
        },
        text);
  }
  // The table reads the const as fixed data whether it is written inside the entry or extracted as the scale: the two
  // tie in α, α·cost and qubits (and gates), and the written entry's table counts its constant factor's phase as a
  // bound (its class is not decided by form), so the scaled table, whose counts are exact, heads (the
  // ladder: exact counts before upper bounds).
  EXPECT_EQ(headline(R"mb(marble.program "" {
    marble.const @tau
    marble.table @m : scalar ["5"] = ["1", "-2", "4", "3", "1"]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * @m{$i} / @tau">) : !marble.matrix<["5"], ["5"]>
    marble.return %0 : !marble.matrix<["5"], ["5"]>
  })mb",
                     {}),
            "1 / @tau · diagonal⟨table⟩");
}

// A construction past its share of the work leaves the piece to the others, never fails the compilation:
// in general: blocks whose dense core's characteristic polynomial is past the budget (n⁴·l² for entries of 10^4 to
// 10^5 digits), which would fail the compilation ("a characteristic polynomial needs more than 10000000 steps"), are
// built by the entry loader, whose diagonal on the pair of shapes the table class loads, and a diagonal one by the
// diagonal table.
TEST_F(DenseTest, ABlockPastItsWorkIsLeftToTheOthers) {
  const auto program = [](const std::string &weight, int m) {
    const std::string type = "!marble.matrix<[\"" + std::to_string(m) + "\"], [\"" + std::to_string(m) + "\"]>";
    return "marble.program \"\" {\n    %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"" + weight + "\">) : " + type +
           "\n    marble.return %0 : " + type + "\n  }";
  };
  // the entry loader, its table or its per-value form: the exact arithmetic of the dense candidate is charged by the
  // numbers' sizes, which leaves the later loader less of the share, and the per-value form
  // needs no exact entries. Blocks of full rank, Vandermonde matrices: 3^(5000·(8·i + j)) is the rank one
  // 3^(40000·i)·3^(5000·j), which the exponential split reads. The identity a summand of its own (diagonal⟨identity⟩)
  for (const std::string &text :
       {program("3 ^ (5000 * $i * $j)", 8), program("3 ^ (20000 * $i * $j) + [$i == $j]", 4)}) {
    EXPECT_TRUE(headline(text, {}).starts_with("entry loader⟨") ||
                headline(text, {}).starts_with("(entry loader⟨table⟩ + "))
        << headline(text, {});
  }
  EXPECT_EQ(headline(program("[$i == $j] * 3 ^ (100 * $i * $i)", 32), {}), "diagonal⟨table⟩");
  // a linear exponent is a bit product's, (3^3000)^i (2.0^(-i) is (1/2)^i)
  EXPECT_EQ(headline(program("[$i == $j] * 3 ^ (3000 * $i)", 32), {}), "diagonal⟨bit product⟩");
}

} // namespace
} // namespace marble::compile::testing
