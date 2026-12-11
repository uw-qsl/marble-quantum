// The offsets rule (Saturate/Offsets.h): the shift of a
// column register by a family's index (the map's new steps), the weighted family, and the rule on G1, G2 and G11.
// Every circuit is simulated against its matrix.

#include <cmath>
#include <format>
#include <functional>
#include <numbers>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

std::int64_t floorMod(std::int64_t a, std::int64_t m) { return ((a % m) + m) % m; }
double eq(bool b) { return b ? 1.0 : 0.0; }

class OffsetsTest : public CompileFixture {
protected:
  // Σ d : Range extent. ⟦formula | i, j : Range N⟧, with the scale `weight` on it where given.
  static std::string family(const std::string &extent, const std::string &formula, const std::string &weight = "",
                            const std::string &decls = "") {
    const std::string m = R"(!marble.matrix<["N"], ["N"]>)";
    std::string body = std::format(R"(      %1 = marble.comp "i", "j" (#marble.scalar<"{}">) : {})", formula, m);
    std::string yielded = "%1";
    if (!weight.empty()) {
      body += std::format("\n      %2 = marble.scale (#marble.scalar<\"{}\">) %1 : {}", weight, m);
      yielded = "%2";
    }
    return std::format(R"(marble.program "N >= 2" {{
    {}
    %0 = marble.sum "d" : !marble.shape<["{}"]> {{
{}
      marble.yield {} : {}
    }} : {}
    marble.return %0 : {}
  }})",
                       decls, extent, body, yielded, m, m, m);
  }
  // The headline's report of `text` at N, lowering off (the fixture's report); α there.
  std::optional<compiler::ResultReport> reportAt(const std::string &text, std::int64_t n) {
    return report(text, {{"N", std::to_string(n)}});
  }
  double alphaAt(const std::string &text, std::int64_t n) {
    const std::optional<compiler::ResultReport> head = reportAt(text, n);
    return head ? reportDecimal(head->alpha.decimal.front()) : -1;
  }
  // `got` is `want` to the fixture's tolerance (relative above 1).
  static void expectClose(double got, double want, const std::string &what = "") {
    EXPECT_NEAR(got, want, kTolerance * std::max(1.0, std::abs(want))) << what;
  }
  // The headline's realization at N, lowering off.
  std::string realization(const std::string &text, std::int64_t n) { return headline(text, {{"N", n}}); }
};

// The map's register steps with d a family index: (j ± d) mod N for N a power of 2 or not, j − d and j + d + 1
// truncated, the mirror [j = i + d]; the family's α is its extent and the circuit the sum of the shifts.
TEST_F(OffsetsTest, TheShiftByAFamilyIndex) {
  struct Form {
    using Shifted = std::function<bool(std::int64_t, std::int64_t, std::int64_t, std::int64_t)>;
    using Count = std::function<std::int64_t(std::int64_t)>;
    Form(std::string formula, std::string extent, Shifted shifted, Count count)
        : formula(std::move(formula)), extent(std::move(extent)), shifted(std::move(shifted)), count(std::move(count)) {
    }
    std::string formula;
    std::string extent;
    Shifted shifted; // i, j, d, N
    Count count;     // the extent at N
  };
  const std::vector<Form> forms{
      {"[$i == ($j + $d) mod N]", "N", [](auto i, auto j, auto d, auto n) { return i == floorMod(j + d, n); },
       [](auto n) { return n; }},
      {"[$i == ($j - $d) mod N]", "N", [](auto i, auto j, auto d, auto n) { return i == floorMod(j - d, n); },
       [](auto n) { return n; }},
      {"[($i + $d) mod N == $j]", "N", [](auto i, auto j, auto d, auto n) { return j == floorMod(i + d, n); },
       [](auto n) { return n; }},
      {"[$i == $j - $d]", "N", [](auto i, auto j, auto d, auto) { return i == j - d; }, [](auto n) { return n; }},
      {"[$j == $i + $d]", "N", [](auto i, auto j, auto d, auto) { return j == i + d; }, [](auto n) { return n; }},
      {"[$i == $j + $d + 1]", "N - 1", [](auto i, auto j, auto d, auto) { return i == j + d + 1; },
       [](auto n) { return n - 1; }},
      {"[$i == $j + $d]", "N", [](auto i, auto j, auto d, auto) { return i == j + d; }, [](auto n) { return n; }},
  };
  for (const Form &f : forms) {
    for (const std::int64_t n : {2, 3, 4, 5, 6, 7}) {
      SCOPED_TRACE(std::format("{} at N = {}", f.formula, n));
      const std::string text = family(f.extent, f.formula);
      const std::string built = realization(text, n);
      EXPECT_EQ(built.find("loader"), std::string::npos) << built;
      expectEncodesAt(text, {{"N", n}}, {n}, {n}, [&](const Value &row, const Value &col) {
        double sum = 0;
        for (std::int64_t d = 0; d < f.count(n); ++d) {
          sum += eq(f.shifted(row[0], col[0], d, n));
        }
        return sum;
      });
    }
  }
}

// The weighted family Σ_d w(d)·[i = (j + d) mod N]: the weight a loading class, the headline the family at α = S (not
// the diagonal's max|w|·N), the circuit the circulant, for N a power of 2 or not.
TEST_F(OffsetsTest, TheWeightedFamily) {
  struct Weight {
    using Value = std::function<double(std::int64_t, std::int64_t)>;
    using Total = std::function<double(std::int64_t)>;
    Weight(std::string text, Value value, Total total)
        : text(std::move(text)), value(std::move(value)), total(std::move(total)) {}
    std::string text;
    Value value; // d, N
    Total total; // S at N
  };
  const std::vector<Weight> weights{
      {"3", [](auto, auto) { return 3.0; }, [](auto n) { return 3.0 * n; }},
      {"[$d >= 1]", [](auto d, auto) { return eq(d >= 1); }, [](auto n) { return n - 1.0; }},
      {"2 * [$d < 2]", [](auto d, auto) { return 2.0 * eq(d < 2); }, [](auto n) { return 4.0 * eq(n >= 2); }},
      {"[$d >= 1] * [$d <= 2]", [](auto d, auto) { return eq(d >= 1 && d <= 2); },
       [](auto n) { return std::min<double>(2, n - 1); }},
      {"exp(-1.0 * $d)", [](auto d, auto) { return std::exp(-1.0 * static_cast<double>(d)); },
       [](auto n) { return (1 - std::exp(-static_cast<double>(n))) / (1 - std::exp(-1.0)); }},
      {"exp(0.5 * $d)", [](auto d, auto) { return std::exp(0.5 * static_cast<double>(d)); },
       [](auto n) { return (1 - std::exp(0.5 * static_cast<double>(n))) / (1 - std::exp(0.5)); }},
      {"2 * exp(-1.0 * $d) * [$d >= 1]",
       [](auto d, auto) { return d >= 1 ? 2 * std::exp(-1.0 * static_cast<double>(d)) : 0.0; },
       [](auto n) {
         return 2 * std::exp(-1.0) * (1 - std::exp(-(static_cast<double>(n) - 1))) / (1 - std::exp(-1.0));
       }},
      {"0.5 ^ $d", [](auto d, auto) { return std::pow(0.5, static_cast<double>(d)); },
       [](auto n) { return 2 * (1 - std::pow(0.5, static_cast<double>(n))); }},
  };
  for (const Weight &w : weights) {
    for (const std::int64_t n : {2, 3, 4, 5, 6, 7}) {
      SCOPED_TRACE(std::format("weight {} at N = {}", w.text, n));
      const std::string text = family("N", "[$i == ($j + $d) mod N]", w.text);
      expectEncodesAt(text, {{"N", n}}, {n}, {n}, [&](const Value &row, const Value &col) {
        double sum = 0;
        for (std::int64_t d = 0; d < n; ++d) {
          sum += w.value(d, n) * eq(row[0] == floorMod(col[0] + d, n));
        }
        return sum;
      });
      const std::optional<compiler::ResultReport> head = reportAt(text, n);
      ASSERT_TRUE(head.has_value()) << diagnostics_;
      expectClose(reportDecimal(head->alpha.decimal.front()), w.total(n), head->realization);
    }
  }
}

// A band of weights that is no loading class (a Gaussian: exp(−κ(d − 3)²) is no product of single
// bits and no geometric factor) on a family of a fixed number of values is read as the table state of its weights, at
// α = their sum (the diagonal's loader would give max|w|·7), the circuit the circulant, the lemma exact and the leaf
// efficient; a negative constant is a global phase, and a band that grows with N stays the diagonal's.
TEST_F(OffsetsTest, ABandOfWeightsIsATableState) {
  struct Case {
    std::string weight;
    std::string extent;
    std::function<double(std::int64_t)> value; // d
    bool state;                                // read as the table state
  };
  const auto gauss = [](std::int64_t d) { return std::exp(-0.0625 * static_cast<double>((d - 3) * (d - 3))); };
  const std::vector<Case> cases{
      {.weight = "exp(-0.0625 * ($d - 3) * ($d - 3))", .extent = "7", .value = gauss, .state = true},
      {.weight = "3 * exp(-0.0625 * ($d - 3) * ($d - 3)) * [$d >= 1]",
       .extent = "7",
       .value = [&](auto d) { return d >= 1 ? 3 * gauss(d) : 0.0; },
       .state = true},
      {.weight = "exp(-0.0625 * ($d - 3) * ($d - 3)) * 0.5 ^ $d",
       .extent = "7",
       .value = [&](auto d) { return gauss(d) * std::pow(0.5, d); },
       .state = true},
      {.weight = "exp(-0.0625 * ($d - 3) * ($d - 3)) * [$d <= 4]",
       .extent = "7",
       .value = [&](auto d) { return d <= 4 ? gauss(d) : 0.0; },
       .state = true},
      {.weight = "-1 * exp(-0.0625 * ($d - 3) * ($d - 3))",
       .extent = "7",
       .value = [&](auto d) { return -gauss(d); },
       .state = true}, // a constant's phase is global
      {.weight = "exp(-0.0625 * ($d - 3) * ($d - 3))", .extent = "N", .value = gauss, .state = false},
  };
  for (const Case &c : cases) {
    for (const std::int64_t n : {7, 8, 9}) {
      SCOPED_TRACE(std::format("weight {} on {} values at N = {}", c.weight, c.extent, n));
      const std::string text = family(c.extent, "[$i == ($j + $d) mod N]", c.weight);
      const std::int64_t values = c.extent == "N" ? n : 7;
      expectEncodesAt(text, {{"N", n}}, {n}, {n}, [&](const Value &row, const Value &col) {
        double sum = 0;
        for (std::int64_t d = 0; d < values; ++d) {
          sum += c.value(d) * eq(row[0] == floorMod(col[0] + d, n));
        }
        return sum;
      });
      const std::optional<compiler::ResultReport> head = reportAt(text, n);
      ASSERT_TRUE(head.has_value()) << diagnostics_;
      double total = 0;
      for (std::int64_t d = 0; d < values; ++d) {
        total += std::abs(c.value(d));
      }
      if (c.state) {
        expectClose(reportDecimal(head->alpha.decimal.front()), total, head->realization);
        EXPECT_TRUE(head->efficient) << head->realization;
      } else { // a band that grows with N: the diagonal's loader, not efficient, α at least the weights' sum
        EXPECT_GE(reportDecimal(head->alpha.decimal.front()), total - 1e-9) << head->realization;
        EXPECT_FALSE(head->efficient) << head->realization;
      }
    }
  }
}

// ⟦formula | i, j : rows × cols⟧ on a program of N >= 2.
std::string comprehension(const std::string &formula, const std::string &shape = R"("N")",
                          const std::string &domain = "N >= 2") {
  const std::string m = std::format("!marble.matrix<[{}], [{}]>", shape, shape);
  return std::format(R"(marble.program "{}" {{
    %0 = marble.comp "i", "j" (#marble.scalar<"{}">) : {}
    marble.return %0 : {}
  }})",
                     domain, formula, m, m);
}

// G1, G2 and G11: the rule reads each as a function of i − j, and the circuit is the
// matrix, at α = N − 1, N − 1 and (1 − e^−N)/(1 − e^−1).
TEST_F(OffsetsTest, TheGExamples) {
  for (const std::int64_t n : {2, 3, 4, 5, 6}) {
    SCOPED_TRACE(std::format("N = {}", n));
    for (const std::string &g : {"[$i < $j]", "1 - [$j <= $i]"}) {
      const std::string text = comprehension(g);
      expectEncodesAt(text, {{"N", n}}, {n}, {n},
                      [](const Value &row, const Value &col) { return eq(row[0] < col[0]); });
      expectClose(alphaAt(text, n), static_cast<double>(n - 1));
    }
  }
  for (const std::int64_t n : {2, 3, 4, 5}) {
    SCOPED_TRACE(std::format("G11 at N = {}", n));
    const std::string text = comprehension("[$i.1 == $j.1] * exp(-1.0 * (($i.2 - $j.2) mod N))", R"("2", "N")");
    expectEncodesAt(text, {{"N", n}}, {2, n}, {2, n}, [=](const Value &row, const Value &col) {
      return eq(row[0] == col[0]) * std::exp(-static_cast<double>(floorMod(row[1] - col[1], n)));
    });
    expectClose(alphaAt(text, n), (1 - std::exp(-static_cast<double>(n))) / (1 - std::exp(-1.0)));
  }
}

// A Toeplitz matrix (B(i + 1, j + 1) = B(i, j), no modulus) read as the two sums, one for i ≥ j and one for i < j: the
// weights are what B gives at (d, 0) and (0, d + 1). Each program simulated, α as the sum of the weights.
TEST_F(OffsetsTest, ToeplitzMatrices) {
  struct Case {
    using Entry = std::function<double(std::int64_t)>;
    Case(std::string formula, Entry entry) : formula(std::move(formula)), entry(std::move(entry)) {}
    std::string formula;
    Entry entry; // B at i − j = d
  };
  const auto sum = [](std::int64_t n, const std::function<double(std::int64_t)> &f) {
    double total = 0;
    for (std::int64_t d = -(n - 1); d < n; ++d) {
      total += std::abs(f(d));
    }
    return total;
  };
  const std::vector<Case> cases{
      {"[$i > $j]", [](auto d) { return eq(d > 0); }},
      {"[$i >= $j]", [](auto d) { return eq(d >= 0); }},
      {"-3 * [$i < $j]", [](auto d) { return d < 0 ? -3.0 : 0.0; }},
      {"3 * [$i - $j >= 1] * [$i - $j <= 2]", [](auto d) { return d >= 1 && d <= 2 ? 3.0 : 0.0; }},
      {"[$i < $j] * 2 + [$i > $j]", [](auto d) { return d < 0   ? 2.0
                                                        : d > 0 ? 1.0
                                                                : 0.0; }},
      {"exp(-0.5 * ($i - $j)) * [$i >= $j]",
       [](auto d) { return d >= 0 ? std::exp(-0.5 * static_cast<double>(d)) : 0.0; }},
      {"exp(-0.5 * ($j - $i)) * [$j > $i]",
       [](auto d) { return d < 0 ? std::exp(0.5 * static_cast<double>(d)) : 0.0; }},
      {"[$i - $j >= -1] * [$i - $j <= 1]", [](auto d) { return eq(d >= -1 && d <= 1); }},
  };
  for (const Case &c : cases) {
    for (const std::int64_t n : {2, 3, 4, 5, 6}) {
      SCOPED_TRACE(std::format("{} at N = {}", c.formula, n));
      const std::string text = comprehension(c.formula);
      expectEncodesAt(text, {{"N", n}}, {n}, {n},
                      [&](const Value &row, const Value &col) { return c.entry(row[0] - col[0]); });
      expectClose(alphaAt(text, n), sum(n, c.entry), "α is the sum of the weights, the lemma's S");
    }
  }
}

// The same for the circulants: a weight of (i − j) mod N or (j − i) mod N, any loading class.
TEST_F(OffsetsTest, CirculantMatrices) {
  struct Case {
    using Entry = std::function<double(std::int64_t, std::int64_t)>;
    using Alpha = std::function<double(std::int64_t)>;
    Case(std::string formula, Entry entry, Alpha alpha)
        : formula(std::move(formula)), entry(std::move(entry)), alpha(std::move(alpha)) {}
    std::string formula;
    Entry entry; // at (i − j) mod N, N
    Alpha alpha;
  };
  const std::vector<Case> cases{
      {"[($i - $j) mod N >= 1]", [](auto d, auto) { return eq(d >= 1); }, [](auto n) { return n - 1.0; }},
      {"[($i - $j) mod N < 2] * 3", [](auto d, auto) { return d < 2 ? 3.0 : 0.0; },
       [](auto n) { return 3.0 * std::min<double>(2, n); }},
      {"exp(-2.0 * (($i - $j) mod N))", [](auto d, auto) { return std::exp(-2.0 * static_cast<double>(d)); },
       [](auto n) { return (1 - std::exp(-2.0 * n)) / (1 - std::exp(-2.0)); }},
      {"exp(-1.0 * (($i - $j) mod N) + 1.0)", [](auto d, auto) { return std::exp(1.0 - static_cast<double>(d)); },
       [](auto n) { return std::numbers::e * (1 - std::exp(-1.0 * static_cast<double>(n))) / (1 - std::exp(-1.0)); }},
      {"0.5 ^ (($i - $j) mod N)", [](auto d, auto) { return std::pow(0.5, static_cast<double>(d)); },
       [](auto n) { return 2 * (1 - std::pow(0.5, n)); }},
  };
  for (const Case &c : cases) {
    for (const std::int64_t n : {2, 3, 4, 5, 6, 7}) {
      SCOPED_TRACE(std::format("{} at N = {}", c.formula, n));
      const std::string text = comprehension(c.formula);
      expectEncodesAt(text, {{"N", n}}, {n}, {n},
                      [&](const Value &row, const Value &col) { return c.entry(floorMod(row[0] - col[0], n), n); });
      expectClose(alphaAt(text, n), c.alpha(n));
    }
  }
  // (j − i) mod N: the map [i = (j − d) mod N]
  for (const std::int64_t n : {2, 3, 4, 5, 6, 7}) {
    SCOPED_TRACE(std::format("(j - i) mod N at N = {}", n));
    const std::string text = comprehension("exp(-1.0 * (($j - $i) mod N))");
    expectEncodesAt(text, {{"N", n}}, {n}, {n}, [&](const Value &row, const Value &col) {
      return std::exp(-static_cast<double>(floorMod(col[0] - row[0], n)));
    });
    expectClose(alphaAt(text, n), (1 - std::exp(-1.0 * static_cast<double>(n))) / (1 - std::exp(-1.0)));
  }
}

// What the rule does not touch: an entry that is not a function of i − j, a map and a
// diagonal (they have their own constructions). The circuit is still the matrix.
TEST_F(OffsetsTest, WhatItLeaves) {
  const auto sums = [&](const std::string &text, std::int64_t n) {
    return realization(text, n).find("Σ") != std::string::npos;
  };
  for (const std::int64_t n : {2, 3, 4}) {
    expectEncodesAt(comprehension("$i * $j + 1"), {{"N", n}}, {n}, {n},
                    [](const Value &row, const Value &col) { return static_cast<double>(row[0] * col[0]) + 1.0; });
    EXPECT_FALSE(sums(comprehension("$i * $j + 1"), n));
    EXPECT_FALSE(sums(comprehension("[$i == ($j + 1) mod N]"), n));
    EXPECT_FALSE(sums(comprehension("[$i == $j]"), n));
  }
}

// At N = 2^100 the sums are closed forms, the counts polylog, the work the same as at N = 8, and the circuit written at
// that size has the lemma's counts (no simulation: it has 300 qubits); the geometric state's angles past the doubles
// are written as 0.0 and the gate stays. A rational ratio's too: its arccos form cancels log₂(1/θ)
// bits, its sign undecided from r^(2^i) = 2^(−2048), and r^(2^i) is a number of 2^i bits, so the size is written,
// not declined for its work (GadgetsRotations.cpp's halfTurn, ExactExprs::pow_open).
TEST_F(OffsetsTest, AtAHugeN) {
  const std::string huge = "1267650600228229401496703205376"; // 2^100
  const std::string g11 = comprehension("[$i.1 == $j.1] * exp(-1.0 * (($i.2 - $j.2) mod N))", R"("2", "N")");
  const std::vector<std::string> programs{comprehension("[$i < $j]"),
                                          comprehension("1 - [$j <= $i]"),
                                          g11,
                                          comprehension("exp(-0.5 * ($i - $j)) * [$i >= $j]"),
                                          comprehension("0.5 ^ ($i - $j) * [$i >= $j]"),
                                          comprehension("(2 / 3) ^ ($i - $j) * [$i >= $j]")};
  for (const std::string &text : programs) {
    const std::optional<compiler::ResultReport> small = report(text, {{"N", "8"}});
    const Compiled::Work smallWork = work_;
    const std::optional<compiler::ResultReport> big = report(text, {{"N", huge}});
    ASSERT_TRUE(small && big) << diagnostics_;
    EXPECT_TRUE(big->efficient) << big->realization;
    expectWorkAsSmall(smallWork);
    Request request; // lowering on: the file's counts against the lemma's
    request.targets.push_back({{"N", huge}});
    std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
    ASSERT_TRUE(compiled.has_value()) << diagnostics_;
    ASSERT_FALSE((*compiled)->failed()) << diagnostics_;
    ASSERT_FALSE((*compiled)->circuits().empty()) << big->realization;
    expectCounted((*compiled)->report());
  }
  const std::optional<compiler::ResultReport> g1 = report(programs[0], {{"N", huge}});
  ASSERT_TRUE(g1.has_value());
  expectClose(reportDecimal(g1->alpha.decimal.front()) / 1.2676506002282294e30, 1.0); // N − 1
  EXPECT_EQ(g1->alpha.expression, "N - 1");
}

// a family of one value. [j − i ≥ 2]'s second sum runs over Range (N − 1), which is one value at N = 2,
// and its weights are 0 there (n = 0): S = 0 makes it the zero matrix, whatever its circuit, so the compilation at
// {2, 8} succeeds and both circuits are the matrix.
TEST_F(OffsetsTest, AFamilyOfOneValueWithNoWeight) {
  const std::string text = comprehension("[$j - $i >= 2]");
  expectEncodes(text, {2, 8}, {"N"}, {"N"},
                [](const Value &row, const Value &col) { return eq(col[0] - row[0] >= 2); });
  // a Toeplitz band whose both sums are empty at N = 2, and a circulant whose interval is empty there
  expectEncodes(
      comprehension("[$i - $j >= 2] + [$j - $i >= 3] * 2"), {3, 8}, {"N"}, {"N"},
      [](const Value &row, const Value &col) { return eq(row[0] - col[0] >= 2) + 2 * eq(col[0] - row[0] >= 3); });
  for (const std::int64_t n : {2, 3, 4, 8}) {
    expectEncodesAt(comprehension("[($i - $j) mod N >= 2] * 3"), {{"N", n}}, {n}, {n},
                    [&](const Value &row, const Value &col) { return 3 * eq(floorMod(row[0] - col[0], n) >= 2); });
  }
}

// r = 1 decided (exp(0.0·d) is the uniform class), r undecided against 1 (a const: the diagonal stays), two geometric
// factors (no class), a complex constant, a negative one, and lo > 0 with a ratio above 1.
TEST_F(OffsetsTest, WhatTheLoadingClassesRead) {
  struct Case {
    using Value = std::function<std::complex<double>(std::int64_t, std::int64_t)>;
    using Total = std::function<double(std::int64_t)>;
    Case(std::string weight, Value value, Total total, bool loaded)
        : weight(std::move(weight)), value(std::move(value)), total(std::move(total)), loaded(loaded) {}
    std::string weight;
    Value value; // d, N
    Total total; // α there, or nullptr: the diagonal's
    bool loaded; // read as a state
  };
  const std::vector<Case> cases{
      {"exp(0.0 * $d)", [](auto, auto) { return 1.0; }, [](auto n) { return static_cast<double>(n); },
       false}, // r = 1 folds to the constant 1: the plain Σ at α = N
      {"exp(-1.0 * $d) * 0.5 ^ $d", [](auto d, auto) { return std::exp(-1.0 * d) * std::pow(0.5, d); }, nullptr, false},
      {"@c ^ $d", [](auto d, auto) { return std::pow(0.5, d); }, nullptr, false},
      {"im * [$d >= 1]", [](auto d, auto) { return d >= 1 ? std::complex<double>(0, 1) : 0.0; },
       [](auto n) { return n - 1.0; }, true},
      {"-3 * exp(-1.0 * $d)", [](auto d, auto) { return -3 * std::exp(-1.0 * d); },
       [](auto n) { return 3 * (1 - std::exp(-1.0 * static_cast<double>(n))) / (1 - std::exp(-1.0)); }, true},
      {"exp(0.5 * $d) * [$d >= 2]", [](auto d, auto) { return d >= 2 ? std::exp(0.5 * d) : 0.0; },
       [](auto n) { return std::numbers::e * (1 - std::exp(0.5 * (n - 2))) / (1 - std::exp(0.5)); }, true},
  };
  consts_["c"] = "1/2";
  for (const Case &c : cases) {
    for (const std::int64_t n : {3, 4, 5, 6}) {
      SCOPED_TRACE(std::format("weight {} at N = {}", c.weight, n));
      const std::string text = family("N", "[$i == ($j + $d) mod N]", c.weight, "marble.const @c");
      expectEncodesAt(text, {{"N", n}}, {n}, {n}, [&](const Value &row, const Value &col) {
        std::complex<double> sum = 0;
        for (std::int64_t d = 0; d < n; ++d) {
          sum += c.value(d, n) * eq(row[0] == floorMod(col[0] + d, n));
        }
        return sum;
      });
      const std::optional<compiler::ResultReport> head = reportAt(text, n);
      ASSERT_TRUE(head.has_value()) << diagnostics_;
      EXPECT_EQ(head->realization.find("⟨interval⟩") != std::string::npos ||
                    head->realization.find("⟨geometric⟩") != std::string::npos,
                c.loaded)
          << head->realization;
      if (c.total) {
        expectClose(reportDecimal(head->alpha.decimal.front()), c.total(n), head->realization);
      }
    }
  }
}

// A padding input meets the register adder of a track whose column is padded: x = M, v = 0 (the flag of
// addRegisterModulus ends at 1 there). Every column of a map over Range 3 (code 3 padding) is simulated, padding
// columns 0.
TEST_F(OffsetsTest, APaddingInputOnTheModularRegisterAdder) {
  for (const std::int64_t n : {3, 5, 6, 7}) {
    SCOPED_TRACE(std::format("N = {}", n));
    expectEncodesAt(family("N", "[$i == ($j + $d) mod N]"), {{"N", n}}, {n}, {n},
                    [&](const Value &row, const Value &col) {
                      double sum = 0;
                      for (std::int64_t d = 0; d < n; ++d) {
                        sum += eq(row[0] == floorMod(col[0] + d, n));
                      }
                      return sum;
                    });
  }
}

// The rule needs N ≥ 2 decided at the cut domain: with the targets N = 1 and N = 3 in one request, a program of N ≥ 1
// has no offset family, and both circuits are the matrix (at N = 1 the zero matrix is not encoded: α = 0 compiles).
TEST_F(OffsetsTest, NThatMayBeOne) {
  const std::string text = comprehension("[$i < $j] * 2", R"("N")", "N >= 1");
  Request request;
  request.lower = false;
  request.targets = {{{"N", "3"}}, {{"N", "4"}}, {{"N", "1"}}};
  std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
  ASSERT_TRUE(compiled.has_value()) << diagnostics_;
  EXPECT_EQ((*compiled)->report().frontier.front().realization.find("Σ"), std::string::npos);
}

} // namespace
} // namespace marble::compile::testing
