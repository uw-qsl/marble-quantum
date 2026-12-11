// The fused sum at its edges: a summand repeated, a component of one value with a negative weight,
// a product whose left factor's rows are wider than its columns, registers too large to enumerate
// and a scale that reads a parameter. Each simulated against the program's matrix where it compiles.

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

const std::vector<double> kW{0.25, 0.25, 1};
const std::vector<double> kP{1, 2, 3};
const std::vector<double> kQ{2, -1, 1};

// A program of one comprehension on `rows` × `cols` (each a list of extents), reading the tables @w, @p, @q, @n and
// @wv; its domain `domain`.
std::string program(const std::string &weight, const std::string &rows, const std::string &cols,
                    const std::string &domain = "") {
  const std::string type = "!marble.matrix<[" + rows + "], [" + cols + "]>";
  return R"mb(marble.program ")mb" + domain + R"mb(" {
    marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
    marble.table @wv : scalar ["3"] = ["1 / 4", "-1 / 4", "0"]
    marble.table @p : scalar ["3"] = ["1", "2", "3"]
    marble.table @q : scalar ["3"] = ["2", "-1", "1"]
    marble.table @n : scalar ["1"] = ["-2"]
    %0 = marble.comp "a", "b" (#marble.scalar<")mb" +
         weight + R"mb(">) : )mb" + type + R"mb(
    marble.return %0 : )mb" +
         type + R"mb(
  })mb";
}

constexpr const char *kCube = R"("3", "3", "3")";

class FusedEdgesTest : public CompileFixture {
protected:
  compiler::ResultReport head(const std::string &text, const std::map<std::string, std::string> &target = {}) {
    Request request;
    request.lower = false;
    request.targets.push_back(target);
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return (*c)->report().frontier.front();
  }
};

// a + a + b counts a twice: the summands are a multiset, so a repeated summand is not fused once.
TEST_F(FusedEdgesTest, ARepeatedSummandCountsTwice) {
  const std::string text = program("@p{$a.1} * @w{$b} + @p{$a.1} * @w{$b} + @q{$a.1} * @p{$b}", kCube, R"("3")");
  // the fused core, alone or split before distribution beside the unread rows' 1: one α in two forms
  EXPECT_NE(head(text).realization.find("fused sum⟨σ₁⟩"), std::string::npos) << head(text).realization;
  expectEncodesAt(text, {}, {3, 3, 3}, {3}, [](const Value &a, const Value &b) -> std::complex<double> {
    return 2 * kP[a[0]] * kW[b[0]] + kQ[a[0]] * kP[b[0]];
  });
  const std::string twice =
      program("2 * @p{$a.1} * @w{$b} + @q{$a.1} * @p{$b} + 2 * @p{$a.1} * @w{$b}", kCube, R"("3")");
  expectEncodesAt(twice, {}, {3, 3, 3}, {3}, [](const Value &a, const Value &b) -> std::complex<double> {
    return 4 * kP[a[0]] * kW[b[0]] + kQ[a[0]] * kP[b[0]];
  });
}

// a component of one value with weight −2 keeps its sign in the core: its basis is +1.
TEST_F(FusedEdgesTest, AOneValueComponentKeepsItsSign) {
  const std::string text =
      program("@n{$a.1} * @p{$a.2} * @w{$b} + @n{$a.1} * @q{$a.2} * @p{$b}", R"("1", "3")", R"("3")");
  EXPECT_EQ(head(text).realization.rfind("fused sum", 0), 0U);
  expectEncodesAt(text, {}, {1, 3}, {3}, [](const Value &a, const Value &b) -> std::complex<double> {
    return -2 * (kP[a[1]] * kW[b[0]] + kQ[a[1]] * kP[b[0]]);
  });
}

// a product whose left factor's rows (8) pass its columns (2): the rows need fresh qubits, not the output's, which
// hold what the right factor left in |0⟩. They are moved by swaps.
TEST_F(FusedEdgesTest, AWiderLeftFactorInAProduct) {
  const std::string text = R"mb(marble.program "" {
    marble.table @l : scalar ["16"] = ["1", "2", "0", "-1", "3", "1", "2", "2", "-1", "0", "1", "1", "2", "-3", "0", "1"]
    marble.table @u : scalar ["2"] = ["1", "-2"]
    marble.table @v : scalar ["8"] = ["1", "0", "2", "-1", "1", "1", "3", "-2"]
    %0 = marble.comp "a", "b" (#marble.scalar<"@l{$a * 2 + $b}">) : !marble.matrix<["8"], ["2"]>
    %1 = marble.comp "a", "b" (#marble.scalar<"@u{$a} * @v{$b}">) : !marble.matrix<["2"], ["8"]>
    %2 = marble.matmul %0, %1 : (!marble.matrix<["8"], ["2"]>, !marble.matrix<["2"], ["8"]>) -> !marble.matrix<["8"], ["8"]>
    marble.return %2 : !marble.matrix<["8"], ["8"]>
  })mb";
  const std::vector<double> l{1, 2, 0, -1, 3, 1, 2, 2, -1, 0, 1, 1, 2, -3, 0, 1};
  const std::vector<double> u{1, -2};
  const std::vector<double> v{1, 0, 2, -1, 1, 1, 3, -2};
  expectEncodesAt(text, {}, {8}, {8}, [&](const Value &a, const Value &b) -> std::complex<double> {
    return (l[a[0] * 2] * u[0] + l[a[0] * 2 + 1] * u[1]) * v[b[0]];
  });
}

// registers whose codes the sides would enumerate past the budget (2^20 values; 33 components, 66 bits, past a
// 64-bit code) are left to the other routes at once, not built.
TEST_F(FusedEdgesTest, RegistersTooLargeToEnumerate) {
  EXPECT_EQ(head(program("1 + $a * $b", R"("1048576")", R"("1048576")")).realization.find("fused"), std::string::npos);
  std::string wide;
  std::string weight = "@p{$a.1} * @w{$b}";
  std::string other = "@q{$a.1} * @p{$b}";
  for (int c = 1; c <= 33; ++c) {
    wide += std::string(c == 1 ? "" : ", ") + R"("3")";
    if (c > 1) {
      weight += " * @w{$a." + std::to_string(c) + "}";
      other += " * @w{$a." + std::to_string(c) + "}";
    }
  }
  EXPECT_EQ(head(program(weight + " + " + other, wide, R"("3")")).realization.find("fused"), std::string::npos);
}

// a scale that reads a parameter is not fused: such a summand stays out of case (a), and the program compiles and
// encodes at N = 2.
TEST_F(FusedEdgesTest, AParametricScaleIsNotFused) {
  const std::string text = program("N * @w{$a} * @w{$b} - 3 * @wv{$a} * @wv{$b}", R"("3")", R"("3")", "N >= 1");
  const std::vector<double> wv{0.25, -0.25, 0};
  expectEncodesAt(text, {{"N", 2}}, {3}, {3}, [&](const Value &a, const Value &b) -> std::complex<double> {
    return 2 * kW[a[0]] * kW[b[0]] - 3 * wv[a[0]] * wv[b[0]];
  });
}

} // namespace
} // namespace marble::compile::testing
