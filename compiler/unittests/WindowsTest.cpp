// The windows (Saturate/Windows.cpp): a periodic stencil on Range m as G·(I ⊗ K)·G† over windows of w
// nodes, K the window block whose diagonals sum to the stencil (the zero summand at a product: its equal split, the
// Toeplitz taper, exact). Advection–diffusion (a = 4, b = 1) at 4.976
// (σ₁ = √(64/3) = 4.619), the 4th- and 6th-order first derivatives at r = 1.070 and 1.064, each simulated against its
// circulant; the same work at every m; what the rule leaves.

#include <cmath>
#include <format>
#include <limits>
#include <numbers>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

// A stencil's program on Range m: s_δ at j − i ≡ δ, written as the brackets [(i + a) mod m == j] (δ > 0),
// [i == (j + a) mod m] (δ < 0) and [i == j].
std::string program(const std::map<std::int64_t, std::string> &s, std::int64_t least) {
  std::string body;
  for (const auto &[delta, c] : s) {
    const std::string a = std::to_string(delta < 0 ? -delta : delta);
    const std::string bracket = delta == 0  ? "[$i == $j]"
                                : delta > 0 ? "[($i + " + a + ") mod m == $j]"
                                            : "[$i == ($j + " + a + ") mod m]";
    body += std::format("{}{} * {}", body.empty() ? "" : " + ", c, bracket);
  }
  return R"mb(marble.program "m >= )mb" + std::to_string(least) + R"mb(" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
         body + R"mb(">) : !marble.matrix<["m"], ["m"]>
    marble.return %0 : !marble.matrix<["m"], ["m"]>
  })mb";
}

// σ₁ of the circulant, max over θ of |Σ_δ s_δ·e^(iδθ)|, on a fine grid: the test's oracle (a lower bound).
double symbolMax(const std::map<std::int64_t, double> &s) {
  double best = 0;
  constexpr int kSteps = 65'536; // 2^16
  for (int k = 0; k < kSteps; ++k) {
    const double theta = 2 * std::numbers::pi * k / kSteps;
    std::complex<double> v = 0;
    for (const auto &[delta, c] : s) {
      v += c * std::polar(1.0, static_cast<double>(delta) * theta);
    }
    best = std::max(best, std::abs(v));
  }
  return best;
}

class WindowsTest : public CompileFixture {
protected:
  compiler::ResultReport head(const std::string &text, std::int64_t m,
                              const std::map<std::string, std::string> &consts = {}) {
    Request request;
    request.lower = false;
    request.targets.push_back({{"m", std::to_string(m)}});
    request.consts = consts;
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    work_ = (*c)->work();
    return (*c)->report().frontier.front();
  }
  // The nodes the rule added to the compile of `text` at m (the trace's count for windows).
  std::optional<std::uint64_t> added(const std::string &text, std::int64_t m) {
    Request request;
    request.lower = false;
    request.targets.push_back({{"m", std::to_string(m)}});
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c) {
      ADD_FAILURE() << diagnostics_;
      return std::nullopt;
    }
    for (const auto &[rule, nodes] : (*c)->report().trace.explorationRules) {
      if (rule == "windows") {
        return nodes;
      }
    }
    ADD_FAILURE() << "the trace counts no rule named windows";
    return std::nullopt;
  }
  // The circulant simulated at each m: α·B[i][j] = s_((j − i) mod m), offsets aliasing as they do.
  void expectStencil(const std::string &text, const std::map<std::int64_t, double> &s,
                     const std::vector<std::int64_t> &ms) {
    for (const std::int64_t m : ms) {
      expectEncodesAt(text, {{"m", m}}, {m}, {m}, [&](const Value &i, const Value &j) -> std::complex<double> {
        double v = 0;
        for (const auto &[delta, c] : s) {
          v += (((i[0] + delta) % m) + m) % m == j[0] ? c : 0.0;
        }
        return v;
      });
    }
  }
};

// Advection–diffusion, (−1, 2, −1) + 4·(central difference): s = {−1: −3, 0: 2, 1: 1}. 6 as an LCU of shifts.
TEST_F(WindowsTest, AdvectionDiffusion) {
  const std::string text = program({{-1, "-3"}, {0, "2"}, {1, "1"}}, 3);
  const compiler::ResultReport h = head(text, 16);
  // the taper's 8·‖K‖: below the LCU's 6, above the SDP's 4.662 (the symbol route,
  // F·diag(ĉ)·F† at σ₁, is the exact way to it)
  EXPECT_EQ(h.alpha.decimal.front(), "4.975945430") << h.realization;
  EXPECT_TRUE(h.efficient);
  EXPECT_NE(h.realization.find("gather"), std::string::npos) << h.realization;
  EXPECT_GE(reportDecimal(h.alpha.decimal.front()), std::sqrt(64.0 / 3)); // σ₁
  expectStencil(text, {{-1, -3}, {0, 2}, {1, 1}}, {8, 9, 11});
}

// The 4th- and 6th-order first derivatives at w = 8: r = α/σ₁ 1.0701 and 1.0644 by the taper.
TEST_F(WindowsTest, Derivatives) {
  const std::string fourth = program({{-2, "1 / 12"}, {-1, "-2 / 3"}, {1, "2 / 3"}, {2, "-1 / 12"}}, 5);
  const std::map<std::int64_t, double> s4{{-2, 1.0 / 12}, {-1, -2.0 / 3}, {1, 2.0 / 3}, {2, -1.0 / 12}};
  const compiler::ResultReport h4 = head(fourth, 16);
  EXPECT_TRUE(h4.efficient);
  EXPECT_NEAR(reportDecimal(h4.alpha.decimal.front()) / symbolMax(s4), 1.0701, 1e-4) << h4.realization;
  expectStencil(fourth, s4, {8, 10});
  const std::string sixth =
      program({{-3, "-1 / 60"}, {-2, "3 / 20"}, {-1, "-3 / 4"}, {1, "3 / 4"}, {2, "-3 / 20"}, {3, "1 / 60"}}, 7);
  const std::map<std::int64_t, double> s6{{-3, -1.0 / 60}, {-2, 3.0 / 20}, {-1, -3.0 / 4},
                                          {1, 3.0 / 4},    {2, -3.0 / 20}, {3, 1.0 / 60}};
  const compiler::ResultReport h6 = head(sixth, 16);
  EXPECT_TRUE(h6.efficient);
  EXPECT_NEAR(reportDecimal(h6.alpha.decimal.front()) / symbolMax(s6), 1.0644, 1e-4) << h6.realization;
  expectStencil(sixth, s6, {8});
}

// No enumeration at a size: m = 16 and 2^40 build the same e-graph, the steps and expressions within 4×, one α.
TEST_F(WindowsTest, DoesNotDependOnM) {
  const std::string text = program({{-1, "-3"}, {0, "2"}, {1, "1"}}, 3);
  const compiler::ResultReport small = head(text, 16);
  const Compiled::Work smallWork = work_;
  const compiler::ResultReport large = head(text, pow2(40));
  EXPECT_EQ(large.alpha.decimal.front(), small.alpha.decimal.front());
  expectWorkAsSmall(smallWork);
}

// An offset written as a difference (G24, [(i − j) mod N == 1]): the rule adds the stencil as shift maps, at
// Σ|s_δ|, and the windows where it has two offsets or more; simulated.
TEST_F(WindowsTest, AnOffsetWrittenAsADifference) {
  const auto text = [](const std::string &weight) {
    return R"mb(marble.program "m >= 3" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
           weight + R"mb(">) : !marble.matrix<["m"], ["m"]>
    marble.return %0 : !marble.matrix<["m"], ["m"]>
  })mb";
  };
  const std::string g24 = text("[($i - $j) mod m == 1]");
  const compiler::ResultReport h = head(g24, 1024);
  EXPECT_EQ(h.alpha.decimal.front(), "1.000000000") << h.realization;
  EXPECT_TRUE(h.efficient);
  expectStencil(g24, {{-1, 1}}, {3, 4, 6});
  const std::string back = text("2 * [($j - $i) mod m == 2] - [($i - $j) mod m == 1]"); // j − i ≡ 2, and ≡ −1
  EXPECT_LE(reportDecimal(head(back, 16).alpha.decimal.front()), 3 + 1e-9);
  expectStencil(back, {{2, 2}, {-1, -1}}, {4, 5});
}

// Offsets of any size are exact, the shift taken in full (a difference of 2^64 − 2 is not −2 in int64):
// [(i + K) mod m == (j − K) mod m], K = 2^63 − 1, is j ≡ i + 2K; simulated. A difference form whose constant may pass
// m − 1 is not one shift at every size, and a negative one is never true: both simulated as their matrices.
TEST_F(WindowsTest, OffsetsOfAnySize) {
  const auto text = [](const std::string &weight) {
    return R"mb(marble.program "m >= 3" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
           weight + R"mb(">) : !marble.matrix<["m"], ["m"]>
    marble.return %0 : !marble.matrix<["m"], ["m"]>
  })mb";
  };
  constexpr std::int64_t kK = std::numeric_limits<std::int64_t>::max();
  const std::string huge = text("[($i + 9223372036854775807) mod m == ($j + (0 - 9223372036854775807)) mod m]");
  for (const std::int64_t m : {3, 5, 7}) {
    const std::int64_t shift = (2 * (kK % m)) % m; // 2K mod m
    expectEncodesAt(huge, {{"m", m}}, {m}, {m}, [&](const Value &i, const Value &j) -> std::complex<double> {
      return j[0] == (i[0] + shift) % m ? 1.0 : 0.0;
    });
  }
  const std::string past = text("[($i - $j) mod m == 5]");                       // a shift at m ≥ 6, nothing at m < 6
  const std::string negative = text("2 * [$i == $j] + [($i - $j) mod m == -1]"); // the bracket is never true
  for (const std::int64_t m : {4, 5, 7, 9}) {
    expectEncodesAt(past, {{"m", m}}, {m}, {m}, [&](const Value &i, const Value &j) -> std::complex<double> {
      return (((i[0] - j[0]) % m) + m) % m == 5 ? 1.0 : 0.0;
    });
    expectEncodesAt(negative, {{"m", m}}, {m}, {m},
                    [&](const Value &i, const Value &j) -> std::complex<double> { return i[0] == j[0] ? 2.0 : 0.0; });
  }
}

// A stencil that is its own transpose and is written as its shift maps already (the identity, a multiple of it): as
// written the rule writes the entry again, and for the transposed matrix it finds that same member, which says only
// that the matrix is its own transpose. It adds nothing.
TEST_F(WindowsTest, AStencilWrittenAsItsShiftMapsThatIsItsOwnTransposeAddsNothing) {
  EXPECT_EQ(added(program({{0, "1"}}, 3), 8), 0U);
  EXPECT_EQ(added(program({{0, "2"}}, 3), 8), 0U);
}

// What the rule leaves: one shift (a map already), a shift with no modulus (not periodic), a coefficient that is a
// const (not a rational), a constant summand (not a stencil); below w the gather declines (m = 3 < 4 for the
// 4th-order derivative, whose offsets need w ≥ 4): the shifts' LCU.
TEST_F(WindowsTest, WhatItLeaves) {
  const auto gathered = [&](const std::string &text, std::int64_t m) {
    const std::map<std::string, std::string> consts =
        text.contains("@c") ? std::map<std::string, std::string>{{"c", "1/2"}} : std::map<std::string, std::string>{};
    return head(text, m, consts).realization.find("gather") != std::string::npos;
  };
  EXPECT_FALSE(gathered(program({{1, "2"}}, 3), 8));
  EXPECT_FALSE(gathered(R"mb(marble.program "m >= 3" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j] - [$i + 1 == $j]">) : !marble.matrix<["m"], ["m"]>
    marble.return %0 : !marble.matrix<["m"], ["m"]>
  })mb",
                        8));
  EXPECT_FALSE(gathered(R"mb(marble.program "m >= 3" {
    marble.const @c
    %0 = marble.comp "i", "j" (#marble.scalar<"@c * [$i == $j] - [($i + 1) mod m == $j]">) : !marble.matrix<["m"], ["m"]>
    marble.return %0 : !marble.matrix<["m"], ["m"]>
  })mb",
                        8));
  EXPECT_FALSE(gathered(R"mb(marble.program "m >= 3" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1 + [$i == $j] - [($i + 1) mod m == $j]">) : !marble.matrix<["m"], ["m"]>
    marble.return %0 : !marble.matrix<["m"], ["m"]>
  })mb",
                        8));
  EXPECT_FALSE(gathered(program({{-2, "1 / 12"}, {-1, "-2 / 3"}, {1, "2 / 3"}, {2, "-1 / 12"}}, 3), 3));
}

} // namespace
} // namespace marble::compile::testing
