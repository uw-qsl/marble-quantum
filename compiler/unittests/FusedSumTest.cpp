// The fused sum, case (a) with orthogonal components (OrthogonalSum.h): F1's four
// moment summands fused at max_k ‖T_k‖ = 81√6/32, −I beside them by the sum combinator, α = 1 + 81√6/32 = 7.200271
// every column simulated; and the sums it leaves to the LCU.

#include <format>

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

using Point = std::map<std::string, std::int64_t>;

const std::vector<double> kW{0.25, 0.25, 1};
const std::vector<double> kVel{1, -1, 0};

std::string program(const std::string &weight, const std::string &shape) {
  return R"mb(marble.program "" {
    marble.table @vel : index ["3"] = ["1", "-1", "0"]
    marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
    %0 = marble.comp "a", "b" (#marble.scalar<")mb" +
         weight + R"mb(">) : !marble.matrix<[)mb" + shape + "], [" + shape + R"mb(]>
    marble.return %0 : !marble.matrix<[)mb" +
         shape + "], [" + shape + R"mb(]>
  })mb";
}

constexpr const char *kF1 = "@w{$a.1} * @w{$a.2} * @w{$a.3} * (1 + 3 * (@vel[$a.1] * @vel[$b.1] + @vel[$a.2] * "
                            "@vel[$b.2] + @vel[$a.3] * @vel[$b.3])) - [($a.1, $a.2, $a.3) == ($b.1, $b.2, $b.3)]";
constexpr const char *kCube = R"("3", "3", "3")";

class FusedSumTest : public CompileFixture {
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

// The four moments fused, −I by the combinator: α = 1 + 81√6/32 exactly. The headline of F1 is the
// sectors' σ₁ (CompressionTest); the fused point stays on the frontier, with the fewest T and R.
TEST_F(FusedSumTest, F1) {
  Request request;
  request.lower = false;
  request.targets.push_back({});
  std::optional<std::unique_ptr<Compiled>> c = compile(program(kF1, kCube), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  // two fused sums, one a middle (OrthogonalSum.h): the sparse diagonal's, the least α·(T + R), and the loader's
  const compiler::ResultReport *h = nullptr;
  const compiler::ResultReport *loader = nullptr;
  for (const compiler::ResultReport &r : (*c)->report().frontier) {
    if (r.realization.starts_with("(fused sum⟨orthogonal⟩ + ")) {
      (r.headline.empty() ? loader : h) = &r;
    }
  }
  ASSERT_NE(h, nullptr) << diagnostics_;
  ASSERT_NE(loader, nullptr) << diagnostics_;
  EXPECT_EQ(loader->r.at.front(), "142"); // the loader's 128 rotations of the middle, and the bases'
  EXPECT_EQ(h->headline, compiler::kLeastCost);
  EXPECT_EQ(h->alpha.expression, "1 + 81/32 * sqrt(6)");
  EXPECT_EQ(h->alpha.decimal.front(), "7.200270911");
  // The first pass, 72 T + 16 R on 17 qubits (the reference's R): the loader's CNOTs take no branch control; the
  // sparsest column comes first, two; the rotation both sides begin with is outside the branch's control; the padding
  // flags of −P are counted without the branch's control (every member is 0 on padding), 1 AND a digit; the middle on
  // its four keys is counted (two full adders, the tree over the counts three ANDs) and folded (the branch's control
  // at the tree's root, one AND, the classes' two gates then under none), the split's XOR in place
  EXPECT_EQ(h->t.at.front(), "72");
  EXPECT_EQ(h->r.at.front(), "16");
  EXPECT_EQ(h->qubits.at.front(), "17");
  EXPECT_TRUE(countsExactAtEverySize(*h));
  EXPECT_TRUE(h->efficient);
  EXPECT_EQ((*c)->report().frontier.front().realization.rfind("compression⟨", 0), 0U);
  // after the passes, the reference's 60 T + 16 R on 20 qubits: the bases' AND a digit shared by both sides (12 T,
  // 3 qubits held across the middle, whose adders write and restore the digits' bits: PassValues.h)
  c->reset();
  request.lower = true;
  std::optional<std::unique_ptr<Compiled>> lowered = compile(program(kF1, kCube), request);
  ASSERT_TRUE(lowered.has_value()) << diagnostics_;
  const auto cost = std::ranges::find_if((*lowered)->report().circuits, [](const compiler::CircuitReport &r) {
    return r.headline == compiler::kLeastCost;
  });
  ASSERT_NE(cost, (*lowered)->report().circuits.end());
  EXPECT_EQ(cost->t, 72U);
  EXPECT_EQ(cost->r, 16U);
  EXPECT_EQ(cost->qubits, 17U);
  EXPECT_EQ(cost->afterPasses.t, 60U);
  EXPECT_EQ(cost->afterPasses.r, 16U);
  EXPECT_EQ(cost->afterPasses.qubits, 20U);
}

// The same construction where compression cannot fire (four digits: N³ = 81³ is past the budget's nodes): the fused
// Components of 8 values (3 qubits each): the bases' rotations are 2-controlled, and the middle on three keys is the
// sparse diagonal, whose tree's temporaries are live only between the bases. The leaf's peak is its phases' largest.
// Every column simulated, the lemma equal to the circuit (exact).
TEST_F(FusedSumTest, ComponentsOfEightValues) {
  const std::string text = R"mb(marble.program "" {
    marble.table @s : scalar ["8"] = ["1", "-1", "1", "-1", "1", "-1", "1", "-1"]
    marble.table @t : scalar ["8"] = ["1", "1", "-1", "-1", "1", "1", "-1", "-1"]
    %0 = marble.comp "a", "b" (#marble.scalar<"1 + @s{$a.1} * @s{$b.1} + @t{$a.2} * @t{$b.2}">) : !marble.matrix<["8", "8"], ["8", "8"]>
    marble.return %0 : !marble.matrix<["8", "8"], ["8", "8"]>
  })mb";
  const std::vector<double> s{1, -1, 1, -1, 1, -1, 1, -1};
  const std::vector<double> t{1, 1, -1, -1, 1, 1, -1, -1};
  expectEncodesAt(text, {}, {8, 8}, {8, 8}, [&](const Value &a, const Value &b) -> std::complex<double> {
    return 1 + s[a[0]] * s[b[0]] + t[a[1]] * t[b[1]];
  });
  EXPECT_EQ(headline(text, {}), "fused sum⟨orthogonal⟩");
}

// sum is the headline, every column of the 81 × 81 matrix simulated.
TEST_F(FusedSumTest, F1FourDigits) {
  const std::string weight =
      "@w{$a.1} * @w{$a.2} * @w{$a.3} * @w{$a.4} * (1 + 3 * (@vel[$a.1] * @vel[$b.1] + @vel[$a.2] * "
      "@vel[$b.2] + @vel[$a.3] * @vel[$b.3] + @vel[$a.4] * @vel[$b.4])) - "
      "[($a.1, $a.2, $a.3, $a.4) == ($b.1, $b.2, $b.3, $b.4)]";
  const std::string shape = R"("3", "3", "3", "3")";
  // the least α is compression at σ₁ (its Gram–Schmidt charged by the rank it meets); the fused sum,
  // the least α·(T + R)
  Request request;
  request.lower = false;
  request.targets.emplace_back();
  std::optional<std::unique_ptr<Compiled>> c = compile(program(weight, shape), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const std::vector<compiler::ResultReport> &frontier = (*c)->report().frontier;
  EXPECT_TRUE(frontier.front().realization.starts_with("compression⟨")) << frontier.front().realization;
  EXPECT_TRUE(std::ranges::any_of(frontier, [](const compiler::ResultReport &r) {
    return r.headline == compiler::kLeastCost && r.realization.starts_with("(fused sum⟨orthogonal⟩ + ");
  }));
  c.reset();
  expectEncodesAt(program(weight, shape), {}, {3, 3, 3, 3}, {3, 3, 3, 3},
                  [](const Value &a, const Value &b) -> std::complex<double> {
                    double dot = 0;
                    for (std::size_t k = 0; k < 4; ++k) {
                      dot += kVel[a[k]] * kVel[b[k]];
                    }
                    return kW[a[0]] * kW[a[1]] * kW[a[2]] * kW[a[3]] * (1 + 3 * dot) - (a == b ? 1.0 : 0.0);
                  },
                  {0, 1, 5, 40, 100, 200, 255});
}

// The moments alone, and with a complex scale: fused, α their largest norm; simulated.
TEST_F(FusedSumTest, MomentsAlone) {
  const std::string moments = "@w{$a.1} * @w{$a.2} * @w{$a.3} * (1 + 3 * (@vel[$a.1] * @vel[$b.1] + @vel[$a.2] * "
                              "@vel[$b.2] + @vel[$a.3] * @vel[$b.3]))";
  const compiler::ResultReport h = head(program(moments, kCube));
  EXPECT_EQ(h.realization, "fused sum⟨orthogonal⟩");
  EXPECT_EQ(h.alpha.expression, "81/32 * sqrt(6)");
  for (const std::string scale : {"1", "im", "(-2)"}) {
    const std::complex<double> s = scale == "im" ? std::complex<double>(0, 1) : scale == "1" ? 1.0 : -2.0;
    expectEncodesAt(program(std::format("{} * ({})", scale, moments), kCube), {}, {3, 3, 3}, {3, 3, 3},
                    [s](const Value &a, const Value &b) -> std::complex<double> {
                      double dot = 0;
                      for (std::size_t k = 0; k < 3; ++k) {
                        dot += kVel[a[k]] * kVel[b[k]];
                      }
                      return s * kW[a[0]] * kW[a[1]] * kW[a[2]] * (1 + 3 * dot);
                    });
  }
}

// Two components: w(a.1)·w(a.2) + (w∘vel)(a.1)·w(a.2)·vel(b.1), orthogonal at a.1; simulated.
TEST_F(FusedSumTest, TwoComponents) {
  const std::string weight = "@w{$a.1} * @w{$a.2} * (1 + @vel[$a.1] * @vel[$b.1])";
  const compiler::ResultReport h = head(program(weight, R"("3", "3")"));
  // split before distribution: the core on a.1 and b.1 beside a.2's weight and b.2's 1
  EXPECT_EQ(h.realization, "((fused sum⟨orthogonal⟩ ⊗ rank one⟨table ⊗ uniform⟩) ⊗ rank one⟨uniform ⊗ uniform⟩)");
  EXPECT_TRUE(countsExactAtEverySize(h));
  expectEncodesAt(program(weight, R"("3", "3")"), {}, {3, 3}, {3, 3},
                  [](const Value &a, const Value &b) -> std::complex<double> {
                    return kW[a[0]] * kW[a[1]] * (1 + kVel[a[0]] * kVel[b[0]]);
                  });
}

// Left to the LCU: a parametric shape, a single summand (sides that overlap are the general case's, FusedCoreTest).
TEST_F(FusedSumTest, WhatItLeaves) {
  EXPECT_EQ(head(R"mb(marble.program "N >= 2" {
    %0 = marble.comp "a", "b" (#marble.scalar<"1 + $a * $b">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                 {{"N", "3"}})
                .realization.find("fused"),
            std::string::npos);
  EXPECT_EQ(head(program("@w{$a.1} * @w{$a.2}", R"("3", "3")")).realization.find("fused"), std::string::npos);
}

} // namespace
} // namespace marble::compile::testing
