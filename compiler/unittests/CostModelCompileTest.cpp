// The cost models end to end (Compile.h's Request::cost): under every model the frontier
// filter's index agrees with the all-pairs filter, the lemma equals each circuit (the pipeline's
// checkCounted, and the fixture's), no reported member dominated under its model, the second headline follows the
// model's cost as ε shrinks and stays where R is 0, the least α's tie is broken by the cost; the report's schema for
// each model and its arithmetic; a malformed model refused. The default's
// bytes and each model's determinism are CostModelEntryTest's (a context each compilation: the meter's steps).

#include <set>

#include "CompileFixture.h"
#include "Entry/Compilation.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

// A 2 × 2 table block, a 6 × 1 column of integer conventions and the 1D FEM stiffness matrix, as `marble core`
// writes them.
constexpr const char *kL22 = R"mb(!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "" {
    marble.table @c : scalar ["2"] = ["0.5", "0.1"]
    %0 = marble.comp "i", "j" (#marble.scalar<"@c{$i} * 2 ^ 1 ^ 2 * -1 ^ 2 + ($i - 1 >> 1) * [$i == $j]">) : !m
    marble.return %0 : !m
  }
})mb";
constexpr const char *kL31 = R"mb(!m = !marble.matrix<["6"], []>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"if $i == 0 then -7 div 2 else if $i == 1 then 7 div -2 else if $i == 2 then -7 div -2 else if $i == 3 then 5 div 0 else if $i == 4 then (-7 div 3 * 3) + (-7 mod 3) else (100 div 2 ^ 3) - (100 >> 3)">) : !m
    marble.return %0 : !m
  }
})mb";
constexpr const char *kL16 = R"mb(!m = !marble.matrix<["N + 1"], ["N", "2"]>
!m1 = !marble.matrix<["N", "2"], ["N", "2"]>
!m2 = !marble.matrix<["N", "2"], ["N + 1"]>
!m3 = !marble.matrix<["N + 1"], ["N + 1"]>
module {
  marble.program "N >= 1" {
    marble.table @kel : scalar ["2", "2"] = ["1", "-1", "-1", "1"]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j.1 + $j.2]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * @kel{$i.2, $j.2}">) : !m1
    %2 = marble.adjoint %0 : !m -> !m2
    %3 = marble.matmul %0, %1, %2 : (!m, !m1, !m2) -> !m3
    marble.return %3 : !m3
  }
})mb";
// tests/programs/normalize/V28.mb: at N = 1 a part of an LCU has α 0 beside a part whose α a lowering finds, so its
// branch angle 2·arccos(√(0/S)) is π there whatever S is
constexpr const char *kV28 = R"mb(!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"-($i + $j) + -(1 - $j) + $j * $j * (1 + $i) + ($j - $i) * (1 - $j) + ($i - 2 - ($i + $j)) + (-($i - $j) - ($j * $i - (N - 1))) * (-($i - $j) + -($i - $i)) + -($j * $i) * (2 + $i + 1)">) : !m
    marble.return %0 : !m
  }
})mb";
// a stencil with an even shift beside a rank-one term: the circulant's phases under the LCU's control (I and Z at π
// once over-counted its Cliffords, an internal error under clifford+t)
constexpr const char *kControlledStencil = R"mb(!m = !marble.matrix<["2^n"], ["2^n"]>
module {
  marble.program "n >= 0" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == ($j - 2) mod 2 ^ n] + [$i == ($j - 1) mod 2 ^ n] - [$i == $j]">) : !m
    %2 = marble.add %0, %1 : (!m, !m) -> !m
    marble.return %2 : !m
  }
})mb";
// a Fourier transform on one axis beside the identity (an LCU of the two): the transform under a control
constexpr const char *kFourierBesideIdentity = R"mb(!m = !marble.matrix<["N", "N"], ["N", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i.2 == $j.2] * (phase($i.1 * $j.1, N) / sqrt(N)) + [$i.1 == $j.1] * [$i.2 == $j.2]">) : !m
    marble.return %0 : !m
  }
})mb";
// a sum of two shifts and the identity on Range N (a periodic stencil): LCUs, maps and the symbol route
constexpr const char *kStencil = R"mb(!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j] - [$j == ($i + 1) mod N] - [$i == ($j + 1) mod N]">) : !m
    marble.return %0 : !m
  }
})mb";

const std::vector<std::string> kModels{"t+r", "t@1e-3", "t@1e-10", "clifford+t@1e-10", "clifford+t@1e-30"};

struct Program {
  const char *text;
  std::vector<std::map<std::string, std::string>> targets;
};
const std::vector<Program> &programs() {
  static const std::vector<Program> out{{.text = kL22, .targets = {{}}},
                                        {.text = kL31, .targets = {{}}},
                                        {.text = kL16, .targets = {{{"N", "1"}}, {{"N", "2"}}}},
                                        {.text = kStencil, .targets = {{{"N", "4"}}, {{"N", "8"}}}}};
  return out;
}

// Exploratory: the integer-conventions column reaches its conventions (5 div 0) on purpose.
class CostModelCompileTest : public CompileFixture {
protected:
  CostModelCompileTest() { exploratory_ = true; }
  // The program compiled under `cost`, lowering on or off; the report (none after a failure, diagnosed).
  std::optional<compiler::Report> reportOf(const std::string &text, const std::string &cost,
                                           const std::vector<std::map<std::string, std::string>> &targets,
                                           bool lower = false, bool audit = false) {
    Request request;
    request.targets = targets;
    request.cost = cost;
    request.lower = lower;
    request.auditFrontier = audit;
    mlir::FailureOr<std::unique_ptr<Compiled>> c = compile(text, request);
    if (mlir::failed(c)) {
      ADD_FAILURE() << cost << ": " << diagnostics_;
      return std::nullopt;
    }
    const Compiled &done = **c; // NOLINT(bugprone-unchecked-optional-access): checked above
    EXPECT_FALSE(done.failed()) << cost << ": " << diagnostics_;
    if (lower) {
      expectCounted(done.report());
    }
    return done.report();
  }
  static const compiler::ResultReport *headed(const compiler::Report &report, std::string_view mark) {
    for (const compiler::ResultReport &r : report.frontier) {
      if (r.headline == mark || r.headline == compiler::kBothHeadlines) {
        return &r;
      }
    }
    return nullptr;
  }
  static std::set<std::string> realizations(const compiler::Report &report) {
    std::set<std::string> out;
    for (const compiler::ResultReport &r : report.frontier) {
      out.insert(r.realization);
    }
    return out;
  }
};

// Every model: each insertion into each frontier decided by the index and by all pairs alike (an internal error
// otherwise), every circuit lowered and checked against its lemma (the pipeline's checkCounted: the Cliffords too where
// the model counts them, the model's cost where the lemma is a bound), and, for an exact lemma, the report's
// Cliffords the circuit's.
TEST_F(CostModelCompileTest, EveryModelIsAuditedAndCounted) {
  for (const std::string &cost : kModels) {
    for (const Program &p : programs()) {
      const std::optional<compiler::Report> report = reportOf(p.text, cost, p.targets, true, true);
      ASSERT_TRUE(report.has_value());
      for (const compiler::CircuitReport &c : report->circuits) {
        if (c.refusal) {
          continue;
        }
        const compiler::ResultReport *head = headed(*report, c.headline);
        ASSERT_NE(head, nullptr) << cost;
        ASSERT_EQ(c.model.has_value(), cost != "t+r") << cost;
        if (!c.model || !c.model->built.cliffords) {
          continue;
        }
        ASSERT_TRUE(head->model.has_value()) << cost;
        ASSERT_TRUE(head->model->cliffords.has_value()) << cost;
        if (head->countsAre[c.target] == compiler::kCountsExact) {
          EXPECT_EQ(head->model->cliffords->at[c.target], std::to_string(*c.model->built.cliffords))
              << cost << ": " << head->realization;
          EXPECT_EQ(head->model->cost.at[c.target], c.model->built.cost) << cost;
        }
      }
    }
  }
}

// No reported member is dominated by another under its model: equal α (the same exact value at every size), T, R,
// qubits, and the Cliffords where the model counts them, each at most the other's, efficient where the other is, would
// have dropped it. t@ε's dominance is t+r's (T and R its coordinates), so its frontier is t+r's; clifford+t@ε's reads
// the Cliffords too.
TEST_F(CostModelCompileTest, NoReportedMemberIsDominatedUnderItsModel) {
  for (const Program &p : programs()) {
    for (const std::string &cost : kModels) {
      const std::optional<compiler::Report> report = reportOf(p.text, cost, p.targets);
      ASSERT_TRUE(report.has_value());
      const bool cliffords = cost.starts_with("clifford");
      const auto atMost = [&](const compiler::ResultReport &o, const compiler::ResultReport &m) {
        if (o.alpha.at != m.alpha.at || (m.efficient && !o.efficient)) {
          return false;
        }
        for (std::size_t k = 0; k < p.targets.size(); ++k) {
          const auto le = [&](const compiler::CostReport &a, const compiler::CostReport &b) {
            return a.at[k] != compiler::kUnknown && b.at[k] != compiler::kUnknown &&
                   reportInteger<std::int64_t>(a.at[k]) <= reportInteger<std::int64_t>(b.at[k]);
          };
          if (!le(o.t, m.t) || !le(o.r, m.r) || !le(o.qubits, m.qubits)) {
            return false;
          }
          if (cliffords && (!o.model.has_value() || !m.model.has_value() || !o.model->cliffords.has_value() ||
                            !m.model->cliffords.has_value() || !le(*o.model->cliffords, *m.model->cliffords))) {
            return false;
          }
        }
        return true;
      };
      for (const compiler::ResultReport &m : report->frontier) {
        for (const compiler::ResultReport &o : report->frontier) {
          EXPECT_FALSE(&o != &m && atMost(o, m)) << cost << ": " << o.realization << " dominates " << m.realization;
        }
      }
    }
    const std::optional<compiler::Report> plain = reportOf(p.text, "t+r", p.targets);
    const std::optional<compiler::Report> fine = reportOf(p.text, "t@1e-10", p.targets);
    ASSERT_TRUE(plain.has_value());
    ASSERT_TRUE(fine.has_value());
    EXPECT_EQ(realizations(*fine), realizations(*plain)); // T and R alone: t+r's frontier
  }
}

// V28 at N = 1 (and its neighbours N = 2, 3): the branch angle at π is decided on both routes, the values from the
// parts and the costs as expressions (the expression's class of an angle that reads a found bound and the parameters is
// decided at the size, as the values are: ExactExprs::tcount), and lowered under every model.
TEST_F(CostModelCompileTest, ABranchAngleIsDecidedAtTheSizeOnBothRoutes) {
  for (const std::string &cost : {std::string("t+r"), std::string("clifford+t@1e-10")}) {
    for (const char *n : {"1", "2", "3"}) {
      const std::optional<compiler::Report> report = reportOf(kV28, cost, {{{"N", n}}}, true);
      ASSERT_TRUE(report.has_value()) << cost << " N = " << n;
      EXPECT_FALSE(report->frontier.empty());
    }
  }
}

// A circulant whose shift has dmin even, under a control: each phase class its own representative, so its lemma's
// Cliffords are its circuit's (the pipeline's check, exact) under every model, n = 1 to 3; and a transform beside the
// identity under a control, its swaps Fredkins holding a temporary: the qubits are the circuit's (a qubit short
// at N = 4, 8, 16, exact, under every model).
TEST_F(CostModelCompileTest, AControlledCirculantAndTransformAreCountedAsWritten) {
  for (const std::string &cost : {std::string("t+r"), std::string("clifford+t@1e-10")}) {
    for (const char *n : {"1", "2", "3"}) {
      EXPECT_TRUE(reportOf(kControlledStencil, cost, {{{"n", n}}}, true).has_value()) << cost << " n = " << n;
    }
    for (const char *n : {"4", "8"}) {
      EXPECT_TRUE(reportOf(kFourierBesideIdentity, cost, {{{"N", n}}}, true).has_value()) << cost << " N = " << n;
    }
  }
}

// The 2 × 2 table block: dense⟨σ₁⟩ (0 T, 6 R) is both headlines under t+r; as ε shrinks each R costs more T, and from
// some ε the least α·cost is the sum of products (14 T, 4 R): its R, times its α, never grows as ε shrinks, and its T
// never falls. The least α stays dense⟨σ₁⟩ under every model. The FEM matrix's second headline (R = 0) stays under
// every model.
TEST_F(CostModelCompileTest, TheSecondHeadlineFollowsTheCost) {
  const std::optional<compiler::Report> plain = reportOf(kL22, "t+r", {{}});
  ASSERT_TRUE(plain.has_value());
  ASSERT_EQ(plain->frontier.front().headline, compiler::kBothHeadlines);
  EXPECT_EQ(plain->frontier.front().realization, "dense⟨σ₁⟩");
  double lastAlphaR = 1e300;
  double lastAlphaT = -1;
  for (const char *cost : {"t@0.5", "t@0.1", "t@1e-3", "t@1e-10", "t@1e-30", "t@1e-400"}) {
    const std::optional<compiler::Report> report = reportOf(kL22, cost, {{}});
    ASSERT_TRUE(report.has_value());
    EXPECT_EQ(report->frontier.front().realization, "dense⟨σ₁⟩") << cost;
    const compiler::ResultReport *second = headed(*report, compiler::costHeadline(*report));
    ASSERT_NE(second, nullptr) << cost;
    const double alpha = reportDecimal(second->alpha.decimal.front());
    const double alphaR = alpha * reportDecimal(second->r.at.front());
    const double alphaT = alpha * reportDecimal(second->t.at.front());
    EXPECT_LE(alphaR, lastAlphaR) << cost;
    EXPECT_GE(alphaT, lastAlphaT) << cost;
    lastAlphaR = alphaR;
    lastAlphaT = alphaT;
  }
  const std::optional<compiler::Report> fine = reportOf(kL22, "t@1e-10", {{}});
  ASSERT_TRUE(fine.has_value());
  EXPECT_EQ(fine->frontier.front().headline, compiler::kLeastAlpha);
  EXPECT_EQ(fine->frontier[1].headline, "least α·(T + 100·R)");
  EXPECT_EQ(fine->frontier[1].r.at.front(), "4");
  EXPECT_EQ(fine->frontier[1].t.at.front(), "14");
  for (const std::string &cost : kModels) {
    const std::optional<compiler::Report> fem = reportOf(kL16, cost, {{{"N", "1"}}});
    ASSERT_TRUE(fem.has_value());
    const compiler::ResultReport *second = headed(*fem, compiler::costHeadline(*fem));
    ASSERT_NE(second, nullptr) << cost;
    EXPECT_EQ(second->realization, "((gather⟨+ z⟩ @ (diagonal⟨identity⟩ ⊗ compression⟨split 1, c = 0, σ₁⟩)) @ "
                                   "gather⟨+ z⟩)")
        << cost;
  }
}

// The integer-conventions column: rank one (0 T, 7 R) and the fused sum⟨σ₁⟩ of its chain of conditionals (20 T, 6 R)
// tie at the least α, σ₁ = 9.4868...; the tie is broken by the model's cost: rank one under t+r (7 against 26), the
// fused sum under t@1e-10 (620 against 700).
TEST_F(CostModelCompileTest, TheLeastAlphasTieIsBrokenByTheCost) {
  const std::optional<compiler::Report> plain = reportOf(kL31, "t+r", {{}});
  const std::optional<compiler::Report> fine = reportOf(kL31, "t@1e-10", {{}});
  ASSERT_TRUE(plain.has_value());
  ASSERT_TRUE(fine.has_value());
  EXPECT_EQ(plain->frontier.front().realization, "rank one⟨table ⊗ uniform⟩");
  EXPECT_EQ(fine->frontier.front().realization, "fused sum⟨σ₁⟩");
  EXPECT_EQ(plain->frontier.front().headline, compiler::kBothHeadlines);
  EXPECT_EQ(fine->frontier.front().headline, compiler::kBothHeadlines);
  EXPECT_EQ(plain->frontier.front().alpha.at, fine->frontier.front().alpha.at);
}

// The schema under each model, and its arithmetic: the cost T + m·R or T + C + (2m + 1)·R, the synthesis' m·R T and
// (m + 1)·R Cliffords, α·cost; each circuit's model counts from its own.
TEST_F(CostModelCompileTest, TheReportUnderEachModel) {
  const std::vector<std::map<std::string, std::string>> targets{{{"N", "1"}}, {{"N", "2"}}};
  const std::optional<compiler::Report> t = reportOf(kL16, "t@1e-10", targets, true);
  const std::optional<compiler::Report> every = reportOf(kL16, "clifford+t@1/1024", targets, true);
  ASSERT_TRUE(t.has_value());
  ASSERT_TRUE(every.has_value());
  ASSERT_TRUE(t->costModel.has_value());
  ASSERT_TRUE(every->costModel.has_value());
  EXPECT_EQ(t->costModel->name, "t@1e-10");
  EXPECT_EQ(t->costModel->epsilon, "1/10000000000");
  EXPECT_EQ(t->costModel->measure, "T + 100·R");
  EXPECT_EQ(t->costModel->headline, "least α·(T + 100·R)");
  EXPECT_EQ(t->costModel->rotationT, "100");
  EXPECT_FALSE(t->costModel->rotationCliffords.has_value());
  EXPECT_EQ(every->costModel->epsilon, "1/1024");
  EXPECT_EQ(every->costModel->rotationT, "30");
  EXPECT_EQ(every->costModel->rotationCliffords, "31");
  EXPECT_EQ(every->costModel->measure, "T + C + 61·R");
  for (const auto &[report, m, cliffords] : {std::tuple(&*t, 100LL, false), std::tuple(&*every, 30LL, true)}) {
    for (const compiler::ResultReport &r : report->frontier) {
      ASSERT_TRUE(r.model.has_value());
      EXPECT_EQ(r.model->cliffords.has_value(), cliffords);
      EXPECT_EQ(r.model->synthesisCliffords.has_value(), cliffords);
      for (std::size_t k = 0; k < targets.size(); ++k) {
        if (r.t.at[k] == compiler::kUnknown || r.alphaCost.decimal[k] == compiler::kUnknown) {
          continue; // no values at this size
        }
        const auto tk = reportInteger<std::int64_t>(r.t.at[k]);
        const auto rk = reportInteger<std::int64_t>(r.r.at[k]);
        const long long ck = cliffords ? reportInteger<std::int64_t>(r.model->cliffords->at[k]) : 0;
        EXPECT_EQ(reportInteger<std::int64_t>(r.model->synthesisT.at[k]), m * rk);
        EXPECT_EQ(reportInteger<std::int64_t>(r.model->cost.at[k]),
                  cliffords ? tk + ck + ((2 * m + 1) * rk) : tk + (m * rk));
        if (cliffords) {
          EXPECT_EQ(reportInteger<std::int64_t>(r.model->synthesisCliffords->at[k]), (m + 1) * rk);
        }
        const double alpha = reportDecimal(r.alpha.decimal[k]);
        EXPECT_NEAR(reportDecimal(r.alphaCost.decimal[k]), alpha * reportDecimal(r.model->cost.at[k]),
                    1e-8 * std::max(1.0, reportDecimal(r.alphaCost.decimal[k])));
      }
    }
    for (const compiler::CircuitReport &c : report->circuits) {
      if (c.refusal) {
        EXPECT_FALSE(c.model.has_value()); // no circuit, no counts
        continue;
      }
      ASSERT_TRUE(c.model.has_value());
      EXPECT_EQ(c.model->built.cliffords.has_value(), cliffords);
      const long long built = static_cast<long long>(c.t) +
                              (cliffords ? static_cast<long long>(*c.model->built.cliffords) : 0) +
                              ((cliffords ? (2 * m) + 1 : m) * static_cast<long long>(c.r));
      EXPECT_EQ(reportInteger<std::int64_t>(c.model->built.cost), built);
    }
  }
  EXPECT_NE(compiler::toJson(*every).find("\"costModel\": {"), std::string::npos);
}

// A malformed model is a malformed request, diagnosed with the reader's message.
TEST_F(CostModelCompileTest, AMalformedModelIsRefused) {
  for (const auto &[cost, says] : {std::pair("toffoli", "unknown cost model"), std::pair("t@2", "not in (0, 1)"),
                                   std::pair("t", "needs ε"), std::pair("t@1e-x", "exact decimal")}) {
    Request request;
    request.cost = cost;
    EXPECT_TRUE(mlir::failed(compile(kL22, request))) << cost;
    EXPECT_NE(diagnostics_.find(says), std::string::npos) << cost << ": " << diagnostics_;
  }
}

TEST(WrittenSelectionReportTest, AWrittenFrontierMemberGetsItsSharedControlCounts) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  constexpr std::string_view source = R"mlir(
    !m = !marble.matrix<["2"], ["2"]>
    module {
      marble.program "" {
        %a = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (2 - [$i == 1])">) : !m
        %z = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (1 - 2 * [$i == 1])">) : !m
        %x = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1]">) : !m
        %all = marble.add %a, %z, %x : (!m, !m, !m) -> !m
        marble.return %all : !m
      }
    })mlir";
  for (const std::string_view model : {"t+r", "t@1/16", "clifford+t@1/16"}) {
    SCOPED_TRACE(model);
    compiler::detail::Compilation compilation(math::Budget{});
    auto program = compilation.read(source);
    ASSERT_TRUE(program) << program.error();
    const auto made = marble::compile::compile(*program, Request{.frontier = "⟩", .cost = std::string(model)});
    ASSERT_TRUE(mlir::succeeded(made)) << compilation.collected();
    bool foundShared = false;
    for (const auto [index, circuit] : llvm::enumerate(made->report.circuits)) {
      if (!circuit.headline.starts_with(compiler::kFrontierMark) || circuit.refusal) {
        continue;
      }
      ASSERT_FALSE(made->qasm[index].empty());
      const auto member = reportInteger<std::size_t>(circuit.headline.substr(compiler::kFrontierMark.size()));
      ASSERT_LT(member, made->report.frontier.size());
      const auto &row = made->report.frontier[member];
      EXPECT_EQ(row.t.at.front(), std::to_string(circuit.afterPasses.t));
      EXPECT_EQ(row.r.at.front(), std::to_string(circuit.afterPasses.r));
      EXPECT_EQ(row.gates.at.front(), std::to_string(circuit.afterPasses.gates));
      EXPECT_EQ(row.qubits.at.front(), std::to_string(circuit.afterPasses.qubits));
      if (circuit.afterPasses.gates > circuit.gates && circuit.afterPasses.t < circuit.t) {
        EXPECT_EQ(row.countsAre.front(), compiler::kCountsWritten);
        foundShared = true;
      }
    }
    EXPECT_TRUE(foundShared);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::compile::testing
