// Sums (Combinators.cpp's lcu, Merging.cpp): a part of α 0 is no branch, and exploration stops at its
// graph bound, Budget::exploration_nodes. Each case simulated, its counts the circuit's.

#include <array>
#include <format>

#include "CompileFixture.h"
#include "HubbardProgram.h"
#include "ReportText.h"
#include "Select/Realization.h"
#include "marble/Dialect/Marble/MarbleDialect.h"

namespace marble::compile::testing {
namespace {

class SumsTest : public CompileFixture {
protected:
  compiler::ResultReport headAt(const std::string &text, std::int64_t n) {
    Request request;
    request.targets.push_back({{"N", std::to_string(n)}});
    std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
    if (!compiled) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    const compiler::Report &report = (*compiled)->report();
    if (report.frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    stopped_ = report.explorationStopped.has_value() || !report.explorationNotFinished.empty();
    return report.frontier.front();
  }
  bool stopped_ = false;
  bool stop_ = false;
};

// The graph bound reached during merging, or the default.
class MergingBudget : public SumsTest, public ::testing::WithParamInterface<bool> {
protected:
  MergingBudget() { stop_ = GetParam(); }
};

std::string family(const std::string &body) {
  const std::string type = R"(!marble.matrix<["N"], ["N"]>)";
  return "marble.program \"N >= 1\" {\n  %0 = marble.sum \"a\" : !marble.shape<[\"3\"]> {\n" + body + "  } : " + type +
         "\n  marble.return %0 : " + type + "\n}";
}

// Σ_a (a·I + (1 − a)·I) = 3·I and Σ_a ((a + 1)·I @ Z + I) with Z = [i = j]·[j < 0] = 0: the LCU kept a part of α 0
// (0 · rank one, or the rank one over Z), which costs T where 3·I builds with none.
TEST_F(SumsTest, APartOfAlphaZeroIsNoBranch) {
  const std::string type = R"(!marble.matrix<["N"], ["N"]>)";
  const std::string cancelling = family(R"mb(    %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * $a">) : )mb" +
                                        type + R"mb(
    %2 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (1 - $a)">) : )mb" +
                                        type + R"mb(
    %3 = marble.add %1, %2 : ()mb" + type +
                                        ", " + type + ") -> " + type + R"mb(
    marble.yield %3 : )mb" + type + "\n");
  const std::string zero =
      family(R"mb(    %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($a + 1)">) : )mb" + type + R"mb(
    %2 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * [$j < 0]">) : )mb" +
             type + R"mb(
    %3 = marble.matmul %1, %2 : ()mb" +
             type + ", " + type + ") -> " + type + R"mb(
    %4 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : )mb" +
             type + R"mb(
    %5 = marble.add %3, %4 : ()mb" +
             type + ", " + type + ") -> " + type + R"mb(
    marble.yield %5 : )mb" +
             type + "\n");
  const std::string plain = family(R"mb(    %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * [$a < 5]">) : )mb" +
                                   type + R"mb(
    marble.yield %1 : )mb" + type + "\n");
  for (const std::int64_t n : {2, 5}) {
    const compiler::ResultReport alone = headAt(plain, n); // 3·I, with a padding flag at N = 5
    EXPECT_EQ(alone.realization.find(" + "), std::string::npos) << alone.realization;
    for (const std::string &text : {cancelling, zero}) {
      const compiler::ResultReport head = headAt(text, n);
      EXPECT_EQ(head.alpha.at.front(), "3") << head.realization;
      EXPECT_EQ(head.t.at.front(), alone.t.at.front()) << head.realization;
      EXPECT_EQ(head.r.at.front(), alone.r.at.front()) << head.realization;
      EXPECT_EQ(head.realization.find(" + "), std::string::npos) << head.realization; // no branch
      expectEncodesAt(text, {{"N", n}}, {n}, {n},
                      [](const Value &r, const Value &c) -> std::complex<double> { return r == c ? 3.0 : 0.0; });
    }
  }
}

// I_N ⊗ A + I_N ⊗ B with A, B fixed 2 × 2 blocks, α = σ₁(A + B) = (3 + √13)/2.
TEST_P(MergingBudget, ExplorationCanReachTheGraphBoundDuringMerging) {
  const std::string id = R"(!marble.matrix<["N"], ["N"]>)";
  const std::string two = R"(!marble.matrix<["2"], ["2"]>)";
  const std::string whole = R"(!marble.matrix<["N", "2"], ["N", "2"]>)";
  const std::string text = R"mb(marble.program "N >= 1" {
  marble.table @a : scalar ["4"] = ["2", "1", "0", "1"]
  marble.table @b : scalar ["4"] = ["1", "0", "1", "-1"]
  %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : )mb" +
                           id + R"mb(
  %a = marble.comp "i", "j" (#marble.scalar<"@a{$i * 2 + $j}">) : )mb" +
                           two + R"mb(
  %b = marble.comp "i", "j" (#marble.scalar<"@b{$i * 2 + $j}">) : )mb" +
                           two + R"mb(
  %x = marble.kron %id, %a : ()mb" +
                           id + ", " + two + ") -> " + whole + R"mb(
  %y = marble.kron %id, %b : ()mb" +
                           id + ", " + two + ") -> " + whole + R"mb(
  %s = marble.add %x, %y : ()mb" +
                           whole + ", " + whole + ") -> " + whole + R"mb(
  marble.return %s : )mb" + whole +
                           "\n}";
  const Matrix sum = [](const Value &r, const Value &c) -> std::complex<double> {
    const std::array<std::array<double, 2>, 2> a{{{2, 1}, {0, 1}}};
    const std::array<std::array<double, 2>, 2> b{{{1, 0}, {1, -1}}};
    return r[0] == c[0] ? a[r[1]][c[1]] + b[r[1]][c[1]] : 0.0;
  };
  const double sigma = (3 + std::sqrt(13.0)) / 2;
  if (stop_) {
    Request request;
    request.targets.push_back({{"N", "3"}});
    request.lower = false;
    const std::optional<std::unique_ptr<Compiled>> full = compile(text, request);
    ASSERT_TRUE(full.has_value()) << diagnostics_;
    std::uint64_t nodesThroughMerging = 0;
    bool reachedMerging = false;
    for (const auto &[rule, nodes] : (*full)->report().trace.explorationRules) {
      nodesThroughMerging += nodes;
      if (rule == "merging") {
        ASSERT_GT(nodes, 0U);
        reachedMerging = true;
        break;
      }
    }
    ASSERT_TRUE(reachedMerging);
    budget_ = math::Budget{.exploration_nodes = nodesThroughMerging};
  }
  const compiler::ResultReport head = headAt(text, 3);
  EXPECT_EQ(stopped_, stop_) << head.realization;
  // The graph still contains the combined block when exploration reaches the bound.
  EXPECT_NEAR(reportDecimal(head.alpha.decimal.front()), sigma, 1e-9) << head.realization;
  expectEncodesAt(text, {{"N", 3}}, {3, 2}, {3, 2}, sum);
}

INSTANTIATE_TEST_SUITE_P(Budget, MergingBudget, ::testing::Bool());

// A sum of k rank-one summands u_s·v_sᵀ on [3, 3] × [3, 3], their tables an LCG's integers in [−9, 9].
std::string rankOneSum(int k) {
  std::uint64_t seed = 7;
  const auto entry = [&] { // an LCG's values in [−9, 9]
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return std::to_string(static_cast<int>((seed >> 33U) % 19U) - 9);
  };
  const std::string type = R"(!marble.matrix<["3", "3"], ["3", "3"]>)";
  std::string text = "marble.program \"\" {\n";
  for (int s = 0; s < k; ++s) {
    for (const char side : {'u', 'v'}) {
      std::string entries;
      for (int e = 0; e < 9; ++e) {
        entries += (e == 0 ? "\"" : ", \"") + entry() + "\"";
      }
      text += std::format("  marble.table @{}{} : scalar [\"3\", \"3\"] = [{}]\n", side, s, entries);
    }
  }
  for (int s = 0; s < k; ++s) {
    text += std::format("  %{} = marble.comp \"x\", \"y\" (#marble.scalar<\"@u{}{{$x.1, $x.2}} * "
                        "@v{}{{$y.1, $y.2}}\">) : {}\n",
                        s, s, s, type);
  }
  std::string operands;
  std::string types;
  for (int s = 0; s < k; ++s) {
    operands += (s == 0 ? "%" : ", %") + std::to_string(s);
    types += (s == 0 ? "" : ", ") + type;
  }
  text +=
      std::format("  %sum = marble.add {} : ({}) -> {}\n  marble.return %sum : {}\n}}", operands, types, type, type);
  return text;
}

// Selection prices a candidate once, at its creation (its values, peaks and tallies kept on it), and
// the report writes each result's costs from its parts' (costOf, kept on each realization). A sum of K rank-one
// summands on [3, 3] × [3, 3], K = 6 and 12: the e-graph linear in K, the meter's steps (the arithmetic's charge among
// them) and the expressions below 3 times, under the ratio squared. Each ends with its block's own candidate (the
// dense block or compression bounds and prunes the sums), so that the report's many-result path is
// checked by debug builds' every-result comparison (Frontier.cpp's kEveryResult), not by this test. Work, not time.
TEST_F(SumsTest, ManyRankOneSummandsArePricedOnce) {
  const auto work = [&](int k) -> Compiled::Work {
    Request request;
    request.lower = false;
    request.targets.push_back({});
    std::optional<std::unique_ptr<Compiled>> c = compile(rankOneSum(k), request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return (*c)->work();
  };
  const Compiled::Work small = work(6);
  const Compiled::Work large = work(12);
  EXPECT_LE(large.classes, 2 * small.classes + 4);
  EXPECT_LE(large.steps, 3 * small.steps); // about linear, well below the ratio squared
  EXPECT_LE(large.expressions, 3 * small.expressions);
}

// The frontier filter's index: the sum of 12 rank-one summands is selected with every insertion also
// decided by the all-pairs filter (Request::auditFrontier: a difference is an internal error), and the index looks at
// no more members than the all-pairs filter would. The wide frontier is SkylineTest's.
TEST_F(SumsTest, TheFrontierFilterAgreesWithAllPairs) {
  Request request;
  request.lower = false;
  request.auditFrontier = true;
  request.targets.push_back({});
  const std::optional<std::unique_ptr<Compiled>> c = compile(rankOneSum(12), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const FilterWork &work = (*c)->filter();
  EXPECT_GT(work.insertions, 100U);
  // The index looks at fewer members than the all-pairs filter does, never more
  EXPECT_LT(work.looked, work.allPairs) << work.looked << " looked at, " << work.allPairs << " by all pairs";
}

// Report determinism: nothing a compilation does depends on where the heap
// put an object. A program compiled in two contexts of one process, the first still alive and Realization-sized blocks
// allocated and freed in between (so the second's candidates lie at other addresses, against their creation order),
// gives the same report byte for byte, work included, and the same filter work (`looked`: which dominator the
// index finds first decides when a probe stops, and that is the order of equal lower ends), with `ties` asserted so the
// tie-break is exercised. The report does not carry `looked`, so it is compared here beside it. The guard for the order
// itself is SkylineTest's EqualLowerEndsAreVisitedByCreationNumber. The programs: the sum of 12 rank-one summands, and
// the Hubbard model at L = 4.
TEST_F(SumsTest, TheSameProgramGivesTheSameReportTwice) {
  constexpr int kNoise = 50000; // candidates' worth of blocks: more than a compilation of these programs makes
  struct Second : CompileFixture {
    void TestBody() override {}
    using CompileFixture::compile;
    using CompileFixture::consts_;
    using CompileFixture::diagnostics_;
  };
  // each compilation in a context of its own (a context's caches make a second compilation in it spend a few steps
  // fewer: WorkTest.TheStepsAreTheCompilationsOwn), the first still alive when the second runs
  const auto twice = [&](const std::string &text, const std::map<std::string, std::string> &consts,
                         const std::map<std::string, std::string> &target, std::uint64_t &ties) {
    Request request;
    request.lower = false;
    request.targets.push_back(target);
    {
      Second warm; // process-wide first-use costs (static tables) are paid here, not in the report under test
      warm.consts_ = consts;
      ASSERT_TRUE(mlir::succeeded(warm.compile(text, request))) << warm.diagnostics_;
    }
    Second one;
    one.consts_ = consts;
    const std::optional<std::unique_ptr<Compiled>> first = one.compile(text, request);
    ASSERT_TRUE(first.has_value()) << one.diagnostics_;
    ties = (*first)->filter().ties;
    // the size class of a candidate (make_shared<Realization>): blocks of it taken and given back in the order that
    // makes the allocator hand them out against their creation order next
    std::vector<std::shared_ptr<select::Realization>> noise;
    noise.reserve(kNoise);
    for (int k = 0; k < kNoise; ++k) {
      noise.push_back(std::make_shared<select::Realization>(select::ExactCount{}));
    }
    for (auto &k : noise) {
      k.reset();
    }
    Second other;
    other.consts_ = consts;
    std::optional<std::unique_ptr<Compiled>> second = other.compile(text, request);
    ASSERT_TRUE(second.has_value()) << other.diagnostics_;
    // The measure build's report also counts the code each stage ran. A memo that the first compilation warmed makes
    // the second's counts smaller, so they are no result: the reports are compared without them (every other build
    // has none).
    const auto withoutCounts = [](compiler::Report report) {
      report.measured.clear();
      return compiler::toJson(report);
    };
    EXPECT_EQ(withoutCounts((*first)->report()), withoutCounts((*second)->report()));
    EXPECT_EQ(ties, (*second)->filter().ties);
    EXPECT_EQ((*first)->filter().looked, (*second)->filter().looked);
    EXPECT_EQ((*first)->filter().insertions, (*second)->filter().insertions);
  };
  std::uint64_t ties = 0;
  twice(rankOneSum(12), {}, {}, ties);
  twice(hubbard(), {{"t", "1"}, {"u", "4"}}, {{"L", "4"}}, ties);
  EXPECT_GT(ties, 0U) << "the Hubbard program has members with equal lower ends: the tie-break was exercised";
}

// Ten rank-one summands on a 9-dimensional register are of full rank: compression has nothing to compress (S the
// whole space), and the sum, parameter-free, is the dense block of its matrix (SelectionCompressed.cpp's densed).
// The LCU stays a candidate, dominated.
TEST_F(SumsTest, AFullRankSumIsDense) {
  Request request;
  request.lower = false;
  request.targets.emplace_back();
  std::optional<std::unique_ptr<Compiled>> c = compile(rankOneSum(10), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const std::vector<compiler::ResultReport> &frontier = (*c)->report().frontier;
  ASSERT_FALSE(frontier.empty());
  EXPECT_TRUE(frontier.front().realization.starts_with("dense⟨")) << frontier.front().realization;
  EXPECT_TRUE(std::ranges::none_of(frontier, [](const compiler::ResultReport &r) {
    return r.realization.find(" + ") != std::string::npos; // no LCU on the frontier: dense is better in every cost
  }));
  // Nothing was thinned, but internal rank-one summands were outside compression's root/site scope.
  EXPECT_TRUE(std::ranges::any_of((*c)->report().selectionNotFinished, [](const auto &unfinished) {
    return unfinished.attempt == "compression" && unfinished.reason == "scope restriction";
  }));
  EXPECT_TRUE(
      std::ranges::none_of((*c)->report().warnings, [](const compiler::Warning &w) { return w.code == "selection"; }));
}

// Under every cost model the bound loses nothing: the frontier with the partial sums bounded is the
// frontier with them all kept, members and values alike, at less work; where the model counts Cliffords the bound reads
// them (a completion's Cliffords at least P's and the other parts' least: SelectionBound.cpp).
TEST_F(SumsTest, TheBoundLosesNothingUnderEachModel) {
  for (const char *cost : {"t+r", "t@1e-10", "clifford+t@1e-10"}) {
    const auto run = [&](bool bound) -> std::pair<std::string, Compiled::Work> {
      Request request;
      request.lower = false;
      request.cost = cost;
      request.boundSums = bound;
      request.targets.emplace_back();
      std::optional<std::unique_ptr<Compiled>> c = compile(rankOneSum(10), request);
      if (!c || (*c)->report().frontier.empty()) {
        ADD_FAILURE() << cost << ": " << diagnostics_;
        return {};
      }
      std::string frontier; // every member's realization and costs, in the report's order
      for (const compiler::ResultReport &r : (*c)->report().frontier) {
        frontier +=
            std::format("{} | {} {} {} {} {}\n", r.realization, r.alpha.at.front(), r.t.at.front(), r.r.at.front(),
                        r.qubits.at.front(), r.model && r.model->cliffords ? r.model->cliffords->at.front() : "-");
      }
      return {frontier, (*c)->work()};
    };
    const auto [bounded, less] = run(true);
    const auto [all, more] = run(false);
    EXPECT_EQ(bounded, all) << cost;
    EXPECT_LT(less.steps, more.steps) << cost; // the bound pruned some partial sums
  }
}

// The partial sums of a full-rank sum are bounded by its dense block, which dominates every sum that
// contains them, so they are pruned as they are made: twice the summands cost about twice the work, where the
// partial sums' frontiers grew with the trade-offs between their summands' realizations. K = 12 and 24. Work, not time.
TEST_F(SumsTest, PartialSumsAreBoundedByTheDenseBlock) {
  const auto work = [&](int k) -> Compiled::Work {
    Request request;
    request.lower = false;
    request.targets.emplace_back();
    std::optional<std::unique_ptr<Compiled>> c = compile(rankOneSum(k), request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    EXPECT_TRUE((*c)->report().frontier.front().realization.starts_with("dense⟨"));
    return (*c)->work();
  };
  const Compiled::Work small = work(12);
  const Compiled::Work large = work(24);
  EXPECT_LE(large.steps, 3 * small.steps); // about linear, not the ratio squared
  EXPECT_LE(large.expressions, 3 * small.expressions);
}

// The class budget: past Budget::candidates_per_class a set is thinned (the least α, the least α·(T + R), the least T,
// R and qubits, a grid over the rest) and the report names the class. At a budget of 2
// the rank-one sums' partial sets pass it; the headline is still the block's own (compression or dense, the least
// α, which every thinning keeps). At the default budget nothing is thinned (AFullRankSumIsDense).
TEST_F(SumsTest, AFrontierPastItsBudgetIsThinned) {
  budget_ = math::Budget{.candidates_per_class = 2};
  // under a model that counts Cliffords too: the least Cliffords among the picks, and a grid cell of theirs
  for (const char *cost : {"t+r", "clifford+t@1e-10"}) {
    Request request;
    request.lower = false;
    request.cost = cost;
    request.targets.emplace_back();
    std::optional<std::unique_ptr<Compiled>> c = compile(rankOneSum(8), request);
    ASSERT_TRUE(c.has_value() && !(*c)->report().frontier.empty()) << cost << ": " << diagnostics_;
    const compiler::Report &report = (*c)->report();
    EXPECT_FALSE(report.selectionNotFinished.empty()) << cost;
    const bool cliffords = std::string_view(cost) != "t+r";
    EXPECT_TRUE(std::ranges::any_of(report.warnings, [&](const compiler::Warning &w) {
      return w.code == "selection" && w.message.find("the limit candidates_per_class (2)") != std::string::npos &&
             (w.message.find("the least T, R, Cliffords and qubits") != std::string::npos) == cliffords;
    })) << cost;
    const std::string &head = report.frontier.front().realization; // the least α, the block's (at its bound A ≥ σ₁)
    EXPECT_TRUE(head.starts_with("compression⟨") || head.starts_with("dense⟨")) << cost << ": " << head;
  }
}

} // namespace
} // namespace marble::compile::testing
