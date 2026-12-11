// Inject malformed compiler data at the selection and lowering boundaries.
#include <algorithm>
#include <array>
#include <limits>

#include "Circuit/QasmAngle.h"
#include "Compile/LowerAll.h"
#include "Construct/ConstructionAdapter.h"
#include "Construct/Diagonal.h"
#include "Construct/Gather.h"
#include "Construct/GatherConstruction.h"
#include "Construct/StepList.h"
#include "Construct/StepSymbolic.h"
#include "Entry/Compilation.h"
#include "Lower/Lower.h"
#include "Select/Order.h"
#include "gtest/gtest.h"

namespace marble::compile::testing {
namespace {

constexpr std::string_view kIdentity = R"mlir(module {
  marble.program "N >= 1" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]> loc("fault.mb":7:5)
    marble.return %id : !marble.matrix<["N"], ["N"]>
  }
})mlir";

constexpr std::string_view kGather = R"mlir(module {
  marble.program "N >= 4" {
    %g = marble.comp "i", "j" (#marble.scalar<"[$i == $j.1 + $j.2]">) : !marble.matrix<["N + 1"], ["N", "2"]> loc("fault.mb":7:5)
    marble.return %g : !marble.matrix<["N + 1"], ["N", "2"]>
  }
})mlir";

class DiagnosticPathsTest : public ::testing::Test {
protected:
  void setUpProgram(std::string_view source) {
    const auto read = compilation_.read(source);
    ASSERT_TRUE(read.has_value()) << read.error();
    program_ = *read;
    program_->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
    std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(program_, {});
    ASSERT_TRUE(seeded.has_value()) << compilation_.collected();
    seeded_ = *std::move(seeded);
  }

  [[nodiscard]] auto module() const { return program_->getParentOfType<mlir::ModuleOp>(); }
  [[nodiscard]] mlir::Location resultLocation() {
    return mlir::cast<ReturnOp>(program_.getBody().front().getTerminator()).getValue().getLoc();
  }
  [[nodiscard]] const normalize::Term &term() const { return seeded_->terms->at(seeded_->written); }

  compiler::detail::Compilation compilation_{math::Budget{}};
  ProgramOp program_;
  std::unique_ptr<saturate::Seeded> seeded_;
};

std::shared_ptr<select::Realization> makeCandidate(const saturate::Seeded &seeded, construct::Leaf leaf) {
  auto candidate = std::make_shared<select::Realization>(leaf.countClaim);
  candidate->piece = seeded.written;
  candidate->type = seeded.terms->at(seeded.written).type;
  candidate->cls = seeded.root;
  candidate->leaf = std::make_unique<const construct::Leaf>(std::move(leaf));
  return candidate;
}

TEST_F(DiagnosticPathsTest, PricesMustBeValidBeforeCanonicalOrderingOrLowering) {
  ASSERT_NO_FATAL_FAILURE(setUpProgram(kIdentity));
  const auto model = select::CostModel::parse("t+r");
  ASSERT_TRUE(model.has_value()) << model.error();
  auto &queries = *seeded_->queries;
  math::ExactExprs exact(queries.context(), queries.formulas());
  const std::set<std::string, std::less<>> logParams;
  select::Combine combine{.exact = exact, .queries = queries, .logParams = logParams, .model = *model};
  const TargetSet sizes({{.params = {{"N", 4}}}, {.params = {{"N", 2}}}}, {});
  construct::MatchContext match{
      .queries = queries, .build = *seeded_->build, .exact = exact, .fixed = sizes.fixedNames()};
  select::Selector selector(*seeded_, combine, match, sizes);
  const std::optional<std::vector<construct::Leaf>> matched = construct::catalogue().front()->match(match, term(), {});
  ASSERT_TRUE(matched.has_value());
  ASSERT_EQ(matched->size(), 1U);

  const auto pricedLeaf = [&](std::string detail, bool efficient = false) -> select::RealizationRef {
    construct::Leaf leaf = matched->front();
    leaf.detail = std::move(detail);
    auto candidate = makeCandidate(*seeded_, std::move(leaf));
    candidate->efficient = efficient;
    return candidate;
  };
  const auto cheap = pricedLeaf("longest");
  const auto dear = pricedLeaf("s");
  const auto middle = pricedLeaf("middle");
  for (const auto &candidate : {cheap, dear, middle}) {
    ASSERT_TRUE(mlir::succeeded(selector.values(candidate)));
  }
  ASSERT_TRUE(middle->values.has_value());
  const select::Values valid = *middle->values;
  ASSERT_TRUE(dear->values.has_value());
  dear->values->t[selector.targetOrder().front()] += 1;
  const auto equivalent = pricedLeaf("longest");
  ASSERT_TRUE(cheap->values.has_value());
  equivalent->values = *cheap->values;
  const auto open = pricedLeaf("open");
  open->values = valid;
  open->values->open.front() = select::Values::Open::last;
  const auto past = pricedLeaf("past");
  past->values = valid;
  past->values->past.front() = "no price";
  const auto efficient = pricedLeaf("efficient", true);
  efficient->values = valid;

  const auto order = [&](std::vector<select::RealizationRef> &candidates) {
    return select::canonicalOrder(selector, candidates, exact);
  };
  const auto before = [&](const select::RealizationRef &a, const select::RealizationRef &b) {
    const auto comparison = select::compareCanonical(selector, exact, a, b);
    EXPECT_TRUE(mlir::succeeded(comparison));
    return mlir::succeeded(comparison) && *comparison < 0;
  };
  const auto checkOrder = [&](std::vector<select::RealizationRef> candidates) {
    const auto tied = [&](const auto &a, const auto &b) { return !before(a, b) && !before(b, a); };
    for (const auto &a : candidates) {
      EXPECT_FALSE(before(a, a));
      for (const auto &b : candidates) {
        EXPECT_FALSE(before(a, b) && before(b, a));
        for (const auto &c : candidates) {
          if (before(a, b) && before(b, c)) {
            EXPECT_TRUE(before(a, c));
          }
          if (tied(a, b) && tied(b, c)) {
            EXPECT_TRUE(tied(a, c));
          }
        }
      }
    }
    EXPECT_TRUE(mlir::succeeded(order(candidates)));
    EXPECT_TRUE(std::ranges::is_sorted(candidates, before));
  };

  MarbleDialect::of(program_->getContext()).setExact(&exact);
  const auto lowerCandidate = [&](const select::Values &price, bool validPrice) {
    const std::array headlines{Lowering{.headline = middle.get(), .values = &price, .mark = "both"}};
    compiler::Report report{.targets = {{{"N", "4"}}, {{"N", "2"}}}};
    std::vector<circuit::CircuitOp> circuits;
    std::vector<math::XId> alphas;
    std::vector<math::WorkSite> sites;
    std::vector<circuit::PreparedAngles> angles;
    std::vector<const select::Realization *> writtenResults;
    bool failed = false;
    const auto noLadder = [](llvm::ArrayRef<const select::Realization *>, bool) {
      return mlir::FailureOr<std::optional<OnLadder>>(std::nullopt);
    };
    EXPECT_EQ(mlir::succeeded(lowerAll(module(), queries, exact, selector.targets(), headlines, noLadder, *model, false,
                                       report, circuits, alphas, sites, angles, writtenResults, failed)),
              validPrice)
        << compilation_.collected();
    EXPECT_FALSE(failed);
    EXPECT_EQ(circuits.size(), validPrice ? sizes.size() : 0U);
    EXPECT_EQ(alphas.size(), circuits.size());
    EXPECT_EQ(sites.size(), circuits.size());
    EXPECT_EQ(angles.size(), circuits.size());
    EXPECT_EQ(report.circuits.size(), circuits.size());
    for (auto circuit : circuits) {
      ASSERT_TRUE(circuit);
      circuit.erase();
    }
    EXPECT_TRUE(module().getOps<circuit::CircuitOp>().empty());
  };

  const auto checkField = [&]<class Field>(std::string_view label, Field select::Values::*field) {
    for (const std::size_t count : {std::size_t{0}, sizes.size() - 1, sizes.size() + 1}) {
      SCOPED_TRACE(::testing::Message() << label << " entries: " << count);
      middle->values = valid;
      (middle->values.value().*field).resize(count);
      const std::string detail = std::to_string(count) + " " + std::string(label) + " entries for 2 target sizes";
      const auto diagnosticStart = compilation_.collected().size();
      lowerCandidate(*middle->values, false);
      std::string diagnostic = compilation_.collected().substr(diagnosticStart);
      EXPECT_NE(diagnostic.find("fault.mb:7:5: error: error.internal: MARBLE found a compiler fault during reading"),
                std::string::npos)
          << diagnostic;
      EXPECT_NE(diagnostic.find(detail), std::string::npos) << diagnostic;

      EXPECT_TRUE(before(cheap, dear));
      EXPECT_TRUE(mlir::failed(select::compareCanonical(selector, exact, dear, middle)));
      EXPECT_TRUE(mlir::failed(select::compareCanonical(selector, exact, middle, cheap)));
      for (const auto &input :
           {std::vector{middle}, std::vector{dear, middle, cheap}, std::vector{middle, cheap, dear}}) {
        auto candidates = input;
        const auto beforeSort = compilation_.collected().size();
        EXPECT_TRUE(mlir::failed(order(candidates)));
        EXPECT_EQ(candidates, input);
        diagnostic = compilation_.collected().substr(beforeSort);
        constexpr std::string_view stage = "compiler fault during pricing the candidate";
        const auto fault = diagnostic.find(stage);
        EXPECT_NE(diagnostic.find("fault.mb:7:5: error:"), std::string::npos) << diagnostic;
        EXPECT_NE(fault, std::string::npos) << diagnostic;
        if (fault != std::string::npos) {
          EXPECT_EQ(diagnostic.find(stage, fault + stage.size()), std::string::npos) << diagnostic;
        }
        EXPECT_NE(diagnostic.find(detail), std::string::npos) << diagnostic;
      }
      middle->values = valid;
      const auto beforeValid = compilation_.collected().size();
      checkOrder({middle, cheap, dear, equivalent, open, past, efficient});
      lowerCandidate(*middle->values, true);
      EXPECT_EQ(compilation_.collected().size(), beforeValid);
    }
  };

  checkField("open", &select::Values::open);
  checkField("α", &select::Values::alpha);
  checkField("α bound", &select::Values::alphaBounds);
  checkField("T", &select::Values::t);
  checkField("R", &select::Values::r);
  checkField("qubit", &select::Values::qubits);
  checkField("gate", &select::Values::gates);
  checkField("Clifford", &select::Values::cliffords);
  checkField("missing price", &select::Values::past);
  checkField("α-only", &select::Values::alphaOnly);
  checkField("open count", &select::Values::openCounts);
  checkField("count claim", &select::Values::countsAreExact);
}

TEST_F(DiagnosticPathsTest, GatherRegisterOverflowIsALocatedLoweringFault) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  ASSERT_NO_FATAL_FAILURE(setUpProgram(kGather));
  auto &queries = *seeded_->queries;
  math::ExactExprs exact(queries.context(), queries.formulas());
  const math::Names target{.params = {{"N", 4}}};
  const math::Names fixed;
  construct::MatchContext match{.queries = queries, .build = *seeded_->build, .exact = exact, .fixed = fixed};
  const auto &construction = construct::declaration::constructionFor<declaration::Gather>();
  const std::optional<std::vector<construct::Leaf>> candidates = construction.match(match, term(), {});
  ASSERT_TRUE(candidates.has_value());
  ASSERT_EQ(candidates->size(), 1U);
  const auto &matched = candidates->front();
  const auto *circuit = construction.registerCircuit(matched);
  ASSERT_NE(circuit, nullptr);
  // The gather's circuit is a step list (GatherConstruction.h in the verbs): the width of the first register it opens
  // (e_1's qubits above its own: the sum reaches N, a list entry of no qubits is not opened) is altered, in a copy of
  // the plan, only after the plan is priced.
  const auto *plan = circuit->getIf<construct::steps::StepPlan>();
  ASSERT_NE(plan, nullptr);
  const auto altered = std::make_shared<construct::steps::StepPlan>(*plan);
  const llvm::ArrayRef<construct::steps::Step> written = altered->list.steps();
  const auto opened = std::ranges::find_if(
      written, [](const construct::steps::Step &step) { return step.kind == &construct::steps::allocate; });
  ASSERT_NE(opened, written.end());
  const auto placed = construction.placeRegisters(
      match, matched.alpha,
      {.circuit = construct::declaration::RegisterCircuit(std::shared_ptr<const construct::steps::StepPlan>(altered)),
       .detail = matched.detail});
  ASSERT_TRUE(mlir::succeeded(placed));
  std::optional<construct::Leaf> leaf = *placed;
  ASSERT_TRUE(leaf.has_value());
  const auto candidate = makeCandidate(*seeded_, std::move(*leaf));
  // the copy is the test's own: its step is altered in place, as the plan's dimension was before
  math::XId &openedWidth = const_cast<construct::steps::Step &>(*opened).values.front();
  const auto validWidth = openedWidth;
  MarbleDialect::of(program_->getContext()).setExact(&exact);

  const auto attempt = [&](const select::Realization &gather) {
    auto builder = mlir::OpBuilder::atBlockEnd(module().getBody());
    std::optional<std::string> declined;
    math::MeterAllowance allowance(math::ScopeKind::circuit);
    const auto circuit = lower::lower(
        builder, resultLocation(), "gather", exact, queries, target, gather, allowance,
        [](circuit::CircuitBuilder &) { return mlir::success(); }, declined, "t+r");
    EXPECT_FALSE(declined.has_value());
    return circuit;
  };
  const math::Integer limit = std::numeric_limits<unsigned>::max();
  const std::array invalidWidths{math::Integer(-1), limit + 1,
                                 math::Integer(std::numeric_limits<std::int64_t>::max()) + 1, math::power2(100)};
  for (const auto &width : invalidWidths) {
    SCOPED_TRACE(width.text());
    openedWidth = exact.number(math::Rational(width));
    const auto before = compilation_.collected().size();
    const auto invalid = attempt(*candidate);
    EXPECT_TRUE(mlir::failed(invalid));
    EXPECT_TRUE(module().getOps<circuit::CircuitOp>().empty());
    const std::string diagnostic = compilation_.collected().substr(before);
    EXPECT_NE(
        diagnostic.find("fault.mb:7:5: error: error.internal: MARBLE found a compiler fault during building a circuit"),
        std::string::npos)
        << diagnostic;
    const std::string detail = width.sign() < 0 ? "The register needs a nonnegative width, found " + width.text()
                                                : "The register needs " + width.text() + " qubits";
    EXPECT_NE(diagnostic.find(detail), std::string::npos) << diagnostic;
    EXPECT_NE(diagnostic.find("smallest"), std::string::npos) << diagnostic;

    openedWidth = validWidth;
    const auto validStart = compilation_.collected().size();
    std::optional<circuit::CircuitOp> valid = attempt(*candidate);
    ASSERT_TRUE(valid.has_value()) << compilation_.collected();
    EXPECT_EQ(compilation_.collected().size(), validStart);
    (*valid).erase();
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::compile::testing
