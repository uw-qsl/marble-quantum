// The coupling node's step list (Construct/Coupled.h's nodeSteps): the header's circuit (CouplingConstruction.h) on a
// plan selection made, read as a node around its one part.

#include <gtest/gtest.h>

#include "Construct/Coupled.h"
#include "Construct/StepBases.h"
#include "Construct/StepList.h"
#include "Entry/Compilation.h"
#include "Normalize/Transfer.h"

namespace marble::construct {
namespace {

constexpr std::string_view kProgram = R"mlir(module {
  marble.program "" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["8"], ["8"]>
    marble.return %id : !marble.matrix<["8"], ["8"]>
  }
})mlir";

class CouplingNodeTest : public ::testing::Test {
protected:
  void SetUp() override {
    auto read = compilation_.read(kProgram);
    ASSERT_TRUE(read.has_value()) << read.error();
    ProgramOp program = *read;
    const mlir::Value matrix = mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue();
    terms_.emplace(program.getLoc());
    const std::optional<normalize::TermId> piece = normalize::importTerm(*terms_, matrix);
    ASSERT_TRUE(piece.has_value());
    type_ = terms_->at(*piece).type;
    queries_ = normalize::Queries::of(program, *terms_, true);
    ASSERT_TRUE(queries_.has_value());
    x_.emplace(queries_->context(), queries_->formulas());
    build_.emplace(*queries_);
    match_.emplace(MatchContext{.queries = *queries_, .build = *build_, .exact = *x_, .fixed = fixed_});
  }

  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): a member SetUp filled
  math::XId number(std::int64_t value) { return x_->number(math::Rational(value)); }
  std::vector<TwoLevel> someRotations() {
    return {{.at = 1, .bit = 0, .angle = number(1)},
            {.at = 2, .bit = 1, .angle = number(2)},
            {.at = 5, .bit = 2, .angle = number(3)}};
  }
  // A plan on three qubits with a core at this subnormalization.
  Coupling plan(std::int64_t coreAlpha) {
    return Coupling{.in = 2,
                    .out = 3,
                    .width = 3,
                    .core = {.alpha = number(coreAlpha), .bound = false, .d = 2},
                    .right = std::make_shared<const steps::BasisRotations>(
                        steps::BasisRotations{.rotations = someRotations(), .width = 3}),
                    .left = std::make_shared<const steps::BasisRotations>(
                        steps::BasisRotations{.rotations = {someRotations().front()}, .width = 3})};
  }

  compiler::detail::Compilation compilation_{math::Budget{}};
  std::optional<normalize::Terms> terms_;
  MatrixType type_;
  std::optional<normalize::Queries> queries_;
  std::optional<math::ExactExprs> x_;
  std::optional<normalize::Build> build_;
  const math::Names fixed_;
  std::optional<MatchContext> match_;
};

TEST_F(CouplingNodeTest, TheListHasItsAnglesBeforeEveryGateAndItsPartAsOneStretch) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE or is a member SetUp filled
  const steps::Value part = number(3);
  const steps::Value core = number(5);
  auto made = nodeSteps(*match_, type_, plan(5), part);
  ASSERT_TRUE(mlir::succeeded(made));
  // The node's subnormalization is the larger of the core's and the part's.
  EXPECT_EQ(made->alpha, core);
  const steps::StepList &list = *made->steps;
  // The two angles are the values of the list's first step, which writes nothing and has no price; the three fresh
  // qubits are opened before the first gate.
  const auto root = list.block(list.root());
  ASSERT_GT(root.size(), 4U);
  const steps::Step &angles = list.steps()[root[0]];
  EXPECT_EQ(angles.values.size(), 2U);
  EXPECT_EQ(angles.kind->price, nullptr);
  std::size_t opened = 0;
  for (const auto index : root) {
    const steps::Step &step = list.steps()[index];
    if (step.kind == &steps::basisRotations)
      break;
    opened += step.kind == &steps::allocate ? 1 : 0;
  }
  EXPECT_EQ(opened, 3U);
  // The rotate steps turn by exactly those values: 2·arccos(a / α) of the part and of the core.
  llvm::SmallVector<steps::Value, 2> turns;
  for (const steps::Step &step : list.steps())
    if (step.kind == &steps::rotateY)
      turns.push_back(step.values.front());
  EXPECT_EQ(turns, (llvm::SmallVector<steps::Value, 2>{angles.values[0], angles.values[1]}));
  EXPECT_EQ(angles.values[0], x_->mul(number(2), x_->acos(x_->quotient(part, core))));
  EXPECT_EQ(angles.values[1], x_->mul(number(2), x_->acos(x_->quotient(core, core))));
  // The bases are written as the plan's reductions: the input's in order first, the output's inverted last.
  std::vector<bool> inverted;
  for (const auto index : root)
    if (list.steps()[index].kind == &steps::basisRotations)
      inverted.push_back(list.steps()[index].inverse);
  EXPECT_EQ(inverted, (std::vector<bool>{true, false}));
  // One part, written by the node's own writer: the list holds no child circuit for it.
  EXPECT_TRUE(list.parts().empty());
  EXPECT_EQ(llvm::count_if(list.steps(), [](const steps::Step &step) { return step.kind == &steps::part; }), 1);
  // Priced as a node in stretches: the part adds nothing, and the part's branch is an ry group at its angle.
  auto price = steps::price(list, *x_, *queries_, steps::PriceMode::node);
  ASSERT_TRUE(mlir::succeeded(price));
  EXPECT_FALSE(price->declined);
  std::vector<steps::Value> priced;
  const auto collect = [&](llvm::ArrayRef<select::GateGroup> groups) {
    for (const auto &group : groups)
      if (group.kind == select::GateKind::ry && group.angle)
        priced.push_back(*group.angle);
  };
  collect(price->inventory.groups);
  for (const auto &phase : price->inventory.phases)
    collect(phase.groups);
  for (const steps::Value turn : angles.values)
    EXPECT_TRUE(llvm::is_contained(priced, turn));
  // The qubits it holds beside the data register: the three fresh ones.
  EXPECT_EQ(price->inventory.ancillas, number(3));
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// The node's subnormalization and its two angles follow the part: a part above the core scales the core's branch.
TEST_F(CouplingNodeTest, TheScaleIsTheLargerOfTheCoreAndThePart) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE or is a member SetUp filled
  for (const auto &[coreAlpha, partAlpha] : {std::pair(2, 7), std::pair(7, 2), std::pair(4, 4)}) {
    auto made = nodeSteps(*match_, type_, plan(coreAlpha), number(partAlpha));
    ASSERT_TRUE(mlir::succeeded(made));
    const steps::Value scale = number(std::max(coreAlpha, partAlpha));
    EXPECT_EQ(made->alpha, scale);
    llvm::SmallVector<steps::Value, 2> turns;
    for (const steps::Step &step : made->steps->steps())
      if (step.kind == &steps::rotateY)
        turns.push_back(step.values.front());
    ASSERT_EQ(turns.size(), 2U);
    EXPECT_EQ(turns[0], x_->mul(number(2), x_->acos(x_->quotient(number(partAlpha), scale))));
    EXPECT_EQ(turns[1], x_->mul(number(2), x_->acos(x_->quotient(number(coreAlpha), scale))));
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::construct
