// The step forms of the transforms-bases group (StepFormsTransformsBases.h) and two rules of the step list, each held
// for its whole class of terms:
// - every postselect(q.in(range)) is taken by exactly one form: a range read from a coordinate's shape by the padding
//   form, Range(0, K) with an exact K by the bound's flag (flagAtLeast), at every K;
// - an entry of size 0 in the list form of with_fresh_qubits opens no register (its postselect writes nothing), at
//   every position in the list, while the single-register form keeps an empty register.

#include "Construct/CircuitWords.h"
#include "Construct/StepList.h"
#include "marble/math/Context.h"

#include <gtest/gtest.h>

#include <algorithm>

namespace marble::compile::testing {
namespace {

namespace author = marble::declaration;
namespace steps = construct::steps;

// Integer literals as values; row.qubits() / column.qubits() as three qubits of the output / input; no shapes.
class Literals final : public steps::OperandReader {
public:
  Literals(const author::detail::Arena &terms, math::ExactExprs &exact) : terms_(terms), exact_(exact) {}
  std::optional<steps::Value> value(steps::Term term) override {
    const auto *node = terms_.find(term);
    if (!node || node->operation != author::detail::Operation::integer)
      return std::nullopt;
    return exact_.number(math::Rational(static_cast<std::int64_t>(node->literal.magnitude)));
  }
  std::optional<steps::Wires> wires(steps::Term term) override {
    const auto *node = terms_.find(term);
    if (!node || node->operation != author::detail::Operation::qubits)
      return std::nullopt;
    const auto *side = terms_.find(terms_.operands(*node).front());
    const bool rows = side && side->operation == author::detail::Operation::row;
    return steps::Wires{.spans = {{.slot = rows ? steps::Slot::output() : steps::Slot::input(),
                                   .start = exact_.number(math::Rational(0)),
                                   .width = exact_.number(math::Rational(3))}}};
  }
  std::vector<construct::ChildCircuit> circuitsOf(steps::Term) override { return {}; }
  std::optional<construct::StatePreparation> state(steps::Term, const steps::Wires &) override { return std::nullopt; }
  std::optional<ShapeType> shape(steps::Term) override { return std::nullopt; }

private:
  const author::detail::Arena &terms_;
  math::ExactExprs &exact_;
};

struct Built {
  mlir::FailureOr<std::vector<steps::StepList>> lists;
  std::string message;
  // Every step's kind, in the list's order (nested blocks included).
  [[nodiscard]] std::vector<std::string_view> allKinds() const {
    std::vector<std::string_view> out;
    // NOLINTBEGIN(bugprone-unchecked-optional-access): failed(lists) returns first
    if (mlir::failed(lists) || lists->empty())
      return out;
    for (const auto &step : lists->front().steps())
      out.push_back(step.kind->name);
    // NOLINTEND(bugprone-unchecked-optional-access)
    return out;
  }
  // The root block's step kinds, in order.
  [[nodiscard]] std::vector<std::string_view> kindNames() const {
    std::vector<std::string_view> out;
    // NOLINTBEGIN(bugprone-unchecked-optional-access): failed(lists) returns first
    if (mlir::failed(lists) || lists->empty())
      return out;
    const auto &list = lists->front();
    for (const auto index : list.block(list.root()))
      out.push_back(list.steps()[index].kind->name);
    // NOLINTEND(bugprone-unchecked-optional-access)
    return out;
  }
};

class TransformsBasesSteps : public ::testing::Test {
protected:
  math::Context context;
  math::Formulas formulas;
  math::ExactExprs exact{context, formulas};

  template <class Make> Built build(Make &&make) {
    author::detail::Arena terms;
    const author::detail::DeclarationBuild declaration(terms);
    const author::Circuit term = std::forward<Make>(make)();
    Literals reader(terms, exact);
    const auto three = exact.number(math::Rational(3));
    steps::StepBuilder builder(reader, terms, exact, "test", three, three);
    auto lists = std::move(builder).finish(author::detail::Access::id(term));
    return {.lists = std::move(lists), .message = terms.issue() ? std::string(terms.issue()->message) : std::string()};
  }
};

TEST_F(TransformsBasesSteps, EveryPostselectOfARangeIsTakenByOneForm) {
  using author::column;
  for (unsigned bound = 1; bound <= 8; ++bound) {
    const auto below =
        build([&] { return author::postselect(column.qubits().in(author::Range(author::Index(bound)))); });
    ASSERT_TRUE(mlir::succeeded(below.lists)) << bound << ": " << below.message;
    EXPECT_EQ(below.kindNames(), (std::vector<std::string_view>{"flag at or above a bound"})) << bound;
    const auto from = build(
        [&] { return author::postselect(column.qubits().in(author::Range(author::Index(0), author::Index(bound)))); });
    ASSERT_TRUE(mlir::succeeded(from.lists)) << bound << ": " << from.message;
    EXPECT_EQ(from.kindNames(), below.kindNames()) << bound;
  }
  // a range read from a coordinate's shape is the padding form's alone (this reader has no shapes: its stop)
  for (const bool onRows : {false, true}) {
    const auto padded = build([&] {
      return onRows ? author::postselect(author::row.qubits().in(author::row.range()))
                    : author::postselect(column.qubits().in(column.range()));
    });
    EXPECT_TRUE(mlir::failed(padded.lists));
    EXPECT_NE(padded.message.find("postselect of a range with no shape"), std::string::npos) << padded.message;
    EXPECT_EQ(padded.message.find("two forms take it"), std::string::npos) << padded.message;
  }
}

TEST_F(TransformsBasesSteps, AListEntryOfSizeZeroOpensNothing) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  // every placement of one or two empty entries among three, each entry postselected in the body
  for (unsigned mask = 0; mask < 8; ++mask) {
    unsigned opened = 0;
    for (unsigned position = 0; position < 3; ++position)
      opened += ((mask >> position) & 1U) ? 0 : 1;
    const auto built = build([&] {
      std::vector<author::Index> sizes;
      sizes.reserve(3);
      for (unsigned position = 0; position < 3; ++position)
        sizes.emplace_back(((mask >> position) & 1U) ? 0U : position + 1);
      return author::with_fresh_qubits(sizes, [](const std::vector<author::Qubits> &fresh) {
        return author::sequence({author::swap(author::joined({fresh[0], fresh[1], fresh[2]}), author::column.qubits()),
                                 author::postselect_zero(fresh[2]), author::postselect_zero(fresh[1]),
                                 author::postselect_zero(fresh[0])});
      });
    });
    ASSERT_TRUE(mlir::succeeded(built.lists)) << mask << ": " << built.message;
    const auto kindNames = built.allKinds();
    EXPECT_EQ(std::count(kindNames.begin(), kindNames.end(), "fresh register"), opened) << mask;
    EXPECT_EQ(std::count(kindNames.begin(), kindNames.end(), "postselect zero"), opened) << mask;
    // a swap with no qubits on one side (every entry empty) writes nothing
    EXPECT_EQ(std::count(kindNames.begin(), kindNames.end(), "swap"), opened > 0 ? 1 : 0) << mask;
    EXPECT_EQ(built.lists->front().fresh().size(), opened) << mask;
  }
  // the single-register form keeps an empty register
  const auto single = build([] {
    return author::with_fresh_qubits(author::Index(0),
                                     [](author::Qubits fresh) { return author::postselect_zero(fresh); });
  });
  ASSERT_TRUE(mlir::succeeded(single.lists)) << single.message;
  const auto kindNames = single.allKinds();
  EXPECT_EQ(std::count(kindNames.begin(), kindNames.end(), "fresh register"), 1);
  EXPECT_EQ(single.lists->front().fresh().size(), 1U);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(TransformsBasesSteps, MoveAndTheTransformAreOneStepEach) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  using author::column;
  using author::row;
  const auto moved = build([] { return author::move(column.qubits(), row.qubits()); });
  ASSERT_TRUE(mlir::succeeded(moved.lists)) << moved.message;
  EXPECT_EQ(moved.kindNames(), (std::vector<std::string_view>{"move"}));
  EXPECT_TRUE(moved.lists->front().touchesOutput());
  for (const int twist : {1, -1, 3, 6}) {
    const auto transformed =
        build([&] { return author::fourier_transform(column.qubits(), author::Index(8), author::Index(twist)); });
    ASSERT_TRUE(mlir::succeeded(transformed.lists)) << twist << ": " << transformed.message;
    EXPECT_EQ(transformed.kindNames(), (std::vector<std::string_view>{"fourier transform"})) << twist;
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::compile::testing
