// The step list's shared kinds, its generic repeat and its plan's hooks (Construct/StepList.h), each by its class:
// every gate verb under every number of qubit controls is one gate with that many controls; a repeat over a range of
// bounds takes a body group that does not read its index once per value and stops on one that does with no summation
// lemma, and is written once per value (backwards for its inverse); a found value's hooks and a size premise answer
// for the plan; a list's one unitary completion gives the description and sigma1 only where it is the whole matrix;
// a basis's rotations (circuit_of a found basis); a whole component of a coordinate within its own extent is its
// padding, read by value.

#include <gtest/gtest.h>

#include <algorithm>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "Circuit/ComparisonBits.h"
#include "Construct/CircuitWords.h"
#include "Construct/RegisterCircuit.h"
#include "Construct/Registers.h"
#include "Construct/StepBases.h"
#include "Construct/StepFormsManyBody.h"
#include "Construct/StepList.h"
#include "Entry/Compilation.h"
#include "Normalize/Terms.h"
#include "Normalize/Transfer.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Circuit/CircuitOps.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Context.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::construct {
namespace {

namespace author = marble::declaration;
namespace steps = construct::steps;
using author::column;

// 2^bits, the number of values `bits` qubits hold.
int twoToThe(int bits) { return static_cast<int>(1U << static_cast<unsigned>(bits)); }

constexpr std::string_view kProgram = R"mlir(module {
  marble.program "b >= 1" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["b"], ["b"]>
    marble.return %id : !marble.matrix<["b"], ["b"]>
  }
})mlir";

// Integers, sums and products of them, binders as the builder binds them, row / column qubits of width 3, and the
// found values the test names.
class Reader final : public steps::OperandReader {
public:
  Reader(const author::detail::Arena &terms, math::ExactExprs &exact,
         const std::map<std::size_t, declaration::FoundValue> &found)
      : terms_(terms), exact_(exact), found_(found) {}
  // NOLINTNEXTLINE(misc-no-recursion): the term's own operands, a finite tree a few levels deep
  std::optional<steps::Value> value(steps::Term term) override {
    using author::detail::Operation;
    const auto *node = terms_.find(term);
    if (!node)
      return std::nullopt;
    if (const auto bound = bound_.find(term.position); bound != bound_.end())
      return bound->second;
    if (node->operation == Operation::integer)
      return exact_.number(math::Rational(static_cast<std::int64_t>(node->literal.magnitude)));
    const auto operands = terms_.operands(*node);
    if (operands.size() != 2 || (node->operation != Operation::add && node->operation != Operation::multiply))
      return std::nullopt;
    const auto left = value(operands[0]);
    const auto right = value(operands[1]);
    if (!left || !right)
      return std::nullopt;
    return node->operation == Operation::add ? exact_.add(*left, *right) : exact_.mul(*left, *right);
  }
  std::optional<steps::Wires> wires(steps::Term term) override {
    const auto *node = terms_.find(term);
    if (!node || node->operation != author::detail::Operation::qubits)
      return std::nullopt;
    const auto *side = terms_.find(terms_.operands(*node).front());
    const bool rows = side && side->operation == author::detail::Operation::row;
    return steps::Wires{.spans = {{.slot = rows ? steps::Slot::output() : steps::Slot::input(),
                                   .start = exact_.number(math::Rational(0)),
                                   .width = coordinateWidth ? *coordinateWidth : exact_.number(math::Rational(3))}}};
  }
  // A value the test names (an Index term made by `named`), e.g. a width that is 0 only at some sizes.
  void name(steps::Term term, steps::Value value) { bound_.insert_or_assign(term.position, value); }
  // The row's and the column's components' extents, where the test gives them (first component first).
  std::optional<llvm::SmallVector<steps::Value, 2>> coordinateExtents(steps::Term coordinate) override {
    const auto *side = terms_.find(coordinate);
    if (!extents || !side ||
        (side->operation != author::detail::Operation::row && side->operation != author::detail::Operation::column))
      return std::nullopt;
    return extents;
  }
  std::optional<llvm::SmallVector<steps::Value, 2>> extents;
  std::vector<ChildCircuit> circuitsOf(steps::Term) override { return {}; }
  std::optional<StatePreparation> state(steps::Term, const steps::Wires &) override { return std::nullopt; }
  // The row's (and the column's) shape where the test gives it: a range read from a coordinate and the coordinate's
  // register (a padding's operands).
  std::optional<ShapeType> shape(steps::Term range) override {
    const auto *node = terms_.find(range);
    return node && node->operation == author::detail::Operation::ofIndex ? rowShape : std::nullopt;
  }
  std::optional<steps::Wires> coordinateWires(steps::Term coordinate) override {
    const auto *side = terms_.find(coordinate);
    if (!rowShape || !side ||
        (side->operation != author::detail::Operation::row && side->operation != author::detail::Operation::column))
      return std::nullopt;
    return steps::Wires{.spans = {{.slot = side->operation == author::detail::Operation::row ? steps::Slot::output()
                                                                                             : steps::Slot::input(),
                                   .start = exact_.number(math::Rational(0)),
                                   .width = coordinateWidth ? *coordinateWidth : exact_.number(math::Rational(3))}}};
  }
  std::optional<ShapeType> rowShape;
  // The width of a coordinate's register (its qubits' and coordinateWires'), where the test gives it (else 3).
  std::optional<steps::Value> coordinateWidth;
  const declaration::FoundValue *found(steps::Term term) override {
    const auto held = found_.find(term.position);
    return held != found_.end() ? &held->second : nullptr;
  }
  void bind(steps::Term binder, steps::Value variable) override { bound_.insert_or_assign(binder.position, variable); }

private:
  const author::detail::Arena &terms_;
  math::ExactExprs &exact_;
  const std::map<std::size_t, declaration::FoundValue> &found_;
  std::map<std::size_t, steps::Value> bound_;
};

class StepListKindsTest : public ::testing::Test {
protected:
  void SetUp() override {
    auto read = compilation_.read(kProgram);
    ASSERT_TRUE(read.has_value()) << read.error();
    program_ = *read;
    program_->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
    terms_.emplace(program_.getLoc());
    const mlir::Value matrix = mlir::cast<ReturnOp>(program_.getBody().front().getTerminator()).getValue();
    rows_ = mlir::cast<MatrixType>(matrix.getType()).getRows();
    ASSERT_TRUE(mlir::succeeded(normalize::importTerm(*terms_, matrix)));
    std::optional<normalize::Queries> made = normalize::Queries::of(program_, *terms_, true);
    ASSERT_TRUE(made.has_value());
    queries_ = std::make_unique<normalize::Queries>(*std::move(made));
    exact_ = std::make_unique<math::ExactExprs>(queries_->context(), queries_->formulas());
    // The circuits written here read their angles in the arena the lists are priced in, as a compilation's do.
    (void)MarbleDialect::of(program_->getContext()).setExact(exact_.get());
  }
  void TearDown() override {
    if (program_)
      (void)MarbleDialect::of(program_->getContext()).setExact(nullptr);
  }

  steps::Value number(std::int64_t value) { return exact_->number(math::Rational(value)); }

  // The lists of a circuit and the declaration issue (a stop's message), if any. `found` maps a Matrix term made by
  // `matrices` to its found value.
  // `values` are made into Index terms (`named_`, in order) that read as those exact values; `prelude` emits steps
  // before the circuit's.
  template <class Circuit>
  std::pair<mlir::FailureOr<std::vector<steps::StepList>>, std::string>
  build(Circuit &&circuit, const std::vector<declaration::FoundValue> &held = {},
        const std::vector<steps::Value> &values = {}, const std::function<void(steps::StepBuilder &)> &prelude = {}) {
    author::detail::Arena terms;
    const author::detail::DeclarationBuild declaration(terms);
    matrices_.clear();
    named_.clear();
    std::map<std::size_t, declaration::FoundValue> found;
    for (const auto &value : held) {
      const auto matrix = author::detail::make<author::Matrix>(author::detail::Operation::exactNumber, {},
                                                               std::source_location::current());
      found.emplace(author::detail::Access::id(matrix).position, value);
      matrices_.push_back(matrix);
    }
    for (std::size_t at = 0; at < values.size(); ++at)
      named_.push_back(author::detail::make<author::Index>(
          author::detail::Operation::exactNumber,
          {author::detail::Access::id(author::Index(static_cast<int>(1000 + at)))}, std::source_location::current()));
    const auto term = std::forward<Circuit>(circuit)();
    Reader reader(terms, *exact_, found);
    reader.extents = extents_;
    reader.rowShape = reader_rows_;
    reader.coordinateWidth = coordinate_width_;
    for (std::size_t at = 0; at < values.size(); ++at)
      reader.name(author::detail::Access::id(named_[at]), values[at]);
    steps::StepBuilder builder(reader, terms, *exact_, "test", number(3), number(3));
    if (prelude)
      prelude(builder);
    auto lists = std::move(builder).finish(author::detail::Access::id(term));
    std::string message = terms.issue() ? std::string(terms.issue()->message) : std::string();
    return {std::move(lists), std::move(message)};
  }

  // A circuit's alternatives (steps::alternativesOf): each one's lists and the value of the subnormalization written
  // beside it; the declaration issue (a stop's message), if any.
  using Alternatives = std::vector<std::pair<std::vector<steps::StepList>, std::optional<steps::Value>>>;
  template <class Circuit> std::pair<mlir::FailureOr<Alternatives>, std::string> alternativesOf(Circuit &&circuit) {
    author::detail::Arena terms;
    const author::detail::DeclarationBuild declaration(terms);
    const auto term = std::forward<Circuit>(circuit)();
    const std::map<std::size_t, declaration::FoundValue> found;
    Reader reader(terms, *exact_, found);
    auto read = steps::alternativesOf(author::detail::Access::id(term), terms, [&](steps::Term choice) {
      steps::StepBuilder builder(reader, terms, *exact_, "test", number(3), number(3));
      return std::move(builder).finish(choice);
    });
    std::string message = terms.issue() ? std::string(terms.issue()->message) : std::string();
    if (mlir::failed(read))
      return {mlir::failure(), std::move(message)};
    Alternatives out;
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): failed(read) returns just above
    for (auto &alternative : *read)
      out.emplace_back(std::move(alternative.lists),
                       alternative.subnormalization ? reader.value(*alternative.subnormalization) : std::nullopt);
    return {std::move(out), std::move(message)};
  }

  // The price, or the error it emitted.
  std::pair<mlir::FailureOr<steps::StepPrice>, std::string> priced(const steps::StepList &list) {
    std::string message;
    const mlir::ScopedDiagnosticHandler observe(program_->getContext(), [&](mlir::Diagnostic &diagnostic) {
      message += diagnostic.str();
      return mlir::success();
    });
    auto price = steps::price(list, *exact_, *queries_);
    return {std::move(price), std::move(message)};
  }

  // The positions of the written X gates' targets, in order (nothing where the write fails: `failed` is set).
  std::vector<std::int64_t> writtenXTargets(const steps::StepList &list, const math::Names &names = {},
                                            std::string *failed = nullptr) {
    mlir::OpBuilder builder = mlir::OpBuilder::atBlockEnd(program_->getParentOfType<mlir::ModuleOp>().getBody());
    circuit::CircuitBuilder b(builder, program_.getLoc(), "steps");
    LowerContext lx{.builder = b, .exact = *exact_, .queries = *queries_, .names = names, .model = "t+r"};
    const auto input = circuit::CircuitBuilder::qubits(b.input(3));
    const auto output = circuit::CircuitBuilder::qubits(b.alloc(3));
    std::string message;
    {
      const mlir::ScopedDiagnosticHandler observe(program_->getContext(), [&](mlir::Diagnostic &diagnostic) {
        message += diagnostic.str();
        return mlir::success();
      });
      const bool written = mlir::succeeded(steps::writeAll(list, lx, input, output));
      if (failed)
        *failed = written ? std::string() : message;
      else
        EXPECT_TRUE(written) << message << lx.declined.value_or("");
    }
    std::vector<std::int64_t> targets;
    b.circuit().walk([&](circuit::XOp gate) { targets.push_back(gate.getBits().front()); });
    b.circuit().erase();
    return targets;
  }

  // Every written gate and postselect in order, as "name targets ctrl(control=value ...)" with each qubit named by
  // its register ("in" the input, r0 the output, r1, r2, ... the registers declared after it) and position; the
  // registers declared after the output are counted in `allocs`. Nothing where the write fails (`failed` is set).
  std::vector<std::string> writtenGates(const steps::StepList &list, const math::Names &names = {},
                                        std::string *failed = nullptr, std::size_t *allocs = nullptr) {
    mlir::OpBuilder builder = mlir::OpBuilder::atBlockEnd(program_->getParentOfType<mlir::ModuleOp>().getBody());
    circuit::CircuitBuilder b(builder, program_.getLoc(), "steps");
    LowerContext lx{.builder = b, .exact = *exact_, .queries = *queries_, .names = names, .model = "t+r"};
    const mlir::Value inputRegister = b.input(3);
    const auto input = circuit::CircuitBuilder::qubits(inputRegister);
    const auto output = circuit::CircuitBuilder::qubits(b.alloc(3));
    std::string message;
    {
      const mlir::ScopedDiagnosticHandler observe(program_->getContext(), [&](mlir::Diagnostic &diagnostic) {
        message += diagnostic.str();
        return mlir::success();
      });
      const bool written = mlir::succeeded(steps::writeAll(list, lx, input, output));
      if (failed)
        *failed = written ? std::string() : message;
      else
        EXPECT_TRUE(written) << message << lx.declined.value_or("");
    }
    std::vector<std::string> gates;
    llvm::DenseMap<mlir::Value, std::string> registers{{inputRegister, "in"}};
    const auto nameOf = [&](mlir::Value reg) {
      const auto found = registers.find(reg);
      return found != registers.end() ? found->second : std::string("?");
    };
    b.circuit().walk([&](mlir::Operation *op) {
      if (mlir::isa<circuit::AllocOp>(op)) {
        const auto k = registers.size() - 1;
        registers.try_emplace(op->getResult(0), "r" + std::to_string(k));
        return;
      }
      if (auto postselect = mlir::dyn_cast<circuit::PostselectOp>(op)) {
        gates.push_back("postselect " + nameOf(postselect.getReg()));
        return;
      }
      const auto bits = op->getAttrOfType<mlir::DenseI64ArrayAttr>("bits");
      const auto values = op->getAttrOfType<mlir::DenseBoolArrayAttr>("controlValues");
      if (!bits || !values)
        return;
      const auto controls = static_cast<std::size_t>(values.size());
      const auto targets = static_cast<std::size_t>(bits.size()) - controls;
      const auto qubit = [&](std::size_t at) {
        return nameOf(op->getOperand(static_cast<unsigned>(at))) + "[" + std::to_string(bits[at]) + "]";
      };
      std::string text(op->getName().stripDialect());
      for (std::size_t at = 0; at < targets; ++at)
        text += " " + qubit(at);
      if (controls > 0) {
        text += " ctrl(";
        for (std::size_t at = 0; at < controls; ++at)
          text += (at ? " " : "") + qubit(targets + at) + "=" + (values[at] ? "1" : "0");
        text += ')';
      }
      gates.push_back(std::move(text));
    });
    b.circuit().erase();
    if (allocs)
      *allocs = registers.size() - 2; // after the input and the output
    return gates;
  }

  // The list's price (no control around it) read as T, R and gates beside its written circuit's counts, the output
  // the input's own 3 qubits (so no transfer is written): "" where they agree, else what differs.
  std::string pricedAgainstWritten(const steps::StepList &list) {
    const auto [price, why] = priced(list);
    if (mlir::failed(price))
      return "no price: " + why;
    mlir::OpBuilder builder = mlir::OpBuilder::atBlockEnd(program_->getParentOfType<mlir::ModuleOp>().getBody());
    circuit::CircuitBuilder b(builder, program_.getLoc(), "steps");
    const math::Names names;
    LowerContext lx{.builder = b, .exact = *exact_, .queries = *queries_, .names = names, .model = "t+r"};
    const auto qubits = circuit::CircuitBuilder::qubits(b.input(3));
    std::string out;
    if (mlir::failed(steps::writeAll(list, lx, qubits, qubits)))
      out = "not written";
    b.output(qubits);
    const auto written = circuit::count(b.circuit());
    b.circuit().erase();
    if (!out.empty())
      return out;
    select::CountMemo memo;
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): failed(price) returns just above
    const auto tally = select::tallyAt(*exact_, price->inventory, 0, 0, names, memo, true);
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): failed(price) returns just above
    const auto registers = select::registersAt(*exact_, price->inventory, names, memo);
    if (!tally || !registers)
      return "no tally";
    math::OpenIntegers counts(*exact_);
    const auto at = select::countsOf(counts, select::withPeak(counts, *tally, *registers), *registers);
    const auto natural = [](std::uint64_t value) { return math::Integer::from_natural(value); };
    if (!at.t.written() || !at.r.written() || !at.gates.written())
      return "no counts";
    for (const auto &[name, pricedCount, writtenCount] :
         {std::tuple{"T", *at.t.written(), natural(written.t)}, std::tuple{"R", *at.r.written(), natural(written.r)},
          std::tuple{"gates", *at.gates.written(), natural(written.gates)}})
      if (pricedCount != writtenCount)
        out += std::format("{} priced {} written {}; ", name, pricedCount.text(), writtenCount.text());
    return out;
  }

  compiler::detail::Compilation compilation_{math::Budget{}};
  ProgramOp program_;
  std::optional<normalize::Terms> terms_;
  std::unique_ptr<normalize::Queries> queries_;
  std::unique_ptr<math::ExactExprs> exact_;
  std::vector<author::Matrix> matrices_;
  std::vector<author::Index> named_;
  // The coordinates' components' extents the reader gives (none: the reader gives none).
  std::optional<llvm::SmallVector<steps::Value, 2>> extents_;
  // The program's row shape, and the shape the reader gives a coordinate's range (none: no shape).
  ShapeType rows_;
  std::optional<ShapeType> reader_rows_;
  // The width of a coordinate's register the reader gives (none: 3).
  std::optional<steps::Value> coordinate_width_;
};

TEST_F(StepListKindsTest, EveryGateUnderQubitControlsIsOneGateWithThatManyControls) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  using GateWord = author::ReversibleCircuit (*)(author::Qubits, std::source_location);
  const std::vector<std::pair<GateWord, select::GateKind>> gates{{&author::x, select::GateKind::x},
                                                                 {&author::z, select::GateKind::z},
                                                                 {&author::h, select::GateKind::h},
                                                                 {&author::s, select::GateKind::s}};
  for (const unsigned controls : {0U, 1U, 2U}) {
    const auto underControls = [controls](author::ReversibleCircuit gate) {
      if (controls == 0)
        return gate;
      if (controls == 1)
        return author::controlled_by(column.qubits().bit(0) == 1, gate);
      return author::controlled_by(column.qubits().bit(0) == 1 && column.qubits().bit(1) == 0, gate);
    };
    for (const auto &[word, kind] : gates) {
      const auto [lists, message] = build([&] { return underControls(word(author::row.qubits(), {})); });
      ASSERT_TRUE(mlir::succeeded(lists)) << message;
      const auto [price, why] = priced(lists->front());
      ASSERT_TRUE(mlir::succeeded(price)) << why;
      ASSERT_EQ(price->inventory.groups.size(), 1U);
      const auto &group = price->inventory.groups.front();
      EXPECT_EQ(group.kind, kind);
      EXPECT_EQ(group.controls, controls);
      EXPECT_EQ(group.count, number(3));
      EXPECT_FALSE(group.cancels);
    }
    // Y is S X S†: only the X takes the controls.
    const auto [ys, message] = build([&] { return underControls(author::y(author::row.qubits())); });
    ASSERT_TRUE(mlir::succeeded(ys)) << message;
    const auto [price, why] = priced(ys->front());
    ASSERT_TRUE(mlir::succeeded(price)) << why;
    ASSERT_EQ(price->inventory.groups.size(), 2U);
    EXPECT_EQ(price->inventory.groups[0].kind, select::GateKind::s);
    EXPECT_TRUE(price->inventory.groups[0].cancels);
    EXPECT_EQ(price->inventory.groups[0].count, number(6));
    EXPECT_EQ(price->inventory.groups[1].kind, select::GateKind::x);
    EXPECT_EQ(price->inventory.groups[1].controls, controls);
    // A rotation about Z: one rotation at the angle under the controls.
    const auto [rz, note] = build([&] { return underControls(author::rotate_z(author::row.qubits().bit(0), 2)); });
    ASSERT_TRUE(mlir::succeeded(rz)) << note;
    const auto [rotation, reason] = priced(rz->front());
    ASSERT_TRUE(mlir::succeeded(rotation)) << reason;
    ASSERT_EQ(rotation->inventory.groups.size(), 1U);
    EXPECT_EQ(rotation->inventory.groups[0].kind, select::GateKind::ry);
    EXPECT_EQ(rotation->inventory.groups[0].angle, number(2));
    EXPECT_EQ(rotation->inventory.groups[0].controls, controls);
  }
  // Written without the outer controls: the gate's group cancels and takes none of the list's own.
  const auto [free, message] = build([] {
    return author::controlled_by(column.qubits().bit(0), author::uncontrolled(author::x(author::row.qubits())));
  });
  ASSERT_TRUE(mlir::succeeded(free)) << message;
  const auto [price, why] = priced(free->front());
  ASSERT_TRUE(mlir::succeeded(price)) << why;
  ASSERT_EQ(price->inventory.groups.size(), 1U);
  EXPECT_TRUE(price->inventory.groups.front().cancels);
  EXPECT_EQ(price->inventory.groups.front().controls, 0U);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, ARepeatTakesItsBodyOncePerValueAndStopsWhereNoLemmaSumsItsIndex) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  // x on bit j for j in [1, 3): the body's group reads no index (one qubit each): taken twice.
  const auto [lists, message] = build([] {
    return author::repeat(author::Range(1, 3), [](author::Index j) { return author::x(column.qubits().bit(j)); });
  });
  ASSERT_TRUE(mlir::succeeded(lists)) << message;
  const auto &list = lists->front();
  const auto &repeat = list.steps()[list.block(list.root()).front()];
  EXPECT_EQ(repeat.kind, &steps::repeat);
  ASSERT_TRUE(repeat.binder);
  EXPECT_EQ(repeat.values[0], number(2));
  EXPECT_EQ(repeat.values[1], number(1));
  const auto &body = list.steps()[list.block(repeat.blocks.front()).front()];
  EXPECT_TRUE(steps::readsBinder(*exact_, body.wires.front().spans.front().start, *repeat.binder));
  EXPECT_FALSE(steps::readsBinder(*exact_, body.wires.front().spans.front().width, *repeat.binder));
  EXPECT_TRUE(steps::readsBinder(*exact_, exact_->add(exact_->mul(number(2), repeat.binder->variable), number(1)),
                                 *repeat.binder));
  const auto [price, why] = priced(list);
  ASSERT_TRUE(mlir::succeeded(price)) << why;
  ASSERT_EQ(price->inventory.groups.size(), 1U);
  EXPECT_EQ(price->inventory.groups.front().count, number(2));

  // A rotation by the index: no lemma of the core sums it, so the price stops naming the construct.
  const auto [angled, note] = build([] {
    return author::repeat(author::Range(0, 3), [](author::Index j) {
      return author::rotate_y(column.qubits().bit(0), author::Formula(j) * 2);
    });
  });
  ASSERT_TRUE(mlir::succeeded(angled)) << note;
  const auto [stopped, reason] = priced(angled->front());
  EXPECT_TRUE(mlir::failed(stopped));
  EXPECT_NE(reason.find("no summation lemma"), std::string::npos) << reason;

  // An empty range writes nothing; a repeat inverted runs its values downwards where its iterations do not commute
  // (here each reads the register the others write; AnInvertedRepeatKeepsItsOrderWhereItsIterationsCommute has the
  // rest).
  const auto [forward, a] = build([] {
    return author::repeat(author::Range(0, 3), [](author::Index j) { return author::x(column.qubits().bit(j)); });
  });
  const auto [backward, b] = build([] {
    return author::inverse(author::repeat(author::Range(1, 3), [](author::Index j) {
      return author::controlled_by(column.qubits().bit(0) == 1, author::x(column.qubits().bit(j)));
    }));
  });
  ASSERT_TRUE(mlir::succeeded(forward)) << a;
  ASSERT_TRUE(mlir::succeeded(backward)) << b;
  const auto &inverted = backward->front();
  EXPECT_TRUE(inverted.steps()[inverted.block(inverted.root()).front()].inverse);
  EXPECT_EQ(writtenXTargets(forward->front()), (std::vector<std::int64_t>{0, 1, 2}));
  EXPECT_EQ(writtenXTargets(backward->front()), (std::vector<std::int64_t>{2, 1}));
  const auto [empty, c] = build([] {
    return author::repeat(author::Range(2, 2), [](author::Index j) { return author::x(column.qubits().bit(j)); });
  });
  ASSERT_TRUE(mlir::succeeded(empty)) << c;
  EXPECT_TRUE(writtenXTargets(empty->front()).empty());
  // A program parameter named like the index: a fault reported where written, never its value read as the index.
  std::string fault;
  const math::Names taken{.params = {{"binder0", math::Integer(1)}}};
  EXPECT_TRUE(writtenXTargets(forward->front(), taken, &fault).empty());
  EXPECT_NE(fault.find("rename the parameter"), std::string::npos) << fault;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, ATableReadAtAnIndexGivesItsEntriesAndTheIndex) {
  author::detail::Arena terms;
  const author::detail::DeclarationBuild declaration(terms);
  const auto index =
      author::detail::make<author::Index>(author::detail::Operation::binder, {}, std::source_location::current());
  const author::Formula read = author::value_at({author::Formula(1), author::Formula(2) * 3}, index);
  const std::map<std::size_t, declaration::FoundValue> found;
  Reader reader(terms, *exact_, found);
  steps::StepBuilder builder(reader, terms, *exact_, "test", number(3), number(3));
  const auto binder = builder.bind(author::detail::Access::id(index));
  const auto table = builder.tableAt(author::detail::Access::id(read));
  ASSERT_TRUE(table);
  EXPECT_EQ(table->at, binder.variable);
  EXPECT_EQ(table->entries, (std::vector<steps::Value>{number(1), number(6)}));
  EXPECT_FALSE(builder.tableAt(author::detail::Access::id(index)));
  // Over a list of Index it is an Index (an image that stays an index expression), read the same way.
  static_assert(std::is_same_v<decltype(author::value_at(std::vector<author::Index>{}, index)), author::Index>);
  const author::Index held =
      author::value_at(std::vector<author::Index>{author::Index(4), author::Index(2) * author::Index(3)}, index);
  const author::Index mixed = held ^ author::Index(1);
  const auto indexTable = builder.tableAt(author::detail::Access::id(held));
  ASSERT_TRUE(indexTable);
  EXPECT_EQ(indexTable->at, binder.variable);
  EXPECT_EQ(indexTable->entries, (std::vector<steps::Value>{number(4), number(6)}));
  EXPECT_FALSE(builder.tableAt(author::detail::Access::id(mixed)));
}

mlir::LogicalResult declineByWords(steps::PriceContext &ctx, const steps::Step &, steps::PricePass) {
  return ctx.decline("the table is too large", false);
}
mlir::LogicalResult declineByNote(steps::PriceContext &ctx, const steps::Step &, steps::PricePass) {
  return ctx.decline(
      select::NotFinished{.attempt = "a diagonal table", .reason = select::UnfinishedReason::sizeLimit, .remedy = {}});
}
// A kind that reads its value at price (as a group's multiplexer reads a table's entry): one X per unit of it.
mlir::LogicalResult priceReadingAValue(steps::PriceContext &ctx, const steps::Step &step, steps::PricePass) {
  MARBLE_CHECK(read, steps::exactValue(ctx, step.values.front(), {}));
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): MARBLE_CHECK returns when the read failed
  ctx.inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::x, .count = *read});
  return mlir::success();
}
const steps::StepKind readsAtPrice{.name = "reads a value at price", .passes = 2, .price = priceReadingAValue};
// A kind that appends its gadget as a phase of its own (select::appendPhase), as the arithmetic kinds do.
mlir::LogicalResult priceAppendingAPhase(steps::PriceContext &ctx, const steps::Step &, steps::PricePass) {
  const auto zero = ctx.exact.number(math::Rational(0));
  select::appendPhase(ctx.inventory,
                      select::Inventory{.groups = {select::GateGroup{.kind = select::GateKind::x,
                                                                     .count = ctx.exact.number(math::Rational(1))}},
                                        .width = zero,
                                        .ancillas = zero,
                                        .temporaries = zero});
  return mlir::success();
}
const steps::StepKind appendsAPhase{
    .name = "appends a phase", .passes = 2, .price = priceAppendingAPhase, .underControls = true};
const steps::StepKind declinesByWords{.name = "declines", .passes = 2, .price = declineByWords};
const steps::StepKind declinesByNote{.name = "declines with a note", .passes = 2, .price = declineByNote};

TEST_F(StepListKindsTest, AStepThatDeclinesMakesAPriceThatSaysSoNotAFailure) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  for (const auto *kind : {&declinesByWords, &declinesByNote}) {
    author::detail::Arena terms;
    const author::detail::DeclarationBuild declaration(terms);
    const author::Circuit nothing = author::sequence();
    const std::map<std::size_t, declaration::FoundValue> found;
    Reader reader(terms, *exact_, found);
    steps::StepBuilder builder(reader, terms, *exact_, "test", number(3), number(3));
    builder.emit(steps::Step{.kind = kind});
    auto lists = std::move(builder).finish(author::detail::Access::id(nothing));
    ASSERT_TRUE(mlir::succeeded(lists));
    const auto [price, why] = priced(lists->front());
    ASSERT_TRUE(mlir::succeeded(price)) << why;
    ASSERT_TRUE(price->declined);
    EXPECT_TRUE(price->inventory.groups.empty());
    EXPECT_EQ(price->unfinished.has_value(), kind == &declinesByNote);
    if (kind == &declinesByNote) {
      ASSERT_TRUE(price->unfinished.has_value());
      EXPECT_EQ(price->unfinished->reason, select::UnfinishedReason::sizeLimit);
    } else {
      EXPECT_EQ(*price->declined, "the table is too large");
    }
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

struct Refuses {
  std::optional<std::string> refusal(math::ExactExprs &, normalize::Queries &, const math::Names &) const {
    return "not here";
  }
};

TEST_F(StepListKindsTest, FoundValuesAndSizePremisesAnswerForThePlan) {
  // A found value is equal to a copy of itself, not to another holding an equal value; its hooks reach the plan.
  const auto refuses = declaration::FoundValue::of(Refuses{});
  EXPECT_EQ(refuses, declaration::FoundValue(refuses));
  EXPECT_NE(refuses, declaration::FoundValue::of(Refuses{}));
  EXPECT_EQ(refuses.as<steps::UnitaryCompletion>(), nullptr);
  const math::Names names;
  EXPECT_EQ(refuses.refusal(*exact_, *queries_, names), std::optional<std::string>("not here"));
  EXPECT_EQ(refuses.foundRefusal(*exact_, *queries_, names), std::optional<std::string>("not here"));
  EXPECT_FALSE(declaration::FoundValue::of(steps::UnitaryCompletion{}).refusal(*exact_, *queries_, names));

  // A premise excludes a size only where the size is decided at the target.
  const auto side = queries_->context().parse("L", math::Sort::index);
  ASSERT_TRUE(side.has_value());
  for (const bool atLeast : {false, true}) {
    const steps::StepPlan plan{
        .sizes = {{.size = exact_->size(*side), .bound = number(4), .atLeast = atLeast, .sizeText = "L"}}};
    for (const int length : {3, 4, 5, 0}) {
      math::Names at;
      if (length != 0)
        at.params.emplace("L", math::Integer(length));
      const auto missing = plan.missingPrice(*exact_, at);
      const bool holds = length != 0 && (atLeast ? length >= 4 : length == 4);
      ASSERT_EQ(missing.has_value(), !holds) << length;
      if (missing) {
        EXPECT_EQ(missing->exclusion() != nullptr, length != 0) << length;
        if (length == 3)
          EXPECT_EQ(missing->reason(),
                    std::string("the construction requires L ") + (atLeast ? "≥" : "=") + " 4 (here 3)");
      }
    }
  }
}

// A subnormalization that reads a bound found by lowering needs a list that finds it (the adapter
// reports the rest as its own fault). Generator: a list with nothing found, with a found value a form noted, with a
// step of a kind that has a foundBound hook, and both.
mlir::LogicalResult foundNothing(const steps::Step &, LowerContext &, math::Names &) { return mlir::success(); }
const steps::StepKind findsABound{.name = "finds a bound", .passes = 0, .foundBound = foundNothing};

TEST_F(StepListKindsTest, AListFindsTheBoundsLoweringFindsOnlyThroughAFoundValueAKindOrAPart) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  for (const bool noted : {false, true})
    for (const bool kind : {false, true}) {
      const auto [lists, message] = build(
          [] { return author::x(author::row.qubits()); }, {}, {},
          [&](steps::StepBuilder &b) {
            if (noted)
              b.noteFound(std::make_shared<const declaration::FoundValue>(declaration::FoundValue::of(Refuses{})));
            if (kind)
              b.emit(steps::Step{.kind = &findsABound});
          });
      ASSERT_TRUE(mlir::succeeded(lists)) << message;
      EXPECT_EQ(steps::findsFoundBounds(lists->front()), noted || kind) << noted << kind;
    }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A kind written without the outer controls (uncontrolled(...)) is written under no control
// (writeStep's Uncontrolled scope), so every group it prices cancels (no combinator's control reaches it); written
// plainly, none does. Generator: each core kind that marks itself so (the shared gates, the uniform state).
TEST_F(StepListKindsTest, AKindWrittenUncontrolledPricesEveryGroupCancelling) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const std::vector<std::pair<std::string, std::function<author::ReversibleCircuit()>>> cases{
      {"x", [] { return author::x(author::row.qubits()); }},
      {"z", [] { return author::z(author::row.qubits()); }},
      {"h", [] { return author::h(author::row.qubits()); }},
      {"s", [] { return author::s(author::row.qubits()); }},
      {"uniform state",
       [] {
         return author::ReversibleCircuit(
             author::prepare_state(author::uniform(author::Index(5)), author::row.qubits()));
       }},
  };
  for (const auto &[name, circuit] : cases)
    for (const bool uncontrolled : {false, true}) {
      const auto [lists, message] = build([&] { return uncontrolled ? author::uncontrolled(circuit()) : circuit(); });
      ASSERT_TRUE(mlir::succeeded(lists)) << message << name;
      const auto [price, why] = priced(lists->front());
      ASSERT_TRUE(mlir::succeeded(price)) << why << name;
      ASSERT_FALSE(price->inventory.groups.empty()) << name;
      for (const auto &group : price->inventory.groups)
        EXPECT_EQ(group.cancels, uncontrolled) << name;
    }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A form that notes a found value for its list notes the one it read, so the same circuit read twice gives equal
// lists: the check that circuit() returns the same circuit on every call compares them, and a found value is equal
// only to a copy of itself. A form that noted a fresh copy of what the value holds made every second read differ.
// Generator: each form that reads a completion a matrix holds, alone and listed with its blocks.
TEST_F(StepListKindsTest, TheSameCircuitReadTwiceNotesEqualFoundValues) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto completion = std::make_shared<const steps::UnitaryCompletion>(
      steps::UnitaryCompletion{.core = DenseCore{.alpha = number(2), .bound = false, .d = 2}});
  const std::vector<declaration::FoundValue> held{
      declaration::FoundValue::sharing(completion),
      declaration::FoundValue::of(steps::ListedCompletion{.completion = completion, .listing = {}})};
  for (const auto &found : held) {
    const auto circuit = [&] { return author::unitary_completion(matrices_.front(), 2, column.qubits().lowest(2)); };
    const auto [first, message] = build(circuit, {found});
    const auto [second, again] = build(circuit, {found});
    ASSERT_TRUE(mlir::succeeded(first)) << message;
    ASSERT_TRUE(mlir::succeeded(second)) << again;
    ASSERT_EQ(first->size(), 1U);
    ASSERT_EQ(second->size(), 1U);
    EXPECT_EQ(first->front().found().size(), 1U);
    EXPECT_TRUE(first->front() == second->front());
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, OneUnitaryCompletionIsTheMatrixOnlyWhereItIsTheWholeList) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const DenseCore exactCore{.alpha = number(2), .bound = false, .d = 2};
  const DenseCore boundCore{.alpha = number(2), .bound = true, .d = 2};
  for (const auto &core : {exactCore, boundCore}) {
    const auto [lists, message] =
        build([&] { return author::unitary_completion(matrices_.front(), 2, column.qubits().lowest(2)); },
              {declaration::FoundValue::of(steps::UnitaryCompletion{.core = core})});
    ASSERT_TRUE(mlir::succeeded(lists)) << message;
    const auto facts = steps::derive(lists->front());
    EXPECT_EQ(facts.description, core.bound ? "A ≥ σ₁" : "σ₁");
    EXPECT_EQ(facts.sigma1, !core.bound);
    EXPECT_EQ(lists->front().found().size(), 1U);
    // Under a control the list's matrix is not the completion's block: nothing is derived from it.
    const auto [controlled, why] = build(
        [&] {
          return author::controlled_by(column.qubits().bit(2),
                                       author::unitary_completion(matrices_.front(), 2, column.qubits().lowest(2)));
        },
        {declaration::FoundValue::of(steps::UnitaryCompletion{.core = core})});
    ASSERT_TRUE(mlir::succeeded(controlled)) << why;
    const auto under = steps::derive(controlled->front());
    EXPECT_TRUE(under.description.empty());
    EXPECT_FALSE(under.sigma1);
    const auto [price, reason] = priced(controlled->front());
    EXPECT_TRUE(mlir::succeeded(price)) << reason;
  }
  // At another bound than the one the completion was solved at: a stop.
  const auto [other, message] =
      build([&] { return author::unitary_completion(matrices_.front(), 3, column.qubits().lowest(2)); },
            {declaration::FoundValue::of(steps::UnitaryCompletion{.core = exactCore})});
  EXPECT_TRUE(mlir::failed(other));
  EXPECT_NE(message.find("a bound other than"), std::string::npos) << message;
  // The zero matrix: one X, no description.
  const auto [zero, note] = build([&] { return author::unitary_completion(matrices_.front(), 1, column.qubits()); },
                                  {declaration::FoundValue::of(steps::UnitaryCompletion{})});
  ASSERT_TRUE(mlir::succeeded(zero)) << note;
  EXPECT_TRUE(steps::derive(zero->front()).description.empty());
  const auto [price, why] = priced(zero->front());
  ASSERT_TRUE(mlir::succeeded(price)) << why;
  ASSERT_EQ(price->inventory.groups.size(), 1U);
  EXPECT_EQ(price->inventory.groups.front().kind, select::GateKind::x);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, AFragmentIsJoinedToTheOneBeforeByItsJoiner) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  // Every pairing of the joiners a form may state (the first fragment's is never written), and a form's sigma1 proof.
  const std::vector<std::string> joiners{", ", " = ", "; ", ""};
  for (const auto &first : joiners)
    for (const auto &second : joiners)
      for (const auto &third : joiners) {
        const auto [lists, message] = build(
            [] { return author::phase(0); }, {}, {},
            [&](steps::StepBuilder &b) {
              b.emit(steps::Step{.kind = &steps::phase, .values = {number(1)}, .description = "y", .joiner = first});
              b.emit(
                  steps::Step{.kind = &steps::phase, .values = {number(1)}, .description = "y + k", .joiner = second});
              b.emit(steps::Step{
                  .kind = &steps::phase, .values = {number(1)}, .description = " (per value)", .joiner = third});
            });
        ASSERT_TRUE(mlir::succeeded(lists)) << message;
        const auto facts = steps::derive(lists->front());
        EXPECT_EQ(facts.description, std::format("y{}y + k{} (per value)", second, third));
        EXPECT_FALSE(facts.sigma1);
      }
  const auto [proved, message] =
      build([] { return author::phase(0); }, {}, {},
            [&](steps::StepBuilder &b) {
              b.emit(steps::Step{.kind = &steps::phase, .values = {number(1)}, .sigma1 = true});
            });
  ASSERT_TRUE(mlir::succeeded(proved)) << message;
  EXPECT_TRUE(steps::derive(proved->front()).sigma1);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// Pieces of one decomposition in a row say their
// fragment once. Generator: every sequence of three fragments over {a, b} (each joined by ", "): the description is the
// sequence with each run of equal fragments said once; different fragments still join.
TEST_F(StepListKindsTest, AFragmentEqualToTheOneBeforeIsSaidOnce) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  for (unsigned pattern = 0; pattern < 8U; ++pattern) {
    std::vector<std::string> fragments;
    fragments.reserve(3);
    for (unsigned at = 0; at < 3U; ++at)
      fragments.push_back(((pattern >> at) & 1U) != 0U ? "b" : "a");
    std::string expected;
    for (std::size_t at = 0; at < fragments.size(); ++at)
      if (at == 0 || fragments[at] != fragments[at - 1])
        expected += (expected.empty() ? "" : ", ") + fragments[at];
    const auto [lists, message] = build(
        [] { return author::phase(0); }, {}, {},
        [&](steps::StepBuilder &b) {
          for (const auto &fragment : fragments)
            b.emit(steps::Step{.kind = &steps::phase, .values = {number(1)}, .description = fragment, .joiner = ", "});
        });
    ASSERT_TRUE(mlir::succeeded(lists)) << message;
    EXPECT_EQ(steps::derive(lists->front()).description, expected) << pattern;
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, APhaseUnderQubitTestsIsOnePOnTheLastTestsQubit) {
  // The gates written, but the swaps of the input's transfer onto the output (no step here touches the output).
  const auto gatesOf = [&](const steps::StepList &list) {
    auto gates = writtenGates(list);
    llvm::erase_if(gates, [](const std::string &gate) { return gate.starts_with("swap "); });
    return gates;
  };
  // One to three tests on the column's bits, the last of either polarity: one P on the last test's qubit, the earlier
  // tests its controls (between two X's that cancel where the last is negated); priced as written.
  for (const unsigned tests : {1U, 2U, 3U}) {
    for (const bool lastNegated : {false, true}) {
      const auto condition = [&] {
        const auto test = [&](unsigned k) {
          return column.qubits().bit(static_cast<int>(k)) == (k + 1 == tests && lastNegated ? 0 : 1);
        };
        // NOLINTNEXTLINE(misc-no-recursion): k counts down from the test's own number of tests to 0
        const auto upTo = [&](auto &&self, unsigned k) -> author::Condition {
          return k == 0 ? test(0) : self(self, k - 1) && test(k);
        };
        return upTo(upTo, tests - 1);
      };
      const auto [lists, message] = build([&] { return author::controlled_by(condition(), author::phase(2)); });
      ASSERT_TRUE(mlir::succeeded(lists)) << message;
      const auto [price, why] = priced(lists->front());
      ASSERT_TRUE(mlir::succeeded(price)) << why;
      const auto &groups = price->inventory.groups;
      ASSERT_EQ(groups.size(), lastNegated ? 2U : 1U);
      if (lastNegated) {
        EXPECT_EQ(groups[0].kind, select::GateKind::x);
        EXPECT_TRUE(groups[0].cancels);
        EXPECT_EQ(groups[0].count, number(2));
      }
      EXPECT_EQ(groups.back().kind, select::GateKind::phase);
      EXPECT_EQ(groups.back().controls, tests - 1);
      EXPECT_EQ(groups.back().angle, number(2));
      EXPECT_EQ(groups.back().count, number(1));
      std::string controls;
      for (unsigned k = 0; k + 1 < tests; ++k)
        controls += (k ? " in[" : "in[") + std::to_string(k) + "]=1";
      const std::string last = "in[" + std::to_string(tests - 1) + "]";
      const std::string p = "p " + last + (controls.empty() ? "" : " ctrl(" + controls + ")");
      const auto expected =
          lastNegated ? std::vector<std::string>{"x " + last, p, "x " + last} : std::vector<std::string>{p};
      EXPECT_EQ(gatesOf(lists->front()), expected) << tests << " tests, last negated " << lastNegated;
    }
  }
  // Nested tests: the innermost test's qubit, the outer test a control; backwards the angle negated.
  const auto [nested, message] = build([] {
    return author::inverse(author::controlled_by(column.qubits().bit(0),
                                                 author::controlled_by(column.qubits().bit(2) == 1, author::phase(2))));
  });
  ASSERT_TRUE(mlir::succeeded(nested)) << message;
  const auto [price, why] = priced(nested->front());
  ASSERT_TRUE(mlir::succeeded(price)) << why;
  ASSERT_EQ(price->inventory.groups.size(), 1U);
  EXPECT_EQ(price->inventory.groups[0].controls, 1U);
  EXPECT_EQ(price->inventory.groups[0].angle, exact_->neg(number(2)));
  EXPECT_EQ(gatesOf(nested->front()), std::vector<std::string>{"p in[2] ctrl(in[0]=1)"});
  // Written without the outer controls, or with no test around it: a global phase, as before.
  for (const bool tested : {false, true}) {
    const auto [global, note] = build([&] {
      return tested ? author::controlled_by(column.qubits().bit(0), author::uncontrolled(author::phase(2)))
                    : author::phase(2);
    });
    ASSERT_TRUE(mlir::succeeded(global)) << note;
    const auto [plain, reason] = priced(global->front());
    ASSERT_TRUE(mlir::succeeded(plain)) << reason;
    ASSERT_EQ(plain->inventory.groups.size(), 1U);
    EXPECT_EQ(plain->inventory.groups[0].kind, select::GateKind::gphase);
    EXPECT_EQ(plain->inventory.groups[0].controls, 0U);
    EXPECT_EQ(gatesOf(global->front()), std::vector<std::string>{"gphase"});
  }
}

// A global phase under a register's value (WalshSumDiagonal: a group's own phase under `which == g`) is one phase on
// the controls in force, the value's chain's last control among them, priced as written. Generator: q the lowest k of
// the row's 3 qubits (k = 1..3), every value q holds, under 0, 1 and 2 outer qubit tests, forwards and inverted, and
// inside another value test.
TEST_F(StepListKindsTest, AGlobalPhaseUnderARegistersValueIsOnePhaseOnItsChainsLastControlPricedAsWritten) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto outer = [](unsigned controls, author::ReversibleCircuit body) {
    if (controls == 0)
      return body;
    if (controls == 1)
      return author::controlled_by(column.qubits().bit(2) == 1, body);
    return author::controlled_by(column.qubits().bit(2) == 1 && column.qubits().bit(1) == 0, body);
  };
  int cases = 0;
  for (const unsigned controls : {0U, 1U, 2U})
    for (int k = 1; k <= 3; ++k)
      for (int v = 0; v < twoToThe(k); ++v)
        for (const bool inverted : {false, true}) {
          const std::string where = std::format("controls {} k {} v {} inverted {}", controls, k, v, inverted);
          const auto [lists, message] = build([&] {
            const auto under =
                outer(controls, author::controlled_by(author::row.qubits().lowest(author::Index(k)) == author::Index(v),
                                                      author::phase(2)));
            return inverted ? author::inverse(under) : under;
          });
          ASSERT_TRUE(mlir::succeeded(lists)) << message << where;
          EXPECT_EQ(pricedAgainstWritten(lists->front()), "") << where;
          // one phase gate on the outer tests' qubits and the chain's last control (the chain takes no other): a P on
          // the outer last test's qubit where there is one (a phase under qubit tests), else the phase on the chain's
          // control
          int phases = 0;
          for (const auto &gate : writtenGates(lists->front()))
            if (gate.starts_with("gphase") || gate.starts_with("p ")) {
              ++phases;
              EXPECT_EQ(std::count(gate.begin(), gate.end(), '=') + (gate.starts_with("p ") ? 1 : 0),
                        static_cast<long>(controls) + 1)
                  << gate << where;
            }
          EXPECT_EQ(phases, 1) << where;
          ++cases;
        }
  EXPECT_EQ(cases, 3 * 2 * (2 + 4 + 8));
  // Inside another value test: the phase on both chains' last controls.
  const auto [nested, message] = build([] {
    return author::controlled_by(
        author::row.qubits().lowest(author::Index(2)) == author::Index(1),
        author::controlled_by(column.qubits().from(author::Index(1)) == author::Index(2), author::phase(2)));
  });
  ASSERT_TRUE(mlir::succeeded(nested)) << message;
  EXPECT_EQ(pricedAgainstWritten(nested->front()), "");
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A value test of qubits decided empty is decided where the list is built: empty qubits hold 0
// alone, so the body runs with no control added for the value 0 and never for another; priced as written. Generator: q
// the lowest 0, 1 or 2 of the row's qubits, every value 0 .. 2^w (2^w: none q holds), two bodies (an X, a phase), under
// 0, 1 and 2 outer qubit tests.
TEST_F(StepListKindsTest, AValueTestOfEmptyQubitsIsDecidedAndPricedAsWritten) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto outer = [](unsigned controls, author::ReversibleCircuit body) {
    if (controls == 0)
      return body;
    if (controls == 1)
      return author::controlled_by(column.qubits().bit(2) == 1, body);
    return author::controlled_by(column.qubits().bit(2) == 1 && column.qubits().bit(1) == 0, body);
  };
  const std::vector<std::function<author::ReversibleCircuit()>> bodies{[] { return author::x(column.qubits().bit(0)); },
                                                                       [] { return author::phase(2); }};
  int cases = 0;
  for (const unsigned controls : {0U, 1U, 2U})
    for (int w = 0; w <= 2; ++w)
      for (int v = 0; v <= twoToThe(w); ++v)
        for (std::size_t b = 0; b < bodies.size(); ++b) {
          const std::string where = std::format("controls {} w {} v {} body {}", controls, w, v, b);
          const auto [lists, message] = build([&] {
            return outer(controls, author::controlled_by(
                                       author::row.qubits().lowest(author::Index(w)) == author::Index(v), bodies[b]()));
          });
          ASSERT_TRUE(mlir::succeeded(lists)) << message << where;
          // a value nonempty qubits cannot hold is priced as its body (8c) and written as nothing; empty ones decide
          if (v < twoToThe(w) || w == 0)
            EXPECT_EQ(pricedAgainstWritten(lists->front()), "") << where;
          if (w == 0) { // decided: the body alone for 0, nothing for 1
            const auto &root = lists->front().block(lists->front().root());
            bool tested = false;
            // NOLINTNEXTLINE(misc-no-recursion): the list's blocks nest finitely, as deep as the circuit was written
            const auto visit = [&](auto &&self, steps::BlockId block) -> void {
              for (const auto index : lists->front().block(block)) {
                const auto &step = lists->front().steps()[index];
                tested |= step.condition && !step.condition->tests.empty() &&
                          step.condition->tests.front().kind == steps::Test::Kind::equals;
                for (const auto nested : step.blocks)
                  self(self, nested);
              }
            };
            visit(visit, lists->front().root());
            EXPECT_FALSE(tested) << where;
            if (v == 1 && controls == 0)
              EXPECT_TRUE(root.empty()) << where;
          }
          ++cases;
        }
  EXPECT_EQ(cases, 3 * 2 * (2 + 3 + 5));
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// add(q, k) is q + k modulo q's size for any whole k: its price is the price of what the writer adds, k mod 2^w, at
// every width, alone and under one and two controls (a constant at or past 2^w, or at or below -2^w, was priced by its
// own bits and written by its residue's).
TEST_F(StepListKindsTest, AnAddOfAnyConstantIsPricedAsItsResidueIsWritten) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto outer = [](unsigned controls, author::ReversibleCircuit body) {
    if (controls == 0)
      return body;
    if (controls == 1)
      return author::controlled_by(column.qubits().bit(2) == 1, body);
    return author::controlled_by(column.qubits().bit(2) == 1 && column.qubits().bit(1) == 0, body);
  };
  int cases = 0;
  for (const unsigned controls : {0U, 1U, 2U})
    for (int w = 0; w <= 2; ++w) {
      const int size = twoToThe(w);
      for (const int k : {-2 * size - 3, -size - 1, -size, -1, 0, 1, size - 1, size, size + 1, 2 * size + 5}) {
        const std::string where = std::format("controls {} w {} k {}", controls, w, k);
        const auto [lists, message] = build([&] {
          return outer(controls, author::add(author::row.qubits().lowest(author::Index(w)), author::Index(k)));
        });
        ASSERT_TRUE(mlir::succeeded(lists)) << message << where;
        EXPECT_EQ(pricedAgainstWritten(lists->front()), "") << where;
        ++cases;
      }
    }
  EXPECT_EQ(cases, 3 * 3 * 10);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A state's table whose values are at least 0 by their form (a magnitude: a root, a size at least 0 on the domain,
// their products and sums) is prepared at every size: the sign the angles need is decided by the form where the
// enclosures cannot decide it (a parameter read: 1/2 · √L, the Walsh groups' amplitudes √w). Generator: tables of 1,
// 2 and 4 values drawn from such forms, whose angles equal those of the same table stated nonnegative; a value whose
// sign changes on the domain (b − 2 at b = 1, 3) is still refused, alone or as the upper value of a pair (a lower
// value's sign is the arccos's).
TEST_F(StepListKindsTest, ATablesValuesAtLeastZeroByTheirFormHaveDecidedSignsAtEverySize) {
  auto &x = *exact_;
  const auto size = [&](std::string_view text) {
    const auto poly = queries_->context().parse(text, math::Sort::index);
    EXPECT_TRUE(poly.has_value()) << text;
    return x.size(*poly);
  };
  const steps::Value b = size("b");
  const steps::Value half = x.quotient(number(1), number(2));
  const std::vector<steps::Value> forms = {x.sqrt(b),
                                           x.mul(half, x.sqrt(b)),
                                           x.mul(x.sqrt(number(2)), x.sqrt(b)),
                                           x.mul(number(3), x.sqrt(size("b - 1"))),
                                           b,
                                           x.add(x.sqrt(b), number(1)),
                                           x.sqrt(x.mul(number(2), size("2^b - 1")))};
  int tables = 0;
  for (const unsigned w : {0U, 1U, 2U})
    for (std::size_t first = 0; first < forms.size(); ++first) {
      std::vector<steps::Value> values;
      values.reserve(std::size_t{1} << w);
      for (std::size_t at = 0; at < (std::size_t{1} << w); ++at)
        values.push_back(forms[(first + 3 * at) % forms.size()]);
      const auto derived = circuit::tableStateAngles(x, w, values);
      ASSERT_TRUE(derived.has_value()) << derived.error() << " w " << w << " first " << first;
      const auto stated = circuit::tableStateAngles(x, w, values, true);
      ASSERT_TRUE(stated.has_value());
      EXPECT_EQ(derived->levels, stated->levels) << w << " " << first;
      EXPECT_FALSE(derived->negative);
      ++tables;
    }
  EXPECT_EQ(tables, 3 * 7);
  const steps::Value changes = x.sub(b, number(2));
  for (const auto &values : {std::vector<steps::Value>{changes}, std::vector<steps::Value>{number(1), changes}}) {
    const auto w = values.size() == 1 ? 0U : 1U;
    const auto refused = circuit::tableStateAngles(x, w, values);
    ASSERT_FALSE(refused.has_value()) << values.size();
    EXPECT_NE(refused.error().find("not decided"), std::string::npos) << refused.error();
  }
}

TEST_F(StepListKindsTest, AListEntryOfSizeZeroOpensAndDeclaresNothing) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto parameter = [&](std::string_view name) {
    auto formula =
        math::formula(exact_->formulas(), math::Formula{.op = math::FormulaOp::param, .name = std::string(name)});
    EXPECT_TRUE(formula.has_value());
    return exact_->scalar(*formula);
  };
  const steps::Value bMinusOne = exact_->sub(parameter("b"), number(1));
  // The list form: an entry decided 0 opens nothing (its swap and postselect write nothing); one that is 0 only at
  // some sizes is declared only where it is not 0. The single-register form declares its register even when empty.
  for (const bool decided : {true, false}) {
    const auto [lists, message] = build(
        [&] {
          const std::vector<author::Index> sizes{decided ? author::Index(0) : named_[0], author::Index(2)};
          return author::with_fresh_qubits(sizes, [&](const std::vector<author::Qubits> &fresh) {
            return author::sequence({author::swap(fresh[0], fresh[0]), author::x(fresh[1]),
                                     author::postselect_zero(fresh[0]), author::postselect_zero(fresh[1])});
          });
        },
        {}, {bMinusOne});
    ASSERT_TRUE(mlir::succeeded(lists)) << message;
    EXPECT_EQ(lists->front().fresh().size(), decided ? 1U : 2U);
    for (const std::int64_t b : {1, 2}) {
      math::Names names;
      names.params.insert_or_assign("b", math::Integer(b));
      std::string failed;
      std::size_t allocs = 0;
      const auto gates = writtenGates(lists->front(), names, &failed, &allocs);
      EXPECT_EQ(failed, "") << "b = " << b;
      // The fresh registers declared.
      EXPECT_EQ(allocs, decided || b == 1 ? 1U : 2U) << "b = " << b << (decided ? ", decided" : "");
      const std::string r = decided || b == 1 ? "r1" : "r2";
      EXPECT_EQ(llvm::count(gates, "x " + r + "[0]") + llvm::count(gates, "x " + r + "[1]"), 2) << "b = " << b;
    }
  }
  const auto [single, message] = build(
      [] { return author::with_fresh_qubits(0, [](author::Qubits fresh) { return author::postselect_zero(fresh); }); });
  ASSERT_TRUE(mlir::succeeded(single)) << message;
  EXPECT_EQ(single->front().fresh().size(), 1U);
  std::size_t allocs = 0;
  (void)writtenGates(single->front(), {}, nullptr, &allocs);
  EXPECT_EQ(allocs, 1U);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A kind that allocates one qubit where written and holds it (a modular adder's flag): the scope that encloses it
// postselects it.
mlir::LogicalResult writeHeld(steps::WriteContext &ctx, const steps::Step &) {
  ctx.hold(ctx.builder().alloc(1));
  return mlir::success();
}
const steps::StepKind held{.name = "held flag", .passes = 0, .write = writeHeld, .writtenWires = 0};

TEST_F(StepListKindsTest, AScopeClosesWhatItOpenedAndHeldInAllocationOrder) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto here = std::source_location::current();
  // Registers forms opened and storage a kind held, interleaved: postselected at the scope's end in allocation order,
  // after the input's transfer when the scope ends the list.
  const auto [interleaved, message] = build([] { return author::phase(0); }, {}, {},
                                            [&](steps::StepBuilder &b) {
                                              const auto first = b.beginScope(here);
                                              const auto one = b.open(number(1), here);
                                              b.emit(steps::Step{.kind = &steps::xGate, .wires = {one}});
                                              b.emit(steps::Step{.kind = &held});
                                              const auto two = b.open(number(2), here);
                                              b.emit(steps::Step{.kind = &steps::xGate, .wires = {two}});
                                              b.endScope(first, here);
                                            });
  ASSERT_TRUE(mlir::succeeded(interleaved)) << message;
  std::size_t allocs = 0;
  auto gates = writtenGates(interleaved->front(), {}, nullptr, &allocs);
  EXPECT_EQ(allocs, 3U);
  ASSERT_GE(gates.size(), 3U);
  EXPECT_EQ(std::vector<std::string>(gates.end() - 3, gates.end()),
            (std::vector<std::string>{"postselect r1", "postselect r2", "postselect r3"}));
  const auto transfer = llvm::find_if(gates, [](const std::string &gate) { return gate.starts_with("swap"); });
  EXPECT_LT(transfer - gates.begin(), static_cast<std::ptrdiff_t>(gates.size()) - 3);
  // The list form: an entry the body closes is postselected where closed; the others at the scope's end, in the
  // order opened; nested scopes close inner first. The single-register form's register left open stays open.
  const auto [listed, note] = build([] {
    return author::with_fresh_qubits(std::vector<author::Index>{1, 1, 1}, [](const std::vector<author::Qubits> &fresh) {
      return author::sequence(
          {author::postselect_zero(fresh[1]),
           author::with_fresh_qubits(std::vector<author::Index>{1},
                                     [](const std::vector<author::Qubits> &inner) { return author::x(inner[0]); }),
           author::with_fresh_qubits(1, [](author::Qubits single) { return author::x(single); })});
    });
  });
  ASSERT_TRUE(mlir::succeeded(listed)) << note;
  gates = writtenGates(listed->front());
  std::vector<std::string> postselects;
  llvm::copy_if(gates, std::back_inserter(postselects),
                [](const std::string &gate) { return gate.starts_with("postselect"); });
  EXPECT_EQ(postselects,
            (std::vector<std::string>{"postselect r2", "postselect r4", "postselect r1", "postselect r3"}));
  // Held outside every scope: postselected at the list's end.
  const auto [outside, reason] = build([] { return author::phase(0); }, {}, {},
                                       [&](steps::StepBuilder &b) { b.emit(steps::Step{.kind = &held}); });
  ASSERT_TRUE(mlir::succeeded(outside)) << reason;
  gates = writtenGates(outside->front());
  ASSERT_FALSE(gates.empty());
  EXPECT_EQ(gates.back(), "postselect r1");
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, AFreshRegisterMovedOntoUntouchedOutputQubitsIsThoseQubits) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto here = std::source_location::current();
  const auto output = [&](std::int64_t start, std::int64_t width) {
    return steps::Wires{.spans = {{.slot = steps::Slot::output(), .start = number(start), .width = number(width)}}};
  };
  const auto [lists, message] = build([] { return author::phase(0); }, {}, {},
                                      [&](steps::StepBuilder &b) {
                                        const auto two = b.open(number(2), here);
                                        b.emit(steps::Step{.kind = &steps::xGate, .wires = {two}});
                                        EXPECT_TRUE(b.takeAsOutput(two, output(0, 2)));
                                        EXPECT_FALSE(b.takeAsOutput(two, output(0, 2))) << "taken twice";
                                        const auto one = b.open(number(1), here);
                                        EXPECT_FALSE(b.takeAsOutput(one, output(1, 1))) << "overlaps a register taken";
                                        EXPECT_FALSE(b.takeAsOutput(one, output(2, 2))) << "not as wide";
                                        EXPECT_TRUE(b.takeAsOutput(one, output(2, 1)));
                                        const auto other = b.open(number(1), here);
                                        b.emit(steps::Step{.kind = &steps::xGate, .wires = {other}});
                                      });
  ASSERT_TRUE(mlir::succeeded(lists)) << message;
  const auto [price, why] = priced(lists->front());
  ASSERT_TRUE(mlir::succeeded(price)) << why;
  EXPECT_EQ(price->inventory.ancillas, number(1)) << "only the register not taken";
  std::size_t allocs = 0;
  const auto gates = writtenGates(lists->front(), {}, nullptr, &allocs);
  EXPECT_EQ(allocs, 1U);
  EXPECT_EQ(gates, (std::vector<std::string>{"x r0[0]", "x r0[1]", "x r1[0]", "postselect r1"}));
  // A step wrote the output: nothing is taken.
  const auto [written, note] = build([] { return author::phase(0); }, {}, {},
                                     [&](steps::StepBuilder &b) {
                                       b.emit(steps::Step{.kind = &steps::xGate, .wires = {output(0, 1)}});
                                       const auto fresh = b.open(number(1), here);
                                       EXPECT_FALSE(b.takeAsOutput(fresh, output(1, 1)));
                                     });
  ASSERT_TRUE(mlir::succeeded(written)) << note;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, AfterARelabelTheTermAndEverySliceOfItReadTheNewOrder) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto here = std::source_location::current();
  // row.qubits() relabelled to joined(fresh[0], its two low qubits): bit 0 is the fresh qubit, bit 2 the output's
  // qubit 1, whole the three of them; a slice whose place is not decided (a repeat's index) stops.
  for (const bool decided : {true, false}) {
    std::optional<author::Qubits> q;
    const auto [lists, message] = build(
        [&] {
          q.emplace(author::row.qubits());
          if (!decided)
            return author::repeat(author::Range(0, 3), [&](author::Index j) { return author::x(q->bit(j)); });
          return author::sequence({author::x(q->bit(0)), author::x(q->bit(2)), author::z(*q)});
        },
        {}, {},
        [&](steps::StepBuilder &b) {
          const auto fresh = b.open(number(1), here);
          steps::Wires now = fresh;
          now.spans.push_back({.slot = steps::Slot::output(), .start = number(0), .width = number(2)});
          b.relabel(author::detail::Access::id(*q), now, here);
        });
    if (!decided) {
      EXPECT_TRUE(mlir::failed(lists));
      continue;
    }
    ASSERT_TRUE(mlir::succeeded(lists)) << message;
    EXPECT_EQ(writtenGates(lists->front()),
              (std::vector<std::string>{"x r1[0]", "x r0[1]", "z r1[0]", "z r0[0]", "z r0[1]", "postselect r1"}));
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, APostselectBelowAnExactBoundComparesAllOfTheQubits) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  // q.in(Range(K)) on three qubits: one flag set by a comparator against K and postselected (no other form takes it);
  // nothing where K = 2^3.
  for (const int bound : {1, 3, 5, 7, 8}) {
    const auto [lists, message] =
        build([&] { return author::postselect(author::row.qubits().in(author::Range(bound))); });
    ASSERT_TRUE(mlir::succeeded(lists)) << message;
    const auto &list = lists->front();
    ASSERT_EQ(list.block(list.root()).size(), 1U);
    EXPECT_EQ(list.steps()[list.block(list.root()).front()].kind, &steps::belowBound);
    const auto [price, why] = priced(list);
    ASSERT_TRUE(mlir::succeeded(price)) << why;
    std::size_t allocs = 0;
    const auto gates = writtenGates(list, {}, nullptr, &allocs);
    // The flag (and the comparator's temporaries) where K < 8; nothing at K = 8.
    EXPECT_EQ(allocs == 0, bound == 8) << "K = " << bound;
    EXPECT_EQ(llvm::count_if(gates, [](const std::string &gate) { return gate.starts_with("postselect"); }),
              bound < 8 ? 1 : 0)
        << "K = " << bound;
    EXPECT_EQ(price->inventory.ancillas, number(bound < 8 ? 1 : 0)) << "K = " << bound;
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, AWholeComponentWithinItsOwnExtentIsItsPaddingReadByValue) {
  // Generator: three qubits split into components by each list of extents, every component spelled as
  // component(k) and as the plain slice that holds the same qubits, under every bound 1..8, written plain and
  // uncontrolled. The bound equal to the component's own extent: that component's padding (the flag hasPadding(K) =
  // paddingLemma of that extent, its groups tolerant where written uncontrolled), and no step at all where that extent
  // is exactly a power of 2 filling the component (the check does nothing); any other bound, the cut
  // below it. The written gates are the same either way (a flag where K is no power of 2; none where it is one).
  const std::vector<std::vector<int>> splits{{5}, {8}, {2, 3}, {3, 2}, {2, 2, 2}, {2, 3, 1}};
  int paddings = 0;
  int nothing = 0;
  for (const auto &split : splits) {
    llvm::SmallVector<steps::Value, 2> sizes;
    std::vector<int> widths;
    for (const int extent : split) {
      sizes.push_back(number(extent));
      widths.push_back(extent <= 1 ? 0 : 64 - __builtin_clzll(static_cast<unsigned long long>(extent - 1)));
    }
    for (std::size_t k = 0; k < split.size(); ++k) {
      if (widths[k] == 0)
        continue; // no qubit: nothing to postselect
      int below = 0;
      for (std::size_t after = k + 1; after < split.size(); ++after)
        below += widths[after];
      const int top = below + widths[k];
      std::vector<std::function<author::Qubits()>> spellings{
          [k] { return author::row.qubits().component(author::Index(static_cast<int>(k))); }};
      if (below == 0) // the lowest component: the lowest qubits
        spellings.push_back([&] { return author::row.qubits().lowest(author::Index(widths[k])); });
      if (top == 3) // the highest component: the qubits from its start
        spellings.push_back([below] { return author::row.qubits().from(author::Index(below)); });
      if (split.size() == 1) // the only component: the whole register
        spellings.push_back([] { return author::row.qubits(); });
      for (std::size_t spelled = 0; spelled < spellings.size(); ++spelled)
        for (int bound = 1; bound <= 8; ++bound)
          for (const bool plain : {true, false}) {
            const auto circuit = [&] {
              const auto cut = author::postselect(spellings[spelled]().in(author::Range(bound)));
              return plain ? cut : author::uncontrolled(cut);
            };
            const std::string where = "extents " + std::to_string(split.size()) + "/" + std::to_string(split[0]) +
                                      " component " + std::to_string(k) + " spelling " + std::to_string(spelled) +
                                      " K = " + std::to_string(bound) + (plain ? "" : " uncontrolled");
            extents_ = sizes;
            const auto [lists, message] = build(circuit);
            ASSERT_TRUE(mlir::succeeded(lists)) << message << where;
            const auto &list = lists->front();
            const bool padded = bound == split[k];
            const auto entries = static_cast<unsigned>(split[k]);
            if (padded && (entries & (entries - 1U)) == 0U) { // exactly 2^w on its w qubits: nothing
              EXPECT_TRUE(list.block(list.root()).empty()) << where;
              ++nothing;
            } else {
              ASSERT_EQ(list.block(list.root()).size(), 1U) << where;
              EXPECT_EQ(list.steps()[list.block(list.root()).front()].kind,
                        padded ? &steps::padding : &steps::belowBound)
                  << where;
              paddings += padded ? 1 : 0;
            }
            const auto [price, why] = priced(list);
            ASSERT_TRUE(mlir::succeeded(price)) << why << where;
            if (padded && !list.block(list.root()).empty()) {
              select::Inventory expected{
                  .width = price->inventory.width, .ancillas = number(0), .temporaries = number(0)};
              paddingLemma(*exact_, llvm::ArrayRef<steps::Value>{number(bound)}, expected, !plain);
              EXPECT_EQ(price->inventory.ancillas, expected.ancillas) << where;
              EXPECT_EQ(exact_->equals(price->inventory.temporaries, expected.temporaries), math::Truth::yes) << where;
              ASSERT_EQ(price->inventory.groups.size(), expected.groups.size()) << where;
              for (std::size_t g = 0; g < expected.groups.size(); ++g) {
                EXPECT_EQ(price->inventory.groups[g].count, expected.groups[g].count) << where;
                EXPECT_EQ(price->inventory.groups[g].tolerant, !plain) << where;
              }
            }
            const auto written = writtenGates(list);
            extents_.reset(); // the same qubits and bound with no coordinate extents: the cut below the bound
            const auto [cut, note] = build(circuit);
            if (spelled == 0) { // a component needs the extents
              EXPECT_TRUE(mlir::failed(cut)) << where;
              continue;
            }
            ASSERT_TRUE(mlir::succeeded(cut)) << note << where;
            EXPECT_EQ(cut->front().steps()[cut->front().block(cut->front().root()).front()].kind, &steps::belowBound)
                << where;
            if (list.block(list.root()).empty()) // the check does nothing: the cut on the same qubits writes no gate
              EXPECT_TRUE(writtenGates(cut->front()).empty()) << where;
            else
              EXPECT_EQ(writtenGates(cut->front()), written) << where;
          }
    }
  }
  // every component's spellings, plain and uncontrolled, at its own extent: 20 a padding (extents 5 and 3), 30 nothing
  // (extents 8, 2 and 4: exactly a power of 2 filling the component)
  EXPECT_EQ(paddings, 20);
  EXPECT_EQ(nothing, 30);
  // A symbolic extent: the flag is hasPadding of the extent as the reader gives it (the record's text).
  const auto rowExtents = queries_->extents(rows_);
  ASSERT_TRUE(mlir::succeeded(rowExtents));
  const steps::Value b = exact_->size(rowExtents->front());
  extents_ = llvm::SmallVector<steps::Value, 2>{b};
  const auto [lists, message] = build(
      [&] { return author::postselect(author::row.qubits().component(author::Index(0)).in(author::Range(named_[0]))); },
      {}, {b});
  ASSERT_TRUE(mlir::succeeded(lists)) << message;
  const auto &step = lists->front().steps()[lists->front().block(lists->front().root()).front()];
  EXPECT_EQ(step.kind, &steps::padding);
  ASSERT_EQ(step.values.size(), 1U);
  EXPECT_EQ(step.values.front(), b);
  const auto [price, why] = priced(lists->front());
  ASSERT_TRUE(mlir::succeeded(price)) << why;
  EXPECT_EQ(price->inventory.ancillas, circuit::hasPadding(*exact_, b));
  extents_.reset();
}

TEST_F(StepListKindsTest, AShapeOfExactlyPowersOfTwoFillingItsRegisterHasNoPaddingStep) {
  // phases-bits N: postselect(row.in(row.range())) and postselect(row.qubits().in(...))
  // emit no step where every extent is exactly a power of 2 (the form math spells w(2^e) = e by) and the register is as
  // wide as their widths: the check does nothing, and a padding step would put always-zero terms into every count's
  // text. Any other extents, or a register they do not fill, the padding step as before. Generator: lists of extents
  // on a register of 3 qubits (filling it or not), each spelled both ways, plain and uncontrolled; then a symbolic 2^b
  // on its b qubits (none) and on 3 (a step), and b on its w(b) qubits (a step).
  reader_rows_ = rows_;
  const auto runs = [&](const std::string &where) {
    int steps = -1;
    for (const bool onQubits : {false, true})
      for (const bool plain : {true, false}) {
        const auto [lists, message] = build([&] {
          const auto cut = author::postselect(onQubits ? author::row.qubits().in(author::row.range())
                                                       : author::row.in(author::row.range()));
          return plain ? cut : author::uncontrolled(cut);
        });
        EXPECT_TRUE(mlir::succeeded(lists)) << message << where;
        if (mlir::failed(lists))
          return -1;
        const auto &list = lists->front();
        const auto root = list.block(list.root());
        EXPECT_TRUE(root.empty() || (root.size() == 1 && list.steps()[root.front()].kind == &steps::padding)) << where;
        if (root.empty()) {
          const auto [price, why] = priced(list);
          EXPECT_TRUE(mlir::succeeded(price)) << why << where;
          if (mlir::succeeded(price))
            EXPECT_EQ(exact_->is_zero(price->inventory.ancillas), math::Truth::yes) << where;
          // nothing but what any empty list writes: the input moved onto the output (no step touches it), no flag
          std::size_t allocs = 0;
          for (const auto &gate : writtenGates(list, {}, nullptr, &allocs))
            EXPECT_EQ(gate.rfind("swap ", 0), 0U) << gate << where;
          EXPECT_EQ(allocs, 0U) << where;
        }
        const int now = static_cast<int>(root.size());
        EXPECT_TRUE(steps < 0 || steps == now) << where << ": the two spellings and both controls agree";
        steps = now;
      }
    return steps;
  };
  const std::vector<std::vector<int>> shapes{{8},    {2, 4}, {4, 2}, {2, 2, 2}, {1, 8}, {5},   {2, 3},
                                             {3, 2}, {6, 1}, {4},    {16},      {2, 2}, {7, 1}};
  int none = 0;
  for (const auto &shape : shapes) {
    llvm::SmallVector<steps::Value, 2> sizes;
    int width = 0;
    bool powers = true;
    std::string where = "extents";
    for (const int extent : shape) {
      sizes.push_back(number(extent));
      width += extent <= 1 ? 0 : 64 - __builtin_clzll(static_cast<unsigned long long>(extent - 1));
      powers = powers && (static_cast<unsigned>(extent) & (static_cast<unsigned>(extent) - 1U)) == 0U;
      where += " " + std::to_string(extent);
    }
    extents_ = sizes;
    const bool nothing = powers && width == 3;
    EXPECT_EQ(runs(where), nothing ? 0 : 1) << where;
    none += nothing ? 1 : 0;
  }
  EXPECT_EQ(none, 5); // 8; 2, 4; 4, 2; 2, 2, 2; 1, 8
  const auto power = queries_->context().parse("2^b", math::Sort::index);
  const auto plainB = queries_->context().parse("b", math::Sort::index);
  ASSERT_TRUE(power.has_value() && plainB.has_value());
  const steps::Value twoToB = exact_->size(*power);
  extents_ = llvm::SmallVector<steps::Value, 2>{twoToB};
  coordinate_width_ = exact_->width(twoToB);
  EXPECT_EQ(exact_->text(*coordinate_width_), "b");
  EXPECT_EQ(runs("2^b on b qubits"), 0);
  coordinate_width_ = number(3);
  EXPECT_EQ(runs("2^b on 3 qubits"), 1);
  const steps::Value b = exact_->size(*plainB);
  extents_ = llvm::SmallVector<steps::Value, 2>{b};
  coordinate_width_ = exact_->width(b);
  EXPECT_EQ(runs("b on w(b) qubits"), 1);
  coordinate_width_.reset();
  extents_.reset();
  reader_rows_.reset();
}

TEST_F(StepListKindsTest, UnderARegistersValueIsTheChainOfItsLiteralsAroundTheBodyUnderItsOneControl) {
  // controlled_by(q == v, body), the one block form (the blocks family's code tests, WalshSum's
  // groups): the chain [q = v] of q's literals computed and uncomputed under no control (w(q) - 1 ANDs, cancelling),
  // the body under its last control besides the controls in force. Generator: q the lowest k of the row's 3 qubits
  // (k = 1..3), every value 0 .. 2^k (2^k: no value q holds, nothing written), two bodies (the core x on a qubit,
  // arithmetic-maps' copy of a constant), under 0, 1 and 2 outer qubit literals and nested in another value test.
  using author::column;
  const auto outer = [](unsigned controls, author::ReversibleCircuit body) {
    if (controls == 0)
      return body;
    if (controls == 1)
      return author::controlled_by(column.qubits().bit(2) == 1, body);
    return author::controlled_by(column.qubits().bit(2) == 1 && column.qubits().bit(1) == 0, body);
  };
  const std::vector<std::function<author::ReversibleCircuit()>> bodies{
      [] { return author::x(column.qubits().bit(0)); },
      [] { return author::copy(author::Index(1), column.qubits().lowest(author::Index(1))); }};
  int cases = 0;
  for (const unsigned controls : {0U, 1U, 2U})
    for (int k = 1; k <= 3; ++k)
      for (int v = 0; v <= twoToThe(k); ++v)
        for (std::size_t b = 0; b < bodies.size(); ++b) {
          const std::string where = "controls " + std::to_string(controls) + " k " + std::to_string(k) + " v " +
                                    std::to_string(v) + " body " + std::to_string(b);
          const auto [lists, message] = build([&] {
            return outer(controls, author::controlled_by(
                                       author::row.qubits().lowest(author::Index(k)) == author::Index(v), bodies[b]()));
          });
          ASSERT_TRUE(mlir::succeeded(lists)) << message << where;
          const auto [price, why] = priced(lists->front());
          ASSERT_TRUE(mlir::succeeded(price)) << why << where;
          // the chain's ANDs (cancelling) and the body's one X under the outer controls and the chain's
          std::vector<select::GateGroup> groups;
          for (const auto &group : price->inventory.groups)
            if (exact_->is_zero(group.count) != math::Truth::yes)
              groups.push_back(group);
          ASSERT_EQ(groups.size(), k > 1 ? 2U : 1U) << where;
          if (k > 1) {
            EXPECT_EQ(groups[0].kind, select::GateKind::andGate) << where;
            EXPECT_EQ(groups[0].count, number(k - 1)) << where;
            EXPECT_TRUE(groups[0].cancels) << where;
          }
          EXPECT_EQ(groups.back().kind, select::GateKind::x) << where;
          EXPECT_EQ(groups.back().controls + groups.back().inForce, controls + 1) << where;
          EXPECT_EQ(groups.back().count, number(1)) << where;
          // written: the chain under no control, the X under the outer literals and the chain's last control, the
          // chain undone; nothing where v is no value of q
          const auto gates = writtenGates(lists->front());
          int ands = 0;
          int unands = 0;
          std::vector<std::string> xs;
          for (const auto &gate : gates) {
            ands += gate.starts_with("and ") ? 1 : 0;
            unands += gate.starts_with("unand ") ? 1 : 0;
            if (gate.starts_with("x "))
              xs.push_back(gate);
            if (gate.starts_with("and ") || gate.starts_with("unand "))
              EXPECT_EQ(gate.find("in["), std::string::npos) << gate << where; // no outer control on the chain
          }
          const bool holds = v < twoToThe(k);
          EXPECT_EQ(ands, holds ? k - 1 : 0) << where;
          EXPECT_EQ(unands, holds ? k - 1 : 0) << where;
          ASSERT_EQ(xs.size(), holds ? 1U : 0U) << where;
          if (holds) {
            const auto controlsOf = [](const std::string &gate) {
              const auto open = gate.find("ctrl(");
              return open == std::string::npos
                         ? 0
                         : 1 + std::count(gate.begin() + static_cast<std::ptrdiff_t>(open), gate.end(), ' ');
            };
            EXPECT_EQ(controlsOf(xs.front()), static_cast<long>(controls) + 1) << xs.front() << where;
          }
          ++cases;
        }
  EXPECT_EQ(cases, 3 * 2 * (3 + 5 + 9));
  // Nested: the inner chain is computed under no control either; the X under both chains' last controls.
  const auto [nested, message] = build([] {
    return author::controlled_by(author::row.qubits().lowest(author::Index(2)) == author::Index(1),
                                 author::controlled_by(column.qubits().from(author::Index(1)) == author::Index(2),
                                                       author::x(column.qubits().bit(0))));
  });
  ASSERT_TRUE(mlir::succeeded(nested)) << message;
  const auto [price, why] = priced(nested->front());
  ASSERT_TRUE(mlir::succeeded(price)) << why;
  const auto &groups = price->inventory.groups;
  ASSERT_EQ(groups.size(), 3U);
  EXPECT_TRUE(groups[0].cancels && groups[1].cancels);
  EXPECT_EQ(groups[2].kind, select::GateKind::x);
  EXPECT_EQ(groups[2].controls + groups[2].inForce, 2U);
  const auto gates = writtenGates(nested->front());
  const std::vector<std::string> expected{"and r1[0] ctrl(r0[0]=1 r0[1]=0)", "and r2[0] ctrl(in[1]=0 in[2]=1)",
                                          "x in[0] ctrl(r1[0]=1 r2[0]=1)", "unand r2[0] ctrl(in[1]=0 in[2]=1)",
                                          "unand r1[0] ctrl(r0[0]=1 r0[1]=0)"};
  EXPECT_EQ(gates, expected);
}

TEST_F(StepListKindsTest, AnInvertedRepeatKeepsItsOrderWhereItsIterationsCommute) {
  // Inverse(repeat(...)) keeps the forward order of the values where every span the body writes
  // moves by at least its width from one value to the next (s·j + c, |s| >= width), no two written spans share a
  // register and the body reads no register it writes (it may read others: the gather's x_k); else it runs them
  // downwards. Each case: the body, its range, whether the order is kept, the forward X targets.
  using author::column;
  using author::Index;
  struct Case {
    std::string what;
    int first, last;
    std::function<author::ReversibleCircuit(Index)> body;
    bool kept;
    std::vector<std::int64_t> forward;
  };
  const auto row = [] { return author::row.qubits(); };
  const std::vector<Case> cases{
      {.what = "one bit each",
       .first = 0,
       .last = 3,
       .body = [&](Index j) { return author::x(row().bit(j)); },
       .kept = true,
       .forward = {0, 1, 2}},
      {.what = "one bit each under a register read only",
       .first = 0,
       .last = 3,
       .body = [&](Index j) { return author::controlled_by(column.qubits().bit(0) == 1, author::x(row().bit(j))); },
       .kept = true,
       .forward = {0, 1, 2}},
      {.what = "every second bit",
       .first = 0,
       .last = 2,
       .body = [&](Index j) { return author::x(row().bit(j + j)); },
       .kept = true,
       .forward = {0, 2}},
      {.what = "one bit each under a value of another register",
       .first = 0,
       .last = 3,
       .body = [&](Index j) { return author::controlled_by(column.qubits() == Index(5), author::x(row().bit(j))); },
       .kept = true,
       .forward = {0, 1, 2}},
      {.what = "reading the register it writes",
       .first = 0,
       .last = 2,
       .body = [&](Index j) { return author::controlled_by(row().bit(0) == 1, author::x(row().bit(j + Index(1)))); },
       .kept = false,
       .forward = {1, 2}},
      // (each under its own control, so that no two X's in a row cancel where written)
      {.what = "two bits moving by one",
       .first = 0,
       .last = 2,
       .body =
           [&](Index j) {
             return author::controlled_by(column.qubits().bit(j) == 1, author::x(row().from(j).lowest(Index(2))));
           },
       .kept = false,
       .forward = {0, 1, 1, 2}},
      {.what = "the same bit each",
       .first = 0,
       .last = 3,
       .body =
           [&](Index j) { return author::controlled_by(column.qubits().bit(j) == 1, author::x(row().bit(Index(0)))); },
       .kept = false,
       .forward = {0, 0, 0}},
      {.what = "two writes in one register",
       .first = 0,
       .last = 1,
       .body = [&](Index j) { return author::sequence({author::x(row().bit(j)), author::x(row().bit(j + Index(2)))}); },
       .kept = false,
       .forward = {0, 2}},
  };
  for (const auto &c : cases) {
    const auto repeat = [&] { return author::repeat(author::Range(c.first, c.last), c.body); };
    const auto [forward, a] = build([&] { return author::Circuit(repeat()); });
    const auto [backward, b] = build([&] { return author::inverse(repeat()); });
    ASSERT_TRUE(mlir::succeeded(forward)) << a << c.what;
    ASSERT_TRUE(mlir::succeeded(backward)) << b << c.what;
    const auto &inverted = backward->front();
    EXPECT_EQ(inverted.steps()[inverted.block(inverted.root()).front()].inverse, !c.kept) << c.what;
    EXPECT_EQ(writtenXTargets(forward->front()), c.forward) << c.what;

    std::vector<std::int64_t> expected = c.forward;
    if (!c.kept) { // the values downwards, each iteration's own gates inverted in their order
      expected.clear();
      const std::size_t each = c.forward.size() / static_cast<std::size_t>(c.last - c.first);
      for (std::size_t at = c.forward.size(); at >= each; at -= each)
        for (std::size_t k = at - each; k < at; ++k)
          expected.push_back(c.forward[k]);
    }
    EXPECT_EQ(writtenXTargets(backward->front()), expected) << c.what;
  }
}

TEST_F(StepListKindsTest, AMoveIsTheOneFormOfItsVerbPricedSpanBySpan) {
  // On three input and three output qubits: each span of the source is priced where it lands. The input at its own
  // offset moves nothing (no group, exact: the transforms' moves); an input span moved off its offset is one swap a
  // qubit and a bound, but exact where a fresh span as wide as the shift sits below it (a shift); a fresh span is one
  // swap a qubit; a source cut to a narrower destination counts what lands; a narrower source is extended by a fresh
  // register opened by the form.
  struct Case {
    const char *what;
    std::function<author::Circuit()> circuit;
    int swaps;
    bool bound;
    std::size_t fresh;
  };
  const std::vector<Case> cases{
      {.what = "in place",
       .circuit = [] { return author::move(author::column.qubits(), author::row.qubits()); },
       .swaps = 0,
       .bound = false,
       .fresh = 0},
      {.what = "cut in place",
       .circuit = [] { return author::move(author::column.qubits(), author::row.qubits().lowest(author::Index(2))); },
       .swaps = 0,
       .bound = false,
       .fresh = 0},
      {.what = "moved down",
       .circuit =
           [] {
             return author::move(author::column.qubits().from(author::Index(1)),
                                 author::row.qubits().lowest(author::Index(2)));
           },
       .swaps = 2,
       .bound = true,
       .fresh = 0},
      {.what = "extended",
       .circuit = [] { return author::move(author::column.qubits().lowest(author::Index(2)), author::row.qubits()); },
       .swaps = 1,
       .bound = false,
       .fresh = 1},
      {.what = "shifted",
       .circuit =
           [] {
             return author::with_fresh_qubits(1, [](author::Qubits low) {
               return author::move(author::joined({low, author::column.qubits().lowest(author::Index(2))}),
                                   author::row.qubits());
             });
           },
       .swaps = 3,
       .bound = false,
       .fresh = 1},
  };
  for (const auto &[what, circuit, swaps, bound, fresh] : cases) {
    const auto [lists, message] = build(circuit);
    ASSERT_TRUE(mlir::succeeded(lists)) << message << what;
    const auto &list = lists->front();
    EXPECT_EQ(list.fresh().size(), fresh) << what;
    const auto moves =
        llvm::count_if(list.steps(), [](const steps::Step &step) { return step.kind == &steps::moveOnto; });
    EXPECT_EQ(moves, 1) << what;
    const auto [price, why] = priced(list);
    ASSERT_TRUE(mlir::succeeded(price)) << why << what;
    std::vector<steps::Value> counted;
    for (const auto &group : price->inventory.groups)
      if (group.kind == select::GateKind::swap)
        counted.push_back(group.count);
    if (swaps == 0) {
      EXPECT_TRUE(counted.empty()) << what;
    } else {
      ASSERT_EQ(counted.size(), 1U) << what;
      EXPECT_EQ(exact_->rational(counted.front()), std::optional(math::Rational(swaps))) << what;
    }
    EXPECT_EQ(price->claim.boundAtEverySize(), bound) << what;
  }
}

// ---- basis rotations ----

std::vector<TwoLevel> someRotations(math::ExactExprs &x) {
  return {{.at = 1, .bit = 0, .angle = x.number(math::Rational(1))},
          {.at = 2, .bit = 1, .angle = x.number(math::Rational(2))},
          {.at = 5, .bit = 2, .angle = x.number(math::Rational(3))}};
}

TEST_F(StepListKindsTest, ABasisIsItsRotationsInOrderAndInverseNegatedAndLastFirst) {
  const auto rotations = someRotations(*exact_);
  const auto basis = declaration::FoundValue::of(steps::BasisRotations{.rotations = rotations, .width = 3});
  const auto [forward, message] =
      build([&] { return author::circuit_of(matrices_.front(), column.qubits()); }, {basis});
  ASSERT_TRUE(mlir::succeeded(forward)) << message;
  // Backwards: circuit_of is a Circuit and inverse takes a ReversibleCircuit, so the inverse is asked of the builder.
  std::optional<steps::Term> basisTerm;
  const auto [backward, why] = build(
      [&] {
        basisTerm = author::detail::Access::id(author::circuit_of(matrices_.front(), column.qubits()));
        return author::sequence();
      },
      {basis}, {},
      [&](steps::StepBuilder &builder) { ASSERT_TRUE(mlir::succeeded(builder.interpretInverse(*basisTerm, false))); });
  ASSERT_TRUE(mlir::succeeded(backward)) << why;
  for (const auto *list : {&forward->front(), &backward->front()}) {
    ASSERT_EQ(list->block(list->root()).size(), 1U);
    EXPECT_EQ(list->steps()[list->block(list->root()).front()].kind, &steps::basisRotations);
  }
  // Priced by basesLemma: one rotation group each, two controls (the other qubits), the angle or its negation, in
  // order.
  for (const bool inverse : {false, true}) {
    const auto [price, reason] = priced(inverse ? backward->front() : forward->front());
    ASSERT_TRUE(mlir::succeeded(price)) << reason;
    ASSERT_EQ(price->inventory.groups.size(), rotations.size());
    for (std::size_t k = 0; k < rotations.size(); ++k) {
      EXPECT_EQ(price->inventory.groups[k].kind, select::GateKind::ry);
      EXPECT_EQ(price->inventory.groups[k].controls, 2U);
      EXPECT_EQ(price->inventory.groups[k].angle, inverse ? exact_->neg(rotations[k].angle) : rotations[k].angle);
    }
  }
  // Written: the rotations (each between the X gates that set its controls' polarity) are the same turns last first.
  const auto turns = [&](const steps::StepList &list) {
    std::vector<std::string> out;
    for (auto &gate : writtenGates(list))
      if (gate.starts_with("ry"))
        out.push_back(std::move(gate));
    return out;
  };
  auto forwardTurns = turns(forward->front());
  ASSERT_EQ(forwardTurns.size(), rotations.size());
  std::ranges::reverse(forwardTurns);
  EXPECT_EQ(turns(backward->front()), forwardTurns);
  // Under one control every group has it in force (select::controlled), none of the rotation's own.
  const auto [under, note] = build(
      [&] {
        return author::controlled_by(column.qubits().bit(2), author::circuit_of(matrices_.front(), column.qubits()));
      },
      {basis});
  ASSERT_TRUE(mlir::succeeded(under)) << note;
  const auto [price, reason] = priced(under->front());
  ASSERT_TRUE(mlir::succeeded(price)) << reason;
  for (const auto &group : price->inventory.groups) {
    EXPECT_EQ(group.controls, 2U);
    EXPECT_EQ(group.inForce, 1U);
  }
  // A matrix that holds no basis is the general form's: no admitted circuit here, so a stop that says so.
  const auto [none, stop] = build([&] { return author::circuit_of(matrices_.front(), column.qubits()); },
                                  {declaration::FoundValue::of(steps::UnitaryCompletion{})});
  EXPECT_TRUE(mlir::failed(none));
  EXPECT_NE(stop.find("no admitted circuit"), std::string::npos) << stop;
}

// A list is written in the one arena its values and its circuit's angles share: a lowering whose arena is not the
// circuit builder's is refused before any gate (an id of one arena read in the other is out of its range or another
// value: the inverse basis's negated angles came out of whatever the heap held, so the verdict hung on the tests run
// before). Every kind of list alike: one step, a block, an inverse, a fresh register.
TEST_F(StepListKindsTest, AListIsWrittenOnlyInTheArenaItsCircuitReadsAnglesIn) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto basis =
      declaration::FoundValue::of(steps::BasisRotations{.rotations = someRotations(*exact_), .width = 3});
  const auto unitary = [&] { return author::unitary_circuit_of(matrices_.front(), column.qubits()); };
  const std::vector<std::function<author::Circuit()>> shapes = {
      [&] { return unitary(); }, [&] { return author::controlled_by(column.qubits().bit(2), unitary()); },
      [&] { return author::sequence({author::inverse(unitary()), unitary()}); },
      [&] { return author::with_fresh_qubits(2, [](author::Qubits fresh) { return author::x(fresh.bit(0)); }); }};
  auto &dialect = MarbleDialect::of(program_->getContext());
  for (std::size_t at = 0; at < shapes.size(); ++at) {
    const auto [lists, message] = build(shapes[at], {basis});
    ASSERT_TRUE(mlir::succeeded(lists)) << at << ": " << message;
    math::ExactExprs other(queries_->context(), queries_->formulas());
    (void)dialect.setExact(&other);
    std::string failed;
    const auto gates = writtenGates(lists->front(), {}, &failed);
    (void)dialect.setExact(exact_.get());
    EXPECT_TRUE(gates.empty()) << at;
    EXPECT_NE(failed.find("arena of the circuit builder"), std::string::npos) << at << ": " << failed;
    // In the one arena the same list is written.
    EXPECT_FALSE(writtenGates(lists->front()).empty()) << at;
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// unitary_circuit_of: the word a basis is written with (inverse of it first, the middle, then the other basis).
TEST_F(StepListKindsTest, ABasisThenItsInverseLeavesTheIdentityAndThePairCostsTwiceTheSinglePrice) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto rotations = someRotations(*exact_);
  const auto basis = declaration::FoundValue::of(steps::BasisRotations{.rotations = rotations, .width = 3});
  const auto unitary = [&] { return author::unitary_circuit_of(matrices_.front(), column.qubits()); };
  const auto [single, message] = build([&] { return unitary(); }, {basis});
  ASSERT_TRUE(mlir::succeeded(single)) << message;
  ASSERT_EQ(single->front().block(single->front().root()).size(), 1U);
  EXPECT_EQ(single->front().steps()[single->front().block(single->front().root()).front()].kind,
            &steps::basisRotations);
  const auto [pair, why] = build([&] { return author::sequence({unitary(), author::inverse(unitary())}); }, {basis});
  ASSERT_TRUE(mlir::succeeded(pair)) << why;
  // The price of the pair is the single price and then the inverse's: twice the groups, the angles negated.
  const auto [once, onceWhy] = priced(single->front());
  const auto [twice, twiceWhy] = priced(pair->front());
  ASSERT_TRUE(mlir::succeeded(once)) << onceWhy;
  ASSERT_TRUE(mlir::succeeded(twice)) << twiceWhy;
  const auto &single_groups = once->inventory.groups;
  const auto &pair_groups = twice->inventory.groups;
  ASSERT_EQ(pair_groups.size(), 2 * single_groups.size());
  for (std::size_t k = 0; k < single_groups.size(); ++k) {
    EXPECT_EQ(pair_groups[k].kind, single_groups[k].kind);
    EXPECT_EQ(pair_groups[k].controls, single_groups[k].controls);
    EXPECT_EQ(pair_groups[k].count, single_groups[k].count);
    EXPECT_EQ(pair_groups[k].angle, single_groups[k].angle);
    ASSERT_TRUE(single_groups[k].angle.has_value());
    EXPECT_EQ(pair_groups[single_groups.size() + k].kind, single_groups[k].kind);
    EXPECT_EQ(pair_groups[single_groups.size() + k].controls, single_groups[k].controls);
    EXPECT_EQ(pair_groups[single_groups.size() + k].count, single_groups[k].count);
    EXPECT_EQ(pair_groups[single_groups.size() + k].angle, exact_->neg(*single_groups[k].angle));
  }
  // Written: the single basis is its turns, and the pair leaves the identity (each turn meets its inverse and the
  // builder cancels the two: no turn is left).
  const auto turns = [&](const steps::StepList &list) {
    std::vector<std::string> out;
    for (auto &gate : writtenGates(list))
      if (gate.starts_with("ry"))
        out.push_back(std::move(gate));
    return out;
  };
  EXPECT_EQ(turns(single->front()).size(), rotations.size());
  EXPECT_TRUE(turns(pair->front()).empty());
  // The shapes the headers write: the inverse of a basis and its shared head (written under no control in force), the
  // same under a control, a basis on a part of a register.
  const auto [shared, sharedWhy] = build(
      [&] {
        return author::controlled_by(
            column.qubits().bit(2),
            author::sequence({author::inverse(author::sequence({unitary(), author::uncontrolled(unitary())})),
                              author::sequence({unitary(), author::uncontrolled(unitary())})}));
      },
      {basis});
  ASSERT_TRUE(mlir::succeeded(shared)) << sharedWhy;
  const auto [sharedPrice, sharedPriceWhy] = priced(shared->front());
  ASSERT_TRUE(mlir::succeeded(sharedPrice)) << sharedPriceWhy;
  EXPECT_EQ(sharedPrice->inventory.groups.size(), 4 * rotations.size());
  EXPECT_TRUE(turns(shared->front()).empty());
  // A matrix that holds no basis is not a unitary's circuit under this verb: a stop naming the verb's form.
  const auto [none, stop] = build([&] { return unitary(); }, {declaration::FoundValue::of(steps::UnitaryCompletion{})});
  EXPECT_TRUE(mlir::failed(none));
  EXPECT_NE(stop.find("holds no basis"), std::string::npos) << stop;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, AlternativesAtTheRootAreOneListEachWithTheSubnormalizationWrittenBesideIt) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto once = [] { return author::Circuit(author::x(author::row.qubits())); };
  const auto twice = [] {
    return author::Circuit(author::sequence({author::x(author::row.qubits()), author::x(author::row.qubits())}));
  };
  // With subnormalizations: each circuit its own list, in order, each with its own value.
  const auto [written, message] = alternativesOf([&] {
    return author::alternatives(std::vector<author::Circuit>{once(), twice()},
                                std::vector<author::Formula>{author::Formula(2), author::Formula(5)});
  });
  ASSERT_TRUE(mlir::succeeded(written)) << message;
  ASSERT_EQ(written->size(), 2U);
  ASSERT_EQ((*written)[0].first.size(), 1U);
  ASSERT_EQ((*written)[1].first.size(), 1U);
  EXPECT_EQ((*written)[0].second, number(2));
  EXPECT_EQ((*written)[1].second, number(5));
  EXPECT_EQ(writtenXTargets((*written)[0].first.front()), (std::vector<std::int64_t>{0, 1, 2}));
  EXPECT_EQ(writtenXTargets((*written)[1].first.front()), (std::vector<std::int64_t>{0, 1, 2, 0, 1, 2}));
  // Without: the same lists, none written (the header's subnormalization() then).
  const auto [plain, why] =
      alternativesOf([&] { return author::alternatives(std::vector<author::Circuit>{once(), twice(), once()}); });
  ASSERT_TRUE(mlir::succeeded(plain)) << why;
  ASSERT_EQ(plain->size(), 3U);
  for (const auto &[lists, value] : *plain) {
    EXPECT_EQ(lists.size(), 1U);
    EXPECT_FALSE(value.has_value());
  }
  EXPECT_EQ((*plain)[0].first, (*written)[0].first);
  EXPECT_EQ((*plain)[1].first, (*written)[1].first);
  // Any other circuit: one alternative, none written.
  const auto [single, note] = alternativesOf(twice);
  ASSERT_TRUE(mlir::succeeded(single)) << note;
  ASSERT_EQ(single->size(), 1U);
  EXPECT_EQ((*single)[0].first, (*written)[1].first);
  EXPECT_FALSE((*single)[0].second.has_value());
  // Below the root: a stop.
  const auto [nested, reason] = alternativesOf([&] {
    return author::Circuit(author::sequence(
        {author::Circuit(author::alternatives(std::vector<author::Circuit>{once(), twice()})), once()}));
  });
  EXPECT_TRUE(mlir::failed(nested));
  EXPECT_NE(reason.find("alternatives"), std::string::npos) << reason;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, AStateUnderQubitControlsIsTheStateWithEveryGateUnderThem) {
  const auto state = [] {
    return author::ReversibleCircuit(author::prepare_state(author::uniform(author::Index(5)), author::row.qubits()));
  };
  // A written gate without the controls on the input's qubits (the outer ones here), and those controls in order.
  const auto split = [](const std::string &gate) {
    const auto at = gate.find(" ctrl(");
    if (at == std::string::npos)
      return std::pair(gate, std::string());
    std::string own, outer;
    const std::string inside = gate.substr(at + 6, gate.size() - at - 7);
    for (std::size_t from = 0; from < inside.size();) {
      const auto to = std::min(inside.find(' ', from), inside.size());
      const std::string token = inside.substr(from, to - from);
      auto &into = token.starts_with("in[") ? outer : own;
      into += (into.empty() ? "" : " ") + token;
      from = to + 1;
    }
    return std::pair(gate.substr(0, at) + (own.empty() ? "" : " ctrl(" + own + ")"), outer);
  };
  for (const bool inverted : {false, true}) {
    const auto body = [&] { return inverted ? author::inverse(state()) : state(); };
    const auto [plain, message] = build(body);
    ASSERT_TRUE(mlir::succeeded(plain)) << message;
    const auto [free, why] = priced(plain->front());
    ASSERT_TRUE(mlir::succeeded(free)) << why;
    const auto uncontrolled = writtenGates(plain->front());
    ASSERT_FALSE(uncontrolled.empty());
    for (const bool negated : {false, true}) {
      for (const unsigned controls : {1U, 2U}) {
        const auto [lists, note] = build([&] {
          const auto first = column.qubits().bit(0) == (negated ? 0 : 1);
          return controls == 1 ? author::controlled_by(first, body())
                               : author::controlled_by(first && column.qubits().bit(1) == 1, body());
        });
        ASSERT_TRUE(mlir::succeeded(lists)) << note;
        const auto [price, reason] = priced(lists->front());
        ASSERT_TRUE(mlir::succeeded(price)) << reason;
        // Priced as the state's groups, each under the controls.
        const auto expected = select::controlled(free->inventory, controls).groups;
        ASSERT_EQ(price->inventory.groups.size(), expected.size());
        for (std::size_t at = 0; at < expected.size(); ++at) {
          EXPECT_EQ(price->inventory.groups[at].kind, expected[at].kind);
          EXPECT_EQ(price->inventory.groups[at].controls, expected[at].controls);
          EXPECT_EQ(price->inventory.groups[at].inForce, expected[at].inForce);
          EXPECT_EQ(price->inventory.groups[at].inForce, free->inventory.groups[at].inForce + controls);
          EXPECT_EQ(price->inventory.groups[at].count, expected[at].count);
        }
        // Written as the state's own gates, each under the controls in order.
        const std::string outer = std::string("in[0]=") + (negated ? "0" : "1") + (controls == 2 ? " in[1]=1" : "");
        const auto gates = writtenGates(lists->front());
        ASSERT_EQ(gates.size(), uncontrolled.size());
        for (std::size_t at = 0; at < gates.size(); ++at) {
          const auto [own, taken] = split(gates[at]);
          EXPECT_EQ(own, uncontrolled[at]);
          EXPECT_EQ(taken, outer) << gates[at];
        }
      }
    }
  }
}

TEST_F(StepListKindsTest, AComponentOfACoordinatesQubitsIsItsSpanAboveTheComponentsAfterIt) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  // Three qubits holding components of extents 2, 3 and 1 (widths 1, 2, 0), the last lowest: component 0 is qubit 2,
  // component 1 qubits 0 and 1, component 2 no qubit; component 3 does not exist (a stop), nor does any component
  // where the reader gives no extents.
  extents_ = llvm::SmallVector<steps::Value, 2>{number(2), number(3), number(1)};
  const std::vector<std::vector<std::int64_t>> expected{{2}, {0, 1}, {}};
  for (int k = 0; k < 3; ++k)
    for (const bool rows : {true, false}) {
      const auto [lists, message] = build([&] {
        return author::x((rows ? author::row.qubits() : author::column.qubits()).component(author::Index(k)));
      });
      ASSERT_TRUE(mlir::succeeded(lists)) << message;
      const auto &list = lists->front();
      const auto &step = list.steps()[list.block(list.root()).front()];
      ASSERT_EQ(step.wires.front().spans.size(), 1U);
      EXPECT_EQ(step.wires.front().spans.front().slot, rows ? steps::Slot::output() : steps::Slot::input());
      if (rows)
        EXPECT_EQ(writtenXTargets(list), expected[k]) << "component " << k;
    }
  // Slices of a component read inside it; a component of a slice is no coordinate's (a stop).
  const auto [low, note] = build([] { return author::x(author::row.qubits().component(author::Index(1)).bit(1)); });
  ASSERT_TRUE(mlir::succeeded(low)) << note;
  EXPECT_EQ(writtenXTargets(low->front()), (std::vector<std::int64_t>{1}));
  for (const auto &circuit : std::vector<std::function<author::ReversibleCircuit()>>{
           [] { return author::x(author::row.qubits().component(author::Index(3))); },
           [] { return author::x(author::row.qubits().lowest(author::Index(2)).component(author::Index(0))); }}) {
    const auto [lists, message] = build(circuit);
    EXPECT_TRUE(mlir::failed(lists));
    EXPECT_NE(message.find("circuit steps"), std::string::npos) << message;
  }
  extents_.reset();
  const auto [none, why] = build([] { return author::x(author::row.qubits().component(author::Index(0))); });
  EXPECT_TRUE(mlir::failed(none)) << why;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, AValueReadAtPriceReadsTheMatchsFixedNames) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  // A program's const as a parameter of the exact value: read with the names the match fixed, a stop without them.
  const auto formula =
      math::formula(exact_->formulas(), math::Formula{.op = math::FormulaOp::param, .name = "fixed_c"});
  ASSERT_TRUE(formula);
  const steps::Value read = exact_->mul(number(2), exact_->scalar(*formula));
  const auto [lists, message] =
      build([] { return author::Circuit(author::sequence()); }, {}, {},
            [&](steps::StepBuilder &builder) { builder.emit(steps::Step{.kind = &readsAtPrice, .values = {read}}); });
  ASSERT_TRUE(mlir::succeeded(lists)) << message;
  for (const std::int64_t value : {0, 1, 5}) {
    math::Names fixed;
    fixed.params.insert_or_assign("fixed_c", math::Integer(value));
    const auto price = steps::price(lists->front(), *exact_, *queries_, steps::PriceMode::leaf, &fixed);
    ASSERT_TRUE(mlir::succeeded(price));
    ASSERT_EQ(price->inventory.groups.size(), 1U);
    EXPECT_EQ(price->inventory.groups.front().count, number(2 * value));
  }
  const auto [none, why] = priced(lists->front());
  EXPECT_TRUE(mlir::failed(none));
  EXPECT_NE(why.find("a value read at price is not a number of its binders"), std::string::npos) << why;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, ARepeatKeepsItsBodysQubitsOncePerValueAndNoneAtZero) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  // A padding (its flags kept beside the data, its comparator's temporaries) repeated 0 to 3 times: the flags count
  // times, the temporaries where the body runs; a count of 1 is the body's own price.
  reader_rows_ = rows_;
  const auto body = [] { return author::uncontrolled(author::postselect(author::row.in(author::row.range()))); };
  const auto [single, message] = build([&] { return author::Circuit(body()); });
  ASSERT_TRUE(mlir::succeeded(single)) << message;
  const auto [once, why] = priced(single->front());
  ASSERT_TRUE(mlir::succeeded(once)) << why;
  ASSERT_NE(exact_->is_zero(once->inventory.ancillas), math::Truth::yes); // b's flags: none only where b = 2^k
  for (const int count : {0, 1, 2, 3}) {
    const auto [lists, note] = build(
        [&] { return author::Circuit(author::repeat(author::Range(count), [&](author::Index) { return body(); })); });
    ASSERT_TRUE(mlir::succeeded(lists)) << note;
    const auto [price, reason] = priced(lists->front());
    ASSERT_TRUE(mlir::succeeded(price)) << reason;
    const auto same = [&](steps::Value a, steps::Value b) {
      return a == b || exact_->equals(a, b) == math::Truth::yes;
    };
    EXPECT_TRUE(same(price->inventory.ancillas, exact_->mul(number(count), once->inventory.ancillas)))
        << "count " << count << ": " << exact_->text(price->inventory.ancillas);
    EXPECT_TRUE(same(price->inventory.temporaries, count == 0 ? number(0) : once->inventory.temporaries))
        << "count " << count << ": " << exact_->text(price->inventory.temporaries);
  }
  reader_rows_.reset();
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, TheQubitsHoldingACoordinateAreItsQubitsComponentsAlike) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  // qubits_holding(row) and qubits_holding(column) are the coordinate's register, and their components are the
  // coordinate's components; q.value() is an Index with no exact value (a form reads it where it reads its formula).
  extents_ = llvm::SmallVector<steps::Value, 2>{number(2), number(3), number(1)};
  reader_rows_ = rows_;
  const auto stepWires = [&](const std::function<author::ReversibleCircuit()> &circuit) -> std::optional<steps::Wires> {
    const auto [lists, message] = build(circuit);
    if (mlir::failed(lists))
      return std::nullopt;
    const auto &list = lists->front();
    return list.steps()[list.block(list.root()).front()].wires.front();
  };
  for (const bool rows : {true, false}) {
    const auto coordinate = [rows] { return rows ? author::row.value() : author::column.value(); };
    const auto direct = [rows] { return rows ? author::row.qubits() : author::column.qubits(); };
    const auto whole = stepWires([&] { return author::x(author::qubits_holding(coordinate())); });
    ASSERT_TRUE(whole);
    const auto direct_wires = stepWires([&] { return author::x(direct()); });
    ASSERT_TRUE(direct_wires);
    EXPECT_EQ(*whole, *direct_wires);
    for (int k = 0; k < 3; ++k) {
      const auto part =
          stepWires([&] { return author::x(author::qubits_holding(coordinate()).component(author::Index(k))); });
      ASSERT_TRUE(part) << "component " << k;
      const auto direct_part = stepWires([&] { return author::x(direct().component(author::Index(k))); });
      ASSERT_TRUE(direct_part) << "component " << k;
      EXPECT_EQ(*part, *direct_part) << "component " << k;
    }
  }
  static_assert(std::is_same_v<decltype(author::row.qubits().value()), author::Index>);
  author::detail::Arena terms;
  const author::detail::DeclarationBuild declaration(terms);
  const author::Index holds = author::row.qubits().value();
  const std::map<std::size_t, declaration::FoundValue> found;
  Reader reader(terms, *exact_, found);
  steps::StepBuilder builder(reader, terms, *exact_, "test", number(3), number(3));
  EXPECT_FALSE(builder.value(author::detail::Access::id(holds)));
  extents_.reset();
  reader_rows_.reset();
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(StepListKindsTest, APhaseAKindAppendsTakesTheControlsInForce) {
  // The kind's phase under 0, 1 and 2 qubit controls (and written uncontrolled under 2): its X takes that many.
  for (const unsigned controls : {0U, 1U, 2U, 3U}) {
    const bool free = controls == 3; // under two controls, written without them
    author::detail::Arena terms;
    const author::detail::DeclarationBuild declaration(terms);
    const author::Circuit nothing = author::sequence();
    const std::map<std::size_t, declaration::FoundValue> found;
    Reader reader(terms, *exact_, found);
    steps::StepBuilder builder(reader, terms, *exact_, "test", number(3), number(3));
    steps::Step inner{.kind = &appendsAPhase, .keepOuterControls = !free};
    if (controls == 0) {
      builder.emit(inner);
    } else {
      const auto body = builder.block([&] {
        builder.emit(inner);
        return mlir::success();
      });
      ASSERT_TRUE(mlir::succeeded(body));
      steps::Condition condition;
      for (unsigned at = 0; at < std::min(controls, 2U); ++at)
        condition.tests.push_back(steps::Test{
            .kind = steps::Test::Kind::one,
            .wires = steps::Wires{.spans = {{.slot = steps::Slot::input(), .start = number(at), .width = number(1)}}}});
      builder.emit(steps::Step{.kind = &steps::controlled, .condition = condition, .blocks = {*body}});
    }
    auto lists = std::move(builder).finish(author::detail::Access::id(nothing));
    ASSERT_TRUE(mlir::succeeded(lists));
    const auto [price, why] = priced(lists->front());
    ASSERT_TRUE(mlir::succeeded(price)) << why;
    // The X wherever the inventory holds it: its groups (stretches: a phased inventory's flat groups) or a phase's.
    std::vector<select::GateGroup> xs;
    const auto collect = [&](const std::vector<select::GateGroup> &groups) {
      for (const auto &group : groups)
        if (group.kind == select::GateKind::x)
          xs.push_back(group);
    };
    collect(price->inventory.groups);
    if (xs.empty())
      for (const auto &phase : price->inventory.phases)
        collect(phase.groups);
    ASSERT_FALSE(xs.empty()) << "controls " << controls;
    for (const auto &x : xs) // the controls in force, as select::controlled puts them (its own: none)
      EXPECT_EQ(x.inForce, free ? 0U : controls) << "controls " << controls;
  }
}

// The qubits a kind keeps beside the data register (PriceContext::ancillas, pushed in its gates pass: a
// one-qubit LCU's ancilla) are kept whether the list is priced in passes or in stretches (a root step with blocks):
// the same step alone and under a repeat of one value keep the same qubits (stretches once dropped them, and
// lowering failed "keeps 1 qubits where its lemma counts 0").
TEST_F(StepListKindsTest, QubitsAKindKeepsCountInStretchesAsInPasses) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto lcu = [] {
    return author::circuit_of(
        author::matrix_of_entries({author::Formula(3), author::Formula(1), author::Formula(1), author::Formula(2)},
                                  author::Index(2)),
        column.qubits().slice(0, 1));
  };
  for (const bool underRepeat : {false, true}) {
    const auto [lists, message] = build([&] {
      return underRepeat ? author::Circuit(author::repeat(author::Range(0, 1), [&](author::Index) { return lcu(); }))
                         : author::Circuit(lcu());
    });
    ASSERT_TRUE(mlir::succeeded(lists)) << message;
    const auto [price, why] = priced(lists->front());
    ASSERT_TRUE(mlir::succeeded(price)) << why;
    EXPECT_EQ(exact_->rational(price->inventory.ancillas), math::Rational(1)) << (underRepeat ? "stretches" : "passes");
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::construct
