// Comparator values (ComparatorDiagonal.h): each circuit simulated against its
// diagonal and its lemma counted, α = |c|·max g checked, under a sum too (every gate controlled).

#include "CompileFixture.h"
#include "ReportText.h"

#include "Circuit/ComparisonBits.h"
#include "Construct/CircuitWords.h"
#include "Construct/StepList.h"

namespace marble::compile::testing {
namespace {

using Point = std::map<std::string, std::int64_t>;

// The step list's own checks of the verbs replace RegisterSequence's checks of misplaced steps: a postselect of
// anything but a whole fresh register, the inverse of a postselect inside a computation, and a verb no form takes are
// stops naming the header; the comparator's circuit becomes its steps in order, each computation priced once a pair.
class NumbersAndRegisters final : public construct::steps::OperandReader {
public:
  NumbersAndRegisters(const marble::declaration::detail::Arena &terms, math::ExactExprs &exact)
      : terms_(terms), exact_(exact) {}
  std::optional<construct::steps::Value> value(construct::steps::Term term) override {
    const auto *node = terms_.find(term);
    if (!node || node->operation != marble::declaration::detail::Operation::integer)
      return std::nullopt;
    return exact_.number(math::Rational(static_cast<std::int64_t>(node->literal.magnitude)));
  }
  std::optional<construct::steps::Wires> wires(construct::steps::Term term) override {
    const auto *node = terms_.find(term);
    if (!node || node->operation != marble::declaration::detail::Operation::qubits)
      return std::nullopt;
    const auto *side = terms_.find(terms_.operands(*node).front());
    const bool rows = side && side->operation == marble::declaration::detail::Operation::row;
    return construct::steps::Wires{
        .spans = {{.slot = rows ? construct::steps::Slot::output() : construct::steps::Slot::input(),
                   .start = exact_.number(math::Rational(0)),
                   .width = exact_.number(math::Rational(3))}}};
  }
  std::vector<construct::ChildCircuit> circuitsOf(construct::steps::Term) override { return {}; }
  std::optional<construct::StatePreparation> state(construct::steps::Term, const construct::steps::Wires &) override {
    return std::nullopt;
  }
  std::optional<ShapeType> shape(construct::steps::Term) override { return std::nullopt; }

private:
  const marble::declaration::detail::Arena &terms_;
  math::ExactExprs &exact_;
};

TEST(StepListTest, MisplacedStepsAreStopsAndTheComparatorBecomesItsSteps) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  namespace author = marble::declaration;
  namespace steps = construct::steps;
  math::Context context;
  math::Formulas formulas;
  math::ExactExprs exact(context, formulas);
  const auto three = exact.number(math::Rational(3));
  const auto build = [&](auto &&circuit) -> std::pair<mlir::FailureOr<std::vector<steps::StepList>>, std::string> {
    author::detail::Arena terms;
    const author::detail::DeclarationBuild declaration(terms);
    const author::Circuit term = std::forward<decltype(circuit)>(circuit)();
    NumbersAndRegisters reader(terms, exact);
    steps::StepBuilder builder(reader, terms, exact, "test", three, three);
    auto lists = std::move(builder).finish(author::detail::Access::id(term));
    std::string message = terms.issue() ? std::string(terms.issue()->message) : std::string();
    return std::pair(std::move(lists), std::move(message));
  };
  using author::column;
  const auto stops = [&](auto &&circuit, std::string_view construct) {
    const auto [lists, message] = build(std::forward<decltype(circuit)>(circuit));
    EXPECT_TRUE(mlir::failed(lists));
    EXPECT_NE(message.find("circuit steps: test: no step form takes"), std::string::npos) << message;
    EXPECT_NE(message.find(construct), std::string::npos) << message;
  };
  stops([] { return author::postselect_zero(column.qubits()); },
        "postselect_zero of qubits other than a whole fresh register");
  stops(
      [] {
        return author::with_fresh_qubits(1, [](author::Qubits flag) {
          return author::compute_use_uncompute(author::sequence({author::x(flag)}), author::postselect_zero(flag));
        });
      },
      "a step on a fresh register after its postselect_zero");
  stops(
      [] {
        return author::with_fresh_qubits(
            2, [](author::Qubits scratch) { return author::postselect_zero(scratch.lowest(1)); });
      },
      "postselect_zero of qubits other than a whole fresh register");

  const auto [lists, message] = build([] {
    return author::with_fresh_qubits(3, [](author::Qubits threshold) {
      return author::sequence(
          {author::compute_use_uncompute(
               author::sequence({author::copy(column.qubits(), threshold), author::add(threshold, 1)}),
               author::with_fresh_qubits(1,
                                         [&](author::Qubits flag) {
                                           return author::sequence({author::compute(threshold >= column.qubits(), flag),
                                                                    author::postselect_zero(flag)});
                                         })),
           author::postselect_zero(threshold)});
    });
  });
  ASSERT_TRUE(mlir::succeeded(lists)) << message;
  ASSERT_EQ(lists->size(), 1U);
  const auto &list = lists->front();
  std::vector<std::string_view> stepNames;
  std::vector<std::pair<bool, bool>> pairs;
  for (const auto index : list.block(list.root())) {
    stepNames.push_back(list.steps()[index].kind->name);
    pairs.emplace_back(list.steps()[index].pairedWithLater, list.steps()[index].pairedWithEarlier);
  }
  // Each with_fresh_qubits scope is bracketed by its scope steps (no gates).
  EXPECT_EQ(stepNames, (std::vector<std::string_view>{"fresh scope", "fresh register", "copy", "add constant",
                                                      "fresh scope", "fresh register", "compare into a flag",
                                                      "postselect zero", "end of a fresh scope", "add constant", "copy",
                                                      "postselect zero", "end of a fresh scope"}));
  EXPECT_EQ(pairs, (std::vector<std::pair<bool, bool>>{{false, false},
                                                       {false, false},
                                                       {true, false},
                                                       {true, false},
                                                       {false, false},
                                                       {false, false},
                                                       {false, false},
                                                       {false, false},
                                                       {false, false},
                                                       {false, true},
                                                       {false, true},
                                                       {false, false},
                                                       {false, false}}));
  EXPECT_TRUE(list.steps()[list.block(list.root())[9]].inverse);
  EXPECT_FALSE(list.touchesOutput());
  // The input's transfer goes before the trailing scope end.
  EXPECT_EQ(list.transferAt(), list.block(list.root()).size() - 1);

  // Rule 5: the inverse keeps the forward order of steps that do not depend on each other (two copies into disjoint
  // registers) and reverses those that do (an add after the copy into the same register).
  const auto [inverted, why] = build([] {
    return author::with_fresh_qubits(2, [](author::Qubits a) {
      return author::with_fresh_qubits(2, [&](author::Qubits b) {
        return author::compute_use_uncompute(
            author::sequence({author::copy(column.qubits().lowest(2), a), author::copy(column.qubits().lowest(2), b),
                              author::add(a, 1)}),
            author::sequence({author::swap(a, b)}));
      });
    });
  });
  ASSERT_TRUE(mlir::succeeded(inverted)) << why;
  std::vector<std::pair<std::string_view, std::uint16_t>> backwards;
  const auto &again = inverted->front();
  for (const auto index : again.block(again.root())) {
    const auto &step = again.steps()[index];
    if (step.pairedWithEarlier)
      backwards.emplace_back(step.kind->name, step.wires.back().spans.front().slot.id);
  }
  // a is slot 2, b slot 3: add on a first (it depends on a's copy), then the copies in their forward order.
  EXPECT_EQ(backwards,
            (std::vector<std::pair<std::string_view, std::uint16_t>>{{"add constant", 2}, {"copy", 2}, {"copy", 3}}));

  // A rotation under a qubit's control: one controlled step whose block holds the rotation.
  const auto [rotated, note] = build([] {
    return author::with_fresh_qubits(1, [](author::Qubits flag) {
      return author::controlled_by(column.qubits().bit(0), author::rotate_y(flag.bit(0), author::Formula(1)));
    });
  });
  ASSERT_TRUE(mlir::succeeded(rotated)) << note;
  const auto &controlledList = rotated->front();
  const auto root = controlledList.block(controlledList.root());
  ASSERT_EQ(root.size(), 4U); // the scope's begin, its register, the controlled step, the scope's end
  const auto &control = controlledList.steps()[root[2]];
  EXPECT_EQ(control.kind->name, std::string_view("controlled"));
  ASSERT_EQ(control.blocks.size(), 1U);
  EXPECT_EQ(controlledList.steps()[controlledList.block(control.blocks.front()).front()].kind->name,
            std::string_view("rotate about Y"));
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(ComparatorPlanTest, ComparisonBitsAgreeWithScanningTheWrittenBits) {
  using math::Integer;
  using math::power2;
  math::Context context;
  math::Formulas formulas;
  math::ExactExprs exact(context, formulas);
  const auto size = context.parse("N", math::Sort::index);
  ASSERT_TRUE(size);
  const auto threshold = exact.size(*size);
  EXPECT_FALSE(circuit::comparisonBits(1, Integer(0)));
  EXPECT_FALSE(circuit::comparisonBits(8, Integer(-1)));
  EXPECT_FALSE(circuit::comparisonBits(2, Integer(4)));
  for (const auto exponent : {1U, 2U, 4U, 8U, 16U, 32U, 64U, 100U}) {
    const auto width = exponent + 2;
    const auto symbolic = circuit::comparisonBits(exact, exact.number(math::Rational(width)), threshold);
    for (const auto &value : {power2(exponent), power2(exponent) + Integer(2), power2(exponent) - Integer(1)}) {
      const auto numeric = circuit::comparisonBits(width, value);
      ASSERT_TRUE(numeric);
      std::uint64_t first = 0;
      while (!math::bit(value, first)) {
        ++first;
      }
      std::uint64_t inverted = 0;
      for (auto i = first + 1; i < width; ++i) {
        inverted += static_cast<std::uint64_t>(!math::bit(value, i));
      }
      const math::Names names{.params = {{"N", value}}};
      EXPECT_EQ(numeric->first, first);
      EXPECT_EQ(numeric->combinations, width - 1 - first);
      EXPECT_EQ(numeric->invertedCombinations, inverted);
      EXPECT_EQ(exact.count(symbolic.first, names), Integer::from_natural(first));
      EXPECT_EQ(exact.count(symbolic.combinations, names), Integer::from_natural(width - 1 - first));
      EXPECT_EQ(exact.count(symbolic.invertedCombinations, names), Integer::from_natural(inverted));
      EXPECT_EQ(circuit::hasPadding(value), value != power2(first));
      EXPECT_EQ(exact.count(circuit::hasPadding(exact, threshold), names), Integer(value != power2(first)));
    }
  }
}

std::string program(const std::string &weight, const std::string &domain = "N >= 1") {
  return R"mb(marble.program ")mb" + domain + R"mb(" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * )mb" +
         weight + R"mb(">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
}

class ComparatorTest : public CompileFixture {
protected:
  // The comparator is tested alone: the scale split (4i + 5 as a comparator plus a constant, an LCU) is cheaper at N =
  // 2 and displaces it there (tests/test_scale_split.py has the split's own).
  void SetUp() override {
    withoutRules_ = {"side cut",    "bitwise brackets", "scale extraction", "diagonal factors",
                     "scale split", "Kronecker split",  "image extraction"};
  }

  void expectComparator(const std::string &text, std::int64_t n, const std::function<double(std::int64_t)> &g,
                        double alpha) {
    const Point at{{"N", n}};
    expectEncodesAt(text, at, {n}, {n}, [g](const Value &row, const Value &col) -> std::complex<double> {
      return row == col ? g(row[0]) : 0.0;
    });
    EXPECT_EQ(headline(text, at), "diagonal⟨comparator⟩") << text << " at N = " << n;
    Request request;
    request.lower = false;
    request.targets.push_back({{"N", std::to_string(n)}});
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    const std::unique_ptr<Compiled> &compiled = *c;
    ASSERT_FALSE(compiled->report().frontier.empty()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(compiled->report().frontier.front().alpha.decimal.front()), alpha, 1e-9) << text;
    EXPECT_TRUE(compiled->report().frontier.front().efficient) << text; // b > 0 too
  }
};

// (i + 1), and x + b, 2^s·x + b at sizes padded and not: α = max g = a·(N − 1) + b.
TEST_F(ComparatorTest, AffineValues) {
  for (const std::int64_t n : {1, 2, 3, 5, 8, 11}) {
    const auto nd = static_cast<double>(n);
    expectComparator(program("($i + 1)"), n, [](std::int64_t x) { return static_cast<double>(x + 1); }, nd);
    if (n > 1) { // at N = 1, g = x is 0: A = 0, no comparator
      expectComparator(program("$i"), n, [](std::int64_t x) { return static_cast<double>(x); }, nd - 1);
    }
    expectComparator(
        program("(2 * $i + 3)"), n, [](std::int64_t x) { return static_cast<double>((2 * x) + 3); },
        (2 * (nd - 1)) + 3);
    expectComparator(
        program("(4 * $i + 5)"), n, [](std::int64_t x) { return static_cast<double>((4 * x) + 5); },
        (4 * (nd - 1)) + 5);
  }
}

// Certified efficient at N = 2^100, b > 0 or not (the undo adder's 2^W − b, under an indicator whose
// growth was 2^W's, made the comparator not efficient with no blocker).
TEST_F(ComparatorTest, EfficientAtEverySize) {
  for (const std::string weight : {"($i + 1)", "$i", "(2 * $i + 3)", "(4 * $i + 5)"}) {
    Request request;
    request.lower = false;
    request.targets.push_back({{"N", "1267650600228229401496703205376"}});
    std::optional<std::unique_ptr<Compiled>> c = compile(program(weight), request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    const std::unique_ptr<Compiled> &compiled = *c;
    ASSERT_FALSE(compiled->report().frontier.empty()) << diagnostics_;
    EXPECT_EQ(compiled->report().frontier.front().realization, "diagonal⟨comparator⟩") << weight;
    EXPECT_TRUE(compiled->report().frontier.front().efficient) << weight;
  }
}

// c·g: α = |c|·A, arg c a global phase.
TEST_F(ComparatorTest, Weights) {
  for (const std::int64_t n : {3, 6}) {
    const auto nd = static_cast<double>(n);
    expectComparator(
        program("-2 * ($i + 1)"), n, [](std::int64_t x) { return -2.0 * static_cast<double>(x + 1); }, 2 * nd);
    expectEncodesAt(program("im * ($i + 2)"), {{"N", n}}, {n}, {n},
                    [](const Value &row, const Value &col) -> std::complex<double> {
                      return row == col ? std::complex<double>(0, static_cast<double>(row[0] + 2)) : 0.0;
                    });
  }
}

// Under a sum the generic controlled form controls every gate: the copy's CNOTs, the adders, U_A, the comparator.
TEST_F(ComparatorTest, UnderASum) {
  const std::string text = sumOf("[$i == $j] * ($i + 1)", "[$i == $j] * (2 * $i + 1)", R"("N")", R"("N")");
  for (const std::int64_t n : {2, 3, 5, 6}) {
    expectEncodesAt(text, {{"N", n}}, {n}, {n}, [](const Value &row, const Value &col) -> std::complex<double> {
      return row == col ? static_cast<double>((3 * row[0]) + 2) : 0.0;
    });
  }
}

// Not this class: a coefficient that is no power of 2 (a multiplier), a value that may be negative (signed), x².
TEST_F(ComparatorTest, NotComparators) {
  for (const std::string weight : {"(3 * $i + 1)", "($i - 2)", "($i * $i)"}) {
    EXPECT_NE(headline(program(weight), {{"N", 5}}), "diagonal⟨comparator⟩") << weight;
  }
}

} // namespace
} // namespace marble::compile::testing
