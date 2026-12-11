// Boolean tests of a coordinate computed into flag qubits (StepPredicates.h): the per-factor step of the predicate
// projection (CircuitPredicateProjection.cpp) under the verbs: the literals by comparators into the scratch, the
// conjunctions by temporary ANDs with De Morgan polarity, one CNOT from the answer into the flag, the ANDs undone in
// reverse and the literals compared again; the computations without the controls in force, the CNOT under them.

#include "Construct/StepPredicates.h"

#include <format>

#include "Construct/ComparisonParity.h"
#include "Construct/PredicatePlan.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Support/Check.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct::steps {
namespace {

using marble::declaration::detail::Sort;
using Answer = PredicatePlan::Answer;

constexpr std::uint8_t gatesPass = 1U << static_cast<unsigned>(PricePass::gates);
constexpr std::uint8_t everyPass =
    (1U << static_cast<unsigned>(PricePass::gates)) | (1U << static_cast<unsigned>(PricePass::grouped)) |
    (1U << static_cast<unsigned>(PricePass::exchanges)) | (1U << static_cast<unsigned>(PricePass::parts));

// The test and its plan: the literals (the comparisons in order), the conjunction steps placed on the scratch after
// them (each an AND of two answers, a disjunction by De Morgan), the answer; or the parity.
struct TestPlan {
  CoordinateTest test;
  PredicatePlan::Factor factor;
  friend bool operator==(const TestPlan &a, const TestPlan &b) { return a.test == b.test; }
};

const TestPlan &planOf(const Step &step) { return *static_cast<const TestPlan *>(step.payload.get()); }

bool samePlan(const void *a, const void *b) {
  return *static_cast<const TestPlan *>(a) == *static_cast<const TestPlan *>(b);
}

// The conjunction steps and the answer of the test's tree: each node's children (a child of the same connective, not
// negated, read as its parts) folded left by ANDs on fresh scratch bits, an `any` by De Morgan.
PredicatePlan::Factor placed(const CoordinateTest &test) {
  PredicatePlan::Factor factor;
  if (!test.parity.empty()) {
    ComparisonParity parity{.failsOnOdd = !test.holdsWhenOdd};
    for (const auto &bits : test.parity)
      parity.readings.push_back({.component = bits.axis, .position = bits.position, .mask = bits.mask});
    factor.parity = std::move(parity);
    return factor;
  }
  for (const auto &comparison : test.comparisons)
    factor.literals.push_back(
        Literal{.component = comparison.axis, .threshold = comparison.bound, .above = comparison.atLeast});
  using Kind = CoordinateTest::Node::Kind;
  const auto parts = [&](const CoordinateTest::Node &parent) {
    auto remaining = llvm::to_vector(llvm::reverse(parent.children));
    llvm::SmallVector<std::uint32_t> result;
    while (!remaining.empty()) {
      const auto index = remaining.pop_back_val();
      const auto &child = test.nodes[index];
      if (child.kind == parent.kind && !child.negated)
        llvm::append_range(remaining, llvm::reverse(child.children));
      else
        result.push_back(index);
    }
    return result;
  };
  const auto flip = [](Answer answer, bool negated) {
    answer.value = answer.value != negated;
    return answer;
  };
  using Frame = TraversalFrame<std::uint32_t, Answer>;
  factor.answer = Frame::run(test.root, [&](std::uint32_t index) -> Frame {
    const auto &node = test.nodes[index];
    if (node.kind == Kind::comparison)
      co_return flip(Answer{.bit = node.comparison, .value = test.comparisons[node.comparison].atLeast}, node.negated);
    const bool any = node.kind == Kind::any;
    const auto children = parts(node);
    auto result = flip(co_await children.front(), any);
    for (const auto child : llvm::ArrayRef(children).drop_front()) {
      const auto answer = flip(co_await child, any);
      const auto bit = factor.literals.size() + factor.conjunctions.size();
      factor.conjunctions.push_back({.left = result, .right = answer});
      result = {.bit = bit, .value = true};
    }
    co_return flip(result, any != node.negated);
  });
  return factor;
}

std::size_t scratchOf(const PredicatePlan::Factor &factor) {
  return factor.parity ? 1 : factor.literals.size() + factor.conjunctions.size();
}

// Two stages, as written: the comparators of the literals (computed and computed again: two each) or the parity's
// CNOTs (two each), and the ANDs, all cancelling (written without the controls in force), the ladders their
// temporaries; then one CNOT into the flag, which takes the controls in force (appendStages), the ladders given back.
mlir::LogicalResult priceTest(PriceContext &ctx, const Step &step, PricePass) {
  auto &exact = ctx.exact;
  const auto &plan = planOf(step);
  const auto extents = ctx.queries.extents(plan.test.shape);
  if (mlir::failed(extents))
    return mlir::failure();
  const auto zero = exact.number(math::Rational(0));
  const auto two = exact.number(math::Rational(2));
  select::Inventory checks{.width = ctx.inventory.width, .ancillas = zero, .temporaries = zero};
  if (plan.factor.parity) {
    checks.groups.push_back({.kind = select::GateKind::x,
                             .controls = 1,
                             .count = exact.mul(two, plan.factor.parity->operations(exact, *extents))});
  } else {
    llvm::SmallVector<Value, 2> ladders{zero};
    for (const auto &literal : plan.factor.literals) {
      const auto width = exact.width(exact.size((*extents)[literal.component]));
      ladders.push_back(comparatorLemma(exact, width, literal.threshold, two, checks));
    }
    checks.temporaries = exact.max(ladders);
    if (!plan.factor.conjunctions.empty())
      checks.groups.push_back(
          {.kind = select::GateKind::andGate,
           .count = exact.number(math::Rational(static_cast<std::int64_t>(plan.factor.conjunctions.size())))});
  }
  for (auto &group : checks.groups)
    group.cancels = true;
  select::Inventory flag{
      .groups = {{.kind = select::GateKind::x, .controls = 1, .count = exact.number(math::Rational(1))}},
      .width = ctx.inventory.width,
      .ancillas = zero,
      .temporaries = zero};
  std::vector<select::Inventory> stages;
  stages.push_back(std::move(checks));
  stages.push_back(std::move(flag));
  appendStages(ctx, std::move(stages));
  return mlir::success();
}

mlir::LogicalResult writeTest(WriteContext &ctx, const Step &step) {
  auto &builder = ctx.builder();
  const auto &plan = planOf(step);
  const auto &factor = plan.factor;
  MARBLE_CHECK(extents, extentsAt(ctx.lower, plan.test.shape));
  MARBLE_CHECK(data, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(held, ctx.qubits(step.wires[1]));
  MARBLE_CHECK(flag, ctx.qubits(step.wires[2]));
  if (flag->size() != 1 || held->size() < scratchOf(factor))
    return ctx.internalError(step,
                             "Compute a test into one flag qubit with scratch for its literals and conjunctions.");
  const auto parts = components(*data, *extents);
  std::vector<math::Integer> thresholds;
  for (const auto &literal : factor.literals) {
    MARBLE_CHECK(threshold, ctx.count(literal.threshold));
    thresholds.push_back(*threshold);
  }
  const auto control = [&](Answer answer) {
    return circuit::Control{.qubit = (*held)[answer.bit], .value = answer.value};
  };
  const auto compare = [&] {
    for (const auto [index, literal] : llvm::enumerate(factor.literals))
      circuit::compareAtLeast(builder, parts[literal.component], thresholds[index], (*held)[index]);
  };
  const auto toggleParity = [&] { factor.parity->toggle(builder, held->front(), parts); };
  {
    const circuit::CircuitBuilder::Uncontrolled none(builder);
    if (factor.parity) {
      toggleParity();
    } else {
      compare();
      for (const auto [index, conjunction] : llvm::enumerate(factor.conjunctions))
        builder.andGate((*held)[factor.literals.size() + index], control(conjunction.left), control(conjunction.right));
    }
  }
  const auto holds = factor.parity ? circuit::Control{.qubit = held->front(), .value = plan.test.holdsWhenOdd}
                                   : control(factor.answer);
  builder.x(flag->front(), {holds});
  {
    const circuit::CircuitBuilder::Uncontrolled none(builder);
    if (factor.parity) {
      toggleParity();
    } else {
      for (auto index = factor.conjunctions.size(); index-- > 0;) {
        const auto &conjunction = factor.conjunctions[index];
        builder.unand((*held)[factor.literals.size() + index], control(conjunction.left), control(conjunction.right));
      }
      compare();
    }
  }
  return mlir::success();
}

// The items' steps, unrolled: priced as written, one after another, and written as their block.
mlir::LogicalResult priceItems(PriceContext &ctx, const Step &step, PricePass pass) {
  return price_block_in_order(ctx, step.blocks.front(), pass, 0);
}

std::unique_ptr<BlockScope> enterItems(WriteContext &, const Step &) { return std::make_unique<BlockScope>(); }

mlir::LogicalResult writeNothing(WriteContext &ctx, const Step &step) {
  return ctx.internalError(step, "This step is written by the step writer.");
}

// Whether a term reads no qubit (a test of the coordinates and of exact values).
bool readsNoQubit(const StepBuilder &builder, Term term) {
  llvm::SmallVector<Term> pending{term};
  llvm::SmallDenseSet<std::size_t, 8> seen;
  while (!pending.empty()) {
    const auto next = pending.pop_back_val();
    if (!seen.insert(next.position).second)
      continue;
    const auto sort = builder.sortOf(next);
    if (sort == Sort::qubit || sort == Sort::qubits)
      return false;
    llvm::append_range(pending, builder.operands(next));
  }
  return true;
}

} // namespace

bool acceptsCoordinateTest(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  return parts.size() == 2 && builder.sortOf(parts[0]) == Sort::condition && readsNoQubit(builder, parts[0]);
}

mlir::LogicalResult emitCoordinateTest(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  auto test = builder.reader().coordinateTest(parts[0]);
  const auto flag = builder.wires(parts[1]);
  if (!test || !flag)
    return builder.stop(node, "compute of a test that is no Boolean test of a coordinate's comparisons");
  // A test decided on every value of the coordinate: the flag is toggled where it holds (one X), else left alone.
  if (test->decided) {
    if (*test->decided)
      builder.emit(Step{.kind = &xGate, .wires = {*flag}, .source = builder.sourceOf(node)});
    return mlir::success();
  }
  auto factor = placed(*test);
  const auto width = builder.exact().number(math::Rational(static_cast<std::int64_t>(scratchOf(factor))));
  const auto scratch = builder.scopeScratch(width, builder.sourceOf(node));
  if (!scratch)
    return builder.stop(node, "compute of a test outside a with_fresh_qubits scope");
  Wires data = test->wires;
  builder.emit(
      Step{.kind = &coordinateTestFlag,
           .wires = {std::move(data), *scratch, *flag},
           .payload = std::make_shared<const TestPlan>(TestPlan{.test = *std::move(test), .factor = std::move(factor)}),
           .source = builder.sourceOf(node)});
  return mlir::success();
}

bool acceptsComputesOfTests(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  return parts.size() == 3 && builder.verbOf(parts[2]) == Verb::computeInto && acceptsCoordinateTest(builder, parts[2]);
}

mlir::LogicalResult emitComputesOfTests(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto count = builder.reader().extent(parts[0]);
  const auto items = count ? builder.exact().rational(*count) : std::nullopt;
  if (!items || !items->is_integer() || items->sign() < 0)
    return builder.stop(node, "a repeat over a range whose number of items is not known where the list is built");
  const auto total = items->numerator().as_natural_at_most(UINT64_MAX);
  // One step per item where the list is built: the meter is charged for them first.
  if (!total || !builder.exact().context().spend_ops(math::SaturatingCount(*total), "unrolling a repeat of tests"))
    return builder.stop(node, "a repeat of tests over more items than the budget allows");
  MARBLE_CHECK(block, builder.block([&]() -> mlir::LogicalResult {
    for (std::uint64_t item = 0; item < *total; ++item) {
      if (!builder.reader().readAt(parts[1], builder.exact().number(math::Rational(math::Integer::from_natural(item)))))
        return builder.stop(node, "a repeat whose item the reader cannot read");
      MARBLE_CHECK_OK(emitCoordinateTest(builder, parts[2]));
    }
    return mlir::success();
  }));
  builder.emit(Step{.kind = &unrolledItems, .blocks = {*block}, .source = builder.sourceOf(node)});
  return mlir::success();
}

const StepKind coordinateTestFlag{.name = "compute a coordinate test into a flag",
                                  .passes = gatesPass,
                                  .price = priceTest,
                                  .write = writeTest,
                                  .samePayload = samePlan,
                                  .writtenWires = 0b110,
                                  .underControls = true};

const StepKind unrolledItems{.name = "items, unrolled",
                             .passes = everyPass,
                             .price = priceItems,
                             .write = writeNothing,
                             .enter = enterItems,
                             .writtenWires = 0,
                             .underControls = true};

} // namespace marble::construct::steps
