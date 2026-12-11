#include "Construct/StepList.h"

#include "marble/Circuit/Count.h"
#include "llvm/ADT/ScopeExit.h"

#include <cstdio>
#include <cstdlib>
#include <format>
#include <set>

#include <array>
#include <format>
#include <ranges>

#include "Construct/Arithmetic.h"
#include "Construct/RegisterCircuit.h"
#include "Construct/Registers.h"
#include "Construct/StepBases.h"
#include "Construct/StepFormsPhasesBits.h"
#include "Construct/StepFormsTransformsBases.h"
#include "Construct/Uniform.h"
#include "Select/Combinators.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Support/Check.h"
#include "marble/math/Denotation.h"
#include "marble/math/FormulaWalk.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::construct::steps {
namespace {

using circuit::Qubit;
using math::Integer;
using math::Rational;

constexpr std::uint8_t bit(PricePass pass) { return static_cast<std::uint8_t>(1U << static_cast<unsigned>(pass)); }

// The passes joined, each as `bit` writes it.
constexpr std::uint8_t bits(std::same_as<PricePass> auto... passes) {
  return static_cast<std::uint8_t>((0U | ... | (1U << static_cast<unsigned>(passes))));
}

Value number(math::ExactExprs &exact, std::int64_t value) { return exact.number(Rational(value)); }

bool planted(const Step &step) { return step.fault && compilerFault(*step.fault); }

const ShapeType &shapeOf(const Step &step) { return *static_cast<const ShapeType *>(step.payload.get()); }
const StatePreparation &stateOf(const Step &step) { return *static_cast<const StatePreparation *>(step.payload.get()); }

// ---- storage ----

// Where a register lives (SlotInfo::onOutput): its qubits that are the output's are no
// ancilla, and are opened on those output qubits.
const std::optional<SlotInfo::OnOutput> &onOutputOf(const StepList &list, const Step &step) {
  static const std::optional<SlotInfo::OnOutput> none;
  const auto opened = static_cast<std::size_t>(step.slot->id) - 2;
  return step.slot->id >= 2 && opened < list.fresh().size() ? list.fresh()[opened].onOutput : none;
}

mlir::LogicalResult priceAllocate(PriceContext &ctx, const Step &step, PricePass) {
  const auto &on = onOutputOf(ctx.list, step);
  if (!on)
    ctx.ancillas.push_back(step.values.front());
  else if (!on->whole)
    ctx.ancillas.push_back(ctx.exact.sub(step.values.front(), on->count));
  return mlir::success();
}

mlir::LogicalResult writeAllocate(WriteContext &ctx, const Step &step) {
  const Value width = step.values.front();
  if (const auto &on = onOutputOf(ctx.list, step); on && on->whole) {
    // The output's own qubits from `at`: allocated there, never postselected.
    MARBLE_CHECK(first, ctx.count(on->at));
    MARBLE_CHECK(count, ctx.count(width));
    const auto &output = ctx.registers[Slot::output().id];
    // No qubit at this size (a width that is 0 here): no register, and where it would start says nothing.
    if (count->is_zero()) {
      ctx.storage[step.slot->id] = mlir::Value();
      ctx.registers[step.slot->id].clear();
      return mlir::success();
    }
    const auto from = first->as_natural_at_most(output.size());
    const auto size = count->as_natural_at_most(output.size());
    if (!from || !size || *from + *size > output.size())
      return ctx.internalError(step, std::format("A register taken as the output must fit it: {} qubits from {} "
                                                 "of an output of {}.",
                                                 count->text(), first->text(), output.size()));
    ctx.storage[step.slot->id] = mlir::Value();
    ctx.registers[step.slot->id].assign(output.begin() + static_cast<std::ptrdiff_t>(*from),
                                        output.begin() + static_cast<std::ptrdiff_t>(*from + *size));
    return mlir::success();
  }
  unsigned qubits = 0;
  // A register like the input or the output has their width where written.
  if (width == ctx.list.outputWidth()) {
    qubits = static_cast<unsigned>(ctx.registers[Slot::output().id].size());
  } else if (width == ctx.list.inputWidth()) {
    qubits = static_cast<unsigned>(ctx.registers[Slot::input().id].size());
  } else {
    MARBLE_CHECK(count, ctx.count(width));
    MARBLE_CHECK(narrowed, registerWidthIfRepresentable(ctx.builder(), *count));
    qubits = *narrowed;
  }
  const auto slot = step.slot->id;
  if (ctx.registers.size() <= slot) {
    ctx.registers.resize(slot + 1);
    ctx.storage.resize(slot + 1);
  }
  // A register of width 0 is allocated as an empty register, except an entry of with_fresh_qubits' list form, which
  // declares nothing (SlotInfo::listEntry).
  if (qubits == 0 && ctx.list.fresh()[slot - 2].listEntry) {
    ctx.storage[slot] = mlir::Value();
    ctx.registers[slot].clear();
    return mlir::success();
  }
  // Its qubits [from, from + count) are the output's from `at` (SlotInfo::onOutput): only
  // the others are allocated (and postselected or held as the register is).
  std::size_t from = qubits;
  std::size_t placed = 0;
  std::size_t at = 0;
  // A placement written for every size may place nothing at this one (its count 0 here: a register no wider than the
  // input it extends): then no qubit of it is the output's, and where it would start says nothing.
  const auto placesHere = [&]() -> mlir::FailureOr<bool> {
    const auto &on = onOutputOf(ctx.list, step);
    if (!on)
      return false;
    MARBLE_CHECK(count, ctx.count(on->count));
    return count->sign() > 0;
  };
  MARBLE_CHECK(places, placesHere());
  if (const auto &on = onOutputOf(ctx.list, step); on && *places) {
    MARBLE_CHECK(first, ctx.count(on->from));
    MARBLE_CHECK(count, ctx.count(on->count));
    MARBLE_CHECK(onto, ctx.count(on->at));
    const auto &output = ctx.registers[Slot::output().id];
    const auto start = first->as_natural_at_most(qubits);
    const auto size = count->as_natural_at_most(qubits);
    const auto position = onto->as_natural_at_most(output.size());
    if (!start || !size || !position || *start + *size > qubits || *position + *size > output.size()) {
      static std::set<std::string> kept;
      return ctx.internalError(
          step, *kept.insert(std::format(
                                 "The qubits of a register placed on the output must fit both: from {} count {} "
                                 "at {} (as written: {}, {}, {}); the register has {}, the output {}.",
                                 start ? std::to_string(*start) : "?", size ? std::to_string(*size) : "?",
                                 position ? std::to_string(*position) : "?", ctx.lower.exact.text(on->from),
                                 ctx.lower.exact.text(on->count), ctx.lower.exact.text(on->at), qubits, output.size()))
                     .first);
    }
    from = *start;
    placed = *size;
    at = *position;
  }
  llvm::SmallVector<circuit::Qubit, 0> allocated;
  ctx.storage[slot] = mlir::Value();
  if (qubits > placed || placed == 0) {
    ctx.storage[slot] = ctx.builder().alloc(qubits - static_cast<unsigned>(placed));
    llvm::append_range(allocated, circuit::CircuitBuilder::qubits(ctx.storage[slot]));
  }
  const auto &output = ctx.registers[Slot::output().id];
  auto &qubitsOf = ctx.registers[slot];
  qubitsOf.assign(allocated.begin(), allocated.begin() + static_cast<std::ptrdiff_t>(std::min(from, allocated.size())));
  qubitsOf.append(output.begin() + static_cast<std::ptrdiff_t>(at),
                  output.begin() + static_cast<std::ptrdiff_t>(at + placed));
  qubitsOf.append(allocated.begin() + static_cast<std::ptrdiff_t>(std::min(from, allocated.size())), allocated.end());
  if (ctx.storage[slot])
    ctx.opened.push_back({.storage = ctx.storage[slot], .slot = step.slot});
  return mlir::success();
}

// A relabelling writes nothing: the steps after it were built on the qubits it names.
mlir::LogicalResult writeRelabel(WriteContext &, const Step &) { return mlir::success(); }

// ---- scopes ----

mlir::LogicalResult writeScopeBegin(WriteContext &ctx, const Step &) {
  ctx.scopes.push_back(ctx.opened.size());
  return mlir::success();
}

// The scope's registers the steps left open (the step's wires) and the storage held in it, in allocation order.
mlir::LogicalResult writeScopeEnd(WriteContext &ctx, const Step &step) {
  const std::size_t from = ctx.scopes.empty() ? 0 : ctx.scopes.pop_back_val();
  const auto closes = [&](Slot slot) {
    return llvm::any_of(step.wires, [&](const Wires &wires) { return wires.spans.front().slot == slot; });
  };
  for (std::size_t at = from; at < ctx.opened.size(); ++at) {
    const auto &opened = ctx.opened[at];
    if (opened.storage && (!opened.slot || closes(*opened.slot))) {
      ctx.builder().postselect(opened.storage);
      if (opened.slot)
        ctx.storage[opened.slot->id] = mlir::Value();
    }
  }
  ctx.opened.resize(std::min(from, ctx.opened.size()));
  return mlir::success();
}

mlir::LogicalResult writePostselectZero(WriteContext &ctx, const Step &step) {
  const auto slot = step.slot->id;
  if (slot >= ctx.storage.size())
    return ctx.internalError(step, "Postselect a fresh register after it is opened.");
  if (ctx.storage[slot])
    ctx.builder().postselect(ctx.storage[slot]);
  return mlir::success();
}

// ---- gates ----

// Padding flags of a shape (the payload), or of one component of a coordinate (values[0] its extent, wires[0] its
// qubits); tolerant (Inventory.h: the square sums' branch controls do not reach them) where written
// `uncontrolled(postselect(...))`.
mlir::LogicalResult pricePadding(PriceContext &ctx, const Step &step, PricePass) {
  if (step.payload)
    MARBLE_CHECK_OK(paddingLemma(ctx.exact, ctx.queries, shapeOf(step), ctx.inventory, ctx.controls.outerOff));
  else
    paddingLemma(ctx.exact, llvm::ArrayRef<Value>(step.values), ctx.inventory, ctx.controls.outerOff);
  ctx.workspace.push_back(ctx.inventory.temporaries);
  return mlir::success();
}

mlir::LogicalResult writePadding(WriteContext &ctx, const Step &step) {
  std::vector<Integer> extents;
  if (step.payload) {
    MARBLE_CHECK(shape, extentsAt(ctx.lower, shapeOf(step)));
    extents = *std::move(shape);
  } else {
    for (const Value size : step.values) {
      MARBLE_CHECK(extent, ctx.count(size));
      extents.push_back(*std::move(extent));
    }
  }
  MARBLE_CHECK(qubits, ctx.qubits(step.wires.front()));
  paddingFlags(ctx.lower, *qubits, extents, ctx.controls.outerOff);
  return mlir::success();
}

// Every qubit the list keeps beside the data so far: the inventory's ancillas and each step's.
Value heldSoFar(PriceContext &ctx) {
  llvm::SmallVector<Value, 4> held{ctx.inventory.ancillas};
  llvm::append_range(held, ctx.ancillas);
  return ctx.exact.add(held);
}

// postselect(q.in(Range(0, K))) : flagAtLeast, a flag set by a
// comparator against K and postselected 0, nothing where K = 2^|q|.
mlir::LogicalResult writeBelow(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(qubits, ctx.qubits(step.wires.front()));
  MARBLE_CHECK(bound, ctx.count(step.values.front()));
  if (*bound < math::power2(qubits->size()))
    flagAtLeast(ctx.builder(), *qubits, *bound);
  return mlir::success();
}

// Today's price of that flag: the comparator's lemma for the codes at or above K, its flag an ancilla where any are;
// beside a transform in phases (an odd modulus's stretches) a phase of its own holding every qubit kept so far, as
// the price runs the flag alongside it.
mlir::LogicalResult priceBelow(PriceContext &ctx, const Step &step, PricePass) {
  math::ExactExprs &x = ctx.exact;
  const Value width = ctx.width(step.wires.front());
  const Value k = step.values.front();
  const Value flagged = x.positive(x.sub(x.pow(x.number(Rational(2)), width), k));
  const std::size_t first = ctx.inventory.groups.size();
  select::Inventory flag{
      .groups = {}, .width = ctx.inventory.width, .ancillas = flagged, .temporaries = x.number(Rational(0))};
  flag.temporaries = comparatorLemma(x, width, k, flagged, flag);
  llvm::append_range(ctx.inventory.groups, flag.groups);
  ctx.workspace.push_back(flag.temporaries);
  ctx.ancillas.push_back(flagged);
  if (!ctx.inventory.phases.empty()) {
    flag.groups.assign(ctx.inventory.groups.begin() + static_cast<std::ptrdiff_t>(first), ctx.inventory.groups.end());
    flag.ancillas = heldSoFar(ctx);
    select::appendPhase(ctx.inventory, std::move(flag));
  }
  return mlir::success();
}

mlir::LogicalResult priceCopy(PriceContext &ctx, const Step &step, PricePass) {
  if (step.pairedWithEarlier)
    return mlir::success();
  const Value width = ctx.width(step.wires.front());
  ctx.inventory.groups.push_back(
      select::GateGroup{.kind = select::GateKind::x,
                        .controls = 1,
                        .count = step.pairedWithLater ? ctx.exact.mul(number(ctx.exact, 2), width) : width});
  return mlir::success();
}

mlir::LogicalResult writeCopy(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(from, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(to, ctx.qubits(step.wires[1]));
  if (from->size() != to->size())
    return ctx.internalError(step, std::format("Copy {} qubits onto as many, not {}", from->size(), to->size()));
  for (const auto [control, target] : llvm::zip_equal(*from, *to))
    ctx.builder().x(target, {circuit::Control{.qubit = control, .value = true}});
  return mlir::success();
}

mlir::LogicalResult priceAddConstant(PriceContext &ctx, const Step &step, PricePass) {
  if (step.pairedWithEarlier)
    return mlir::success();
  auto &exact = ctx.exact;
  const Value one = number(exact, 1);
  const Value two = number(exact, 2);
  const Value width = ctx.width(step.wires.front());
  // the constant on [0, 2^w), as the writer adds it: where the constant and the width are numbers, k mod 2^w for any
  // k; where one reads a size, a constant within (-2^w, 2^w), a negative one (x - k, written -k) the add of 2^w - k
  const Value written = step.values.front();
  Value constant = exact.add(written, exact.mul(exact.pow(two, width), exact.positive(exact.neg(written))));
  if (const auto k = exact.rational(written), w = exact.rational(width);
      k && w && k->is_integer() && w->is_integer() && w->numerator().sign() >= 0) {
    if (const auto bits = w->numerator().as_natural_at_most(ctx.queries.context().budget().number_bits))
      constant = exact.number(
          math::Rational(math::denotation::mod(k->numerator(), math::power2(static_cast<unsigned>(*bits)))));
  }
  if (ctx.controls.count > 0) {
    // Under controls (the body of a controlled step): the adder that takes the controls in force folded into one
    // (circuit::addConstantUnder), each add a stretch of its own, which takes the controls as an appended phase does.
    const Value zero = number(exact, 0);
    const auto under = [&](Value k) {
      select::Inventory stretch{.width = zero, .ancillas = zero, .temporaries = zero};
      // the gadget folds the controls in force, or takes its gates under them, whichever has fewer ANDs
      // (adderUnderLemma's forms, read from the controls each group has in force)
      stretch.beside = adderUnderLemma(exact, width, k, 0, one, stretch);
      ctx.ancillas.push_back(stretch.ancillas);
      stretch.ancillas = zero;
      // its gates under the controls in force (the totals), and the stretch itself for the peak, which takes the
      // controls where the step is priced (priceStep: a phase a kind appends whole), each once
      llvm::append_range(ctx.inventory.groups, select::controlled(stretch, ctx.controls.count).groups);
      if (stretch.beside)
        ctx.inventory.beside =
            ctx.inventory.beside ? exact.max(*ctx.inventory.beside, *stretch.beside) : stretch.beside;
      select::appendPhase(ctx.inventory, std::move(stretch));
    };
    under(constant);
    if (step.pairedWithLater)
      under(exact.mul(exact.sub(exact.pow(two, width), constant), exact.positive(constant)));
    return mlir::success();
  }
  const Value forward = adderLemma(exact, width, constant, one, ctx.inventory);
  ctx.workspace.push_back(forward);
  if (step.pairedWithLater) {
    // The inverse is the plain adder of 2^w - k (nothing where k is 0).
    const Value reverse =
        adderLemma(exact, width, exact.mul(exact.sub(exact.pow(two, width), constant), exact.positive(constant)), one,
                   ctx.inventory);
    ctx.workspace.push_back(reverse);
  }
  return mlir::success();
}

mlir::LogicalResult writeAddConstant(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(target, ctx.qubits(step.wires.front()));
  MARBLE_CHECK(constant, ctx.count(step.values.front()));
  Integer k = *constant;
  if (planted(step))
    k = k + Integer(1);
  const Integer added = step.inverse ? math::power2(static_cast<unsigned>(target->size())) - k : k;
  if (ctx.controls.count > 0)
    circuit::addConstantUnder(ctx.builder(), *target, added);
  else
    circuit::addConstant(ctx.builder(), *target, added);
  return mlir::success();
}

mlir::LogicalResult priceCompute(PriceContext &ctx, const Step &step, PricePass) {
  const auto &test = step.condition->tests.front();
  const Value left = ctx.width(test.wires);
  const Value right = ctx.width(*test.other);
  if (left != right && ctx.exact.equals(left, right) != math::Truth::yes)
    return ctx.stop(step, "a comparison of registers of different widths");
  ctx.workspace.push_back(registerComparatorLemma(ctx.exact, left, number(ctx.exact, 1), ctx.inventory, 0,
                                                  RegisterComparatorWidth::skipZeroWidth));
  return mlir::success();
}

mlir::LogicalResult writeCompute(WriteContext &ctx, const Step &step) {
  const auto &test = step.condition->tests.front();
  MARBLE_CHECK(left, ctx.qubits(test.wires));
  MARBLE_CHECK(right, ctx.qubits(*test.other));
  MARBLE_CHECK(flag, ctx.qubits(step.wires.front()));
  if (left->empty() || left->size() != right->size() || flag->size() != 1)
    return ctx.internalError(step, "Compare registers with the same positive width into one flag qubit.");
  circuit::compareAtLeast(ctx.builder(), *left, *right, flag->front());
  return mlir::success();
}

void markUncontrolled(PriceContext &ctx, const Step &step, std::size_t from);

mlir::LogicalResult priceUniformState(PriceContext &ctx, const Step &step, PricePass) {
  if (step.pairedWithEarlier)
    return mlir::success();
  const auto from = ctx.inventory.groups.size();
  appendUnderControls(ctx, step,
                      uniformGroups(ctx.exact, step.values.front(), number(ctx.exact, step.pairedWithLater ? 2 : 1)));
  // Written without the outer controls (uncontrolled(...)), its Hadamards take none, as it is written
  // (writeStep's Uncontrolled scope) and its groups cancelling.
  markUncontrolled(ctx, step, from);
  return mlir::success();
}

mlir::LogicalResult writeUniformState(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(target, ctx.qubits(step.wires.front()));
  MARBLE_CHECK(values, ctx.count(step.values.front()));
  circuit::uniform(ctx.builder(), *target, *values, step.inverse);
  return mlir::success();
}

mlir::LogicalResult priceState(PriceContext &ctx, const Step &step, PricePass pass) {
  const auto &state = stateOf(step);
  auto &exact = ctx.exact;
  const bool grouped = !ctx.list.parts().empty() && !state.preparation;
  if (pass == PricePass::grouped) {
    if (!grouped)
      return mlir::success();
    if (ctx.controls.count > 0)
      return ctx.stop(step, "a state grouped by extent under a controlled step");
    const std::optional<std::vector<math::PolyId>> extents = ctx.queries.extents(state.shape);
    if (!extents)
      return mlir::failure();
    for (const auto extent : *extents) {
      auto *found = llvm::find_if(ctx.groupedExtents, [&](const auto &entry) { return entry.first == extent.value(); });
      if (found == ctx.groupedExtents.end())
        ctx.groupedExtents.emplace_back(extent.value(), 1);
      else
        ++found->second;
    }
    return mlir::success();
  }
  if (grouped || step.pairedWithEarlier)
    return mlir::success();
  const Value times = number(exact, step.pairedWithLater ? 2 : 1);
  if (state.preparation) {
    appendUnderControls(ctx, step, tableStateGroups(exact, state.preparation->angles, times));
    return mlir::success();
  }
  const std::optional<std::vector<math::PolyId>> extents = ctx.queries.extents(state.shape);
  if (!extents)
    return mlir::failure();
  std::vector<select::GateGroup> groups;
  for (const auto extent : *extents)
    llvm::append_range(groups, uniformGroups(exact, exact.size(extent), times));
  appendUnderControls(ctx, step, std::move(groups));
  return mlir::success();
}

mlir::LogicalResult writeState(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(target, ctx.qubits(step.wires.front()));
  // rank_one_column_not_adjoint: the state is unprepared forwards.
  const bool adjoint = step.inverse && !planted(step);
  return prepare(ctx.lower, stateOf(step), *target, adjoint);
}

bool sameShape(const void *a, const void *b) {
  return *static_cast<const ShapeType *>(a) == *static_cast<const ShapeType *>(b);
}
bool sameState(const void *a, const void *b) {
  return *static_cast<const StatePreparation *>(a) == *static_cast<const StatePreparation *>(b);
}

// ---- exchanges ----

mlir::LogicalResult priceSwap(PriceContext &ctx, const Step &step, PricePass) {
  ctx.inventory.groups.push_back({.kind = select::GateKind::swap, .count = ctx.width(step.wires.front())});
  return mlir::success();
}

mlir::LogicalResult writeSwap(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(source, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(destination, ctx.qubits(step.wires[1]));
  if (source->size() != destination->size())
    return ctx.lower.reportInternalError("swapping registers", "Both registers must have the same width");
  for (const auto [from, to] : llvm::zip_equal(*source, *destination))
    ctx.builder().swap(from, to);
  return mlir::success();
}

// move(from, onto): the swaps, span by span of `from` (each span lands at the destination's offset `at`, the spans
// lowest first; past the destination's width the source is cut, as written):
//   a span of the input at its own offset on the    none
//   output
//   a span of a fresh register                      one a qubit, but none for its qubits that are already the output
//                                                   qubits they land on (SlotInfo::onOutput, the qubits landing past
//                                                   the input's)
// What is where it lands is decided once, where the move is written (the move's values:
// StepBuilder::movedInPlace); the writer's swaps skip the same qubits.
//   a span of the input right above a fresh span    one a qubit: a shift, exact (the fresh span is its low qubits)
//   as wide as the span is moved
//   any other span of the input                     one a qubit, a bound: the only bound main states (a map's host not
//                                                   aligned with its row)
// No group where nothing moves (the input at its own offset: the transforms' moves, priced as nothing as before).
mlir::LogicalResult priceMove(PriceContext &ctx, const Step &step, PricePass) {
  math::ExactExprs &x = ctx.exact;
  const Value nothing = number(x, 0);
  const auto same = [&](Value a, Value b) {
    const auto difference = x.rational(x.sub(a, b));
    return a == b || (difference && difference->is_zero());
  };
  const Value destination = ctx.width(step.wires[1]);
  std::vector<Value> swaps;
  Value at = nothing;
  const Span *before = nullptr;
  for (const Span &span : step.wires[0].spans) {
    // what of the span lands: min(width, max(0, destination - at))
    const Value width = x.neg(x.max(x.neg(span.width), x.neg(x.max(nothing, x.sub(destination, at)))));
    // What of it is already where it lands, decided once where the move was written
    // (StepBuilder::movedInPlace: the move's values) moves nowhere.
    const auto k = static_cast<std::size_t>(&span - step.wires[0].spans.data());
    const Value inPlace = k < step.values.size() ? step.values[k] : nothing;
    if (span.slot == Slot::input()) {
      const bool shifted = before != nullptr && before->slot != Slot::input() && before->slot != Slot::output() &&
                           same(before->width, x.sub(at, span.start));
      if (!same(inPlace, width)) {
        // shifted by the register before it: by nothing where that register has no qubit at the size (a component
        // of one value), and the span is then where it lands
        swaps.push_back(shifted ? x.mul(width, x.positive(before->width)) : width);
        if (!shifted)
          ctx.claim = select::CountBound{};
      }
    } else if (span.slot == Slot::output()) {
      if (!same(inPlace, width))
        swaps.push_back(width);
    } else {
      swaps.push_back(x.sub(width, inPlace));
    }
    at = x.add(at, span.width);
    before = &span;
  }
  if (swaps.empty())
    return mlir::success();
  ctx.inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::swap, .count = x.add(swaps)});
  return mlir::success();
}

// Today's `transfer`: the cycle-minimal swaps that take each qubit of `from` to its place (identical qubits skipped);
// a source longer than the destination is cut to its width.
mlir::LogicalResult writeMove(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(source, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(onto, ctx.qubits(step.wires[1]));
  std::vector<Qubit> from(source->begin(), source->end());
  if (from.size() > onto->size())
    from.resize(onto->size());
  if (from.size() < onto->size())
    return ctx.internalError(step, "a move needs a source qubit for each destination qubit");
  transfer(ctx.builder(), from, *onto);
  return mlir::success();
}

Value angleOf(math::ExactExprs &exact, const Step &step) {
  return step.inverse ? exact.neg(step.values.front()) : step.values.front();
}

// Whether a phase step targets the last qubit test it is written under (StepBuilder::emit sets the target; written
// uncontrolled, it is a global phase: no control in force).
bool targetsTest(const Step &step, Controls given) { return !step.wires.empty() && given.count > 0; }

// A global phase; under qubit tests one P on the last test's qubit with every other control in force (between two
// X's that cancel where that test is negated). Under a register's value (controlled_by(q == v, ...)) it is the phase
// on the controls in force, the value's chain's last control among them (one P on it), as the writer's global phase
// takes the builder's controls.
mlir::LogicalResult pricePhase(PriceContext &ctx, const Step &step, PricePass) {
  if (!targetsTest(step, ctx.controls) && ctx.controls.count == 0) {
    phaseLemma(ctx.exact, angleOf(ctx.exact, step), ctx.inventory);
    return mlir::success();
  }
  if (!targetsTest(step, ctx.controls)) {
    const Value zero = number(ctx.exact, 0);
    select::Inventory own{.width = zero, .ancillas = zero, .temporaries = zero};
    phaseLemma(ctx.exact, angleOf(ctx.exact, step), own);
    appendUnderControls(ctx, step, std::move(own.groups));
    return mlir::success();
  }
  if (step.condition->tests.front().negated)
    ctx.inventory.groups.push_back(
        select::GateGroup{.kind = select::GateKind::x, .count = number(ctx.exact, 2), .cancels = true});
  ctx.inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::phase,
                                                   .controls = ctx.controls.count - 1,
                                                   .angle = angleOf(ctx.exact, step),
                                                   .count = number(ctx.exact, 1)});
  return mlir::success();
}

mlir::LogicalResult writePhaseStep(WriteContext &ctx, const Step &step) {
  if (!targetsTest(step, ctx.controls))
    return writePhase(ctx.lower, angleOf(ctx.lower.exact, step));
  MARBLE_CHECK(target, ctx.qubits(step.wires.front()));
  if (target->size() != 1)
    return ctx.internalError(step, "A phase under a test targets one qubit.");
  MARBLE_CHECK(angle, exactValue(ctx, angleOf(ctx.lower.exact, step)));
  const bool negated = step.condition->tests.front().negated;
  const circuit::Control test{.qubit = target->front(), .value = !negated};
  auto &builder = ctx.builder();
  const circuit::CircuitBuilder::Without lifted(builder, {test});
  const auto flip = [&] {
    if (!negated)
      return;
    const circuit::CircuitBuilder::Uncontrolled none(builder);
    builder.x(test.qubit);
  };
  flip();
  builder.phase(test.qubit, *angle);
  flip();
  return mlir::success();
}

// ---- parts ----

// A part is a stretch of its own (a list may hold several), its claim among the list's.
mlir::LogicalResult pricePart(PriceContext &ctx, const Step &step, PricePass) {
  const auto &child = ctx.list.parts()[*step.part];
  auto &exact = ctx.exact;
  auto loaded = ctx.controls.outerOff ? select::intolerant(child.inventory()) : child.inventory();
  // Under the controls the enclosing steps put in force: the part's gates each take them.
  if (ctx.controls.count > 0)
    loaded = select::controlled(loaded, ctx.controls.count);
  auto &inventory = ctx.inventory;
  inventory.ancillas = exact.add(inventory.ancillas, loaded.ancillas);
  inventory.temporaries = loaded.temporaries;
  if (loaded.phases.empty()) {
    llvm::append_range(inventory.groups, loaded.groups);
    inventory.beside = loaded.beside;
  } else {
    const auto width = inventory.width;
    const auto ancillas = inventory.ancillas;
    inventory = select::phased(exact, select::takePhases(loaded), std::move(inventory.groups), width, ancillas);
  }
  ctx.weaken(child.countClaim());
  return mlir::success();
}

mlir::LogicalResult writeNothing(WriteContext &ctx, const Step &step) {
  return ctx.internalError(step, "This step is written by the step writer.");
}

// ---- gates ----

mlir::LogicalResult priceRotateY(PriceContext &ctx, const Step &step, PricePass) {
  const Value angle = step.inverse ? ctx.exact.neg(step.values.front()) : step.values.front();
  const auto from = ctx.inventory.groups.size();
  ctx.inventory.groups.push_back(select::GateGroup{
      .kind = select::GateKind::ry, .controls = ctx.controls.count, .angle = angle, .count = number(ctx.exact, 1)});
  for (std::size_t group = from; group < ctx.inventory.groups.size(); ++group)
    ctx.inventory.groups[group].cancels = ctx.controls.outerOff;
  return mlir::success();
}

mlir::LogicalResult writeRotateY(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(target, ctx.qubits(step.wires.front()));
  if (target->size() != 1)
    return ctx.internalError(step, "Rotate one qubit.");
  MARBLE_CHECK(angle, exactValue(ctx, step.values.front()));
  ctx.builder().ry(target->front(), step.inverse ? ctx.lower.exact.neg(*angle) : *angle);
  return mlir::success();
}

// ---- the shared gates ----

// The controls a gate step's groups take: the list's own in force, none where written uncontrolled (Controls).
unsigned controlsOf(const PriceContext &ctx, const Step &) { return ctx.controls.count; }

// A step written without the outer controls, or inside a block that is: no control in force reaches its groups (they
// cancel).
void markUncontrolled(PriceContext &ctx, const Step &, std::size_t from) {
  if (!ctx.controls.outerOff)
    return;
  for (std::size_t group = from; group < ctx.inventory.groups.size(); ++group)
    ctx.inventory.groups[group].cancels = true;
}

template <select::GateKind Kind> mlir::LogicalResult priceGate(PriceContext &ctx, const Step &step, PricePass) {
  const auto from = ctx.inventory.groups.size();
  ctx.inventory.groups.push_back(
      select::GateGroup{.kind = Kind, .controls = controlsOf(ctx, step), .count = ctx.width(step.wires.front())});
  markUncontrolled(ctx, step, from);
  return mlir::success();
}

using OneQubitGate = void (circuit::CircuitBuilder::*)(Qubit, llvm::ArrayRef<circuit::Control>);

template <OneQubitGate Forward, OneQubitGate Backward>
mlir::LogicalResult writeGate(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(target, ctx.qubits(step.wires.front()));
  for (const Qubit qubit : *target)
    (ctx.builder().*(step.inverse ? Backward : Forward))(qubit, {});
  return mlir::success();
}

// Y = S X S†: the S's multiply to the identity, so only the X takes the controls in force.
mlir::LogicalResult priceY(PriceContext &ctx, const Step &step, PricePass) {
  const auto from = ctx.inventory.groups.size();
  const Value width = ctx.width(step.wires.front());
  ctx.inventory.groups.push_back(select::GateGroup{
      .kind = select::GateKind::s, .count = ctx.exact.mul(number(ctx.exact, 2), width), .cancels = true});
  ctx.inventory.groups.push_back(
      select::GateGroup{.kind = select::GateKind::x, .controls = controlsOf(ctx, step), .count = width});
  markUncontrolled(ctx, step, from);
  return mlir::success();
}

mlir::LogicalResult writeY(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(target, ctx.qubits(step.wires.front()));
  auto &builder = ctx.builder();
  for (const Qubit qubit : *target) {
    {
      const circuit::CircuitBuilder::Uncontrolled free(builder);
      builder.sdg(qubit);
    }
    builder.x(qubit);
    const circuit::CircuitBuilder::Uncontrolled free(builder);
    builder.s(qubit);
  }
  return mlir::success();
}

mlir::LogicalResult priceRotateZ(PriceContext &ctx, const Step &step, PricePass) {
  const auto from = ctx.inventory.groups.size();
  const Value angle = step.inverse ? ctx.exact.neg(step.values.front()) : step.values.front();
  ctx.inventory.groups.push_back(select::GateGroup{
      .kind = select::GateKind::ry, .controls = controlsOf(ctx, step), .angle = angle, .count = number(ctx.exact, 1)});
  markUncontrolled(ctx, step, from);
  return mlir::success();
}

mlir::LogicalResult writeRotateZ(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(target, ctx.qubits(step.wires.front()));
  if (target->size() != 1)
    return ctx.internalError(step, "Rotate one qubit.");
  MARBLE_CHECK(angle, exactValue(ctx, step.values.front()));
  ctx.builder().rz(target->front(), step.inverse ? ctx.lower.exact.neg(*angle) : *angle);
  return mlir::success();
}

// flag ^= [q >= k]; a compute pair priced once, by its first half.
mlir::LogicalResult priceCompareConstant(PriceContext &ctx, const Step &step, PricePass) {
  if (step.pairedWithEarlier)
    return mlir::success();
  const auto from = ctx.inventory.groups.size();
  const Value times = number(ctx.exact, step.pairedWithLater ? 2 : 1);
  ctx.workspace.push_back(comparatorLemma(ctx.exact, ctx.width(step.wires[0]), step.values[0], times, ctx.inventory));
  markUncontrolled(ctx, step, from);
  return mlir::success();
}

mlir::LogicalResult writeCompareConstant(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(target, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(flag, ctx.qubits(step.wires[1]));
  MARBLE_CHECK(k, ctx.count(step.values[0]));
  if (flag->size() != 1)
    return ctx.internalError(step, "A comparison writes into one flag qubit.");
  circuit::compareAtLeast(ctx.builder(), *target, *k, flag->front());
  return mlir::success();
}

// The same comparison again undoes it (flag ^= the same bit).
std::optional<Step> sameStep(const Step &step) { return step; }
std::optional<Step> noInverse(const Step &) { return std::nullopt; }

const UnitaryCompletion &completionOf(const Step &step) {
  return *static_cast<const UnitaryCompletion *>(step.payload.get());
}

mlir::LogicalResult priceCompletion(PriceContext &ctx, const Step &step, PricePass) {
  auto &exact = ctx.exact;
  const Value zero = number(exact, 0);
  select::Inventory own{.width = ctx.width(step.wires.front()), .ancillas = zero, .temporaries = zero};
  const auto &found = completionOf(step);
  if (found.core)
    coreLemma(exact, *found.core, own);
  else
    own.groups.push_back({.kind = select::GateKind::x, .count = number(exact, 1)});
  const unsigned controls = controlsOf(ctx, step);
  const auto from = ctx.inventory.groups.size();
  llvm::append_range(ctx.inventory.groups, controls == 0 ? own.groups : select::controlled(own, controls).groups);
  markUncontrolled(ctx, step, from);
  return mlir::success();
}

mlir::LogicalResult writeCompletion(WriteContext &ctx, const Step &step) {
  if (step.inverse)
    return ctx.internalError(step, "A unitary completion is written forwards only.");
  MARBLE_CHECK(target, ctx.qubits(step.wires.front()));
  if (target->empty())
    return ctx.internalError(step, "A unitary completion needs its added qubit.");
  const auto &found = completionOf(step);
  if (found.core)
    writeCore(ctx.lower, *found.core, *target); // the zero matrix's branch fails the added qubit's postselection
  else
    ctx.builder().x(target->back());
  return mlir::success();
}

bool sameCompletion(const void *a, const void *b) {
  return *static_cast<const UnitaryCompletion *>(a) == *static_cast<const UnitaryCompletion *>(b);
}

// How many controls a step with blocks adds for them (Controls::within): a controlled step
// one per literal; a repeat, for_each_value_of and the unrolled items none.
unsigned addedControls(const Step &step) {
  return step.kind == &controlled ? static_cast<unsigned>(step.condition->tests.size()) : 0U;
}

void appendPhases(PriceContext &ctx, std::vector<select::Inventory> stages);

// Whether a controlled step tests a register's value (controlled_by(q == v, body)) rather than qubit literals.
bool testsAValue(const Step &step) {
  return step.condition && step.condition->tests.size() == 1 &&
         step.condition->tests.front().kind == Test::Kind::equals;
}

// A controlled step: its body under one control per literal.
// Its body is written once, in order, under its controls: priced so.
// Under a register's value (circuit::whenEquals): the AND chain of q's literals
// [q = v] computed and uncomputed under no control (w(q) - 1 ANDs, cancelling: no control in force reaches them), a
// stage of its own before the body, and the body under the chain's one last control (addedControls: 1); the chain's
// w(q) - 1 qubits are held while the body runs: beside every stage of it (Inventory::beside, whole whatever controls
// are in force). Inside a repeat's body (its steps priced beside each other) they join each temporary the body prices.
// Owner B: the chain is open from before the body to after it; your walk's open / release events can replace this.
mlir::LogicalResult priceControlled(PriceContext &ctx, const Step &step, PricePass pass) {
  if (!testsAValue(step))
    return price_block_in_order(ctx, step.blocks.front(), pass, addedControls(step));
  auto &exact = ctx.exact;
  const Value zero = number(exact, 0);
  const Value andQubits = exact.max(zero, exact.sub(ctx.width(step.condition->tests.front().wires), number(exact, 1)));
  const select::GateGroup ands{.kind = select::GateKind::andGate, .count = andQubits, .cancels = true};
  if (pass == PricePass::gates && ctx.inOrder) { // ctx.inventory is this step's stretch (priceStretch)
    appendPhases(ctx, {select::Inventory{
                          .groups = {ands}, .width = ctx.inventory.width, .ancillas = zero, .temporaries = andQubits}});
    const std::size_t from = ctx.inventory.phases.size();
    MARBLE_CHECK_OK(price_block_in_order(ctx, step.blocks.front(), pass, addedControls(step)));
    for (std::size_t at = from; at < ctx.inventory.phases.size(); ++at) {
      auto &phase = select::phaseAt(ctx.inventory, at);
      phase.beside = phase.beside ? exact.add(andQubits, *phase.beside) : andQubits;
    }
    ctx.inventory.beside = ctx.inventory.beside ? exact.max(andQubits, *ctx.inventory.beside) : andQubits;
    return mlir::success();
  }
  if (pass == PricePass::gates)
    ctx.inventory.groups.push_back(ands);
  const std::size_t workspaceFrom = ctx.workspace.size();
  const Value peakBefore = ctx.inventory.temporaries;
  MARBLE_CHECK_OK(price_block(ctx, step.blocks.front(), pass, addedControls(step), number(exact, 1)));
  for (std::size_t at = workspaceFrom; at < ctx.workspace.size(); ++at)
    ctx.workspace[at] = exact.add(andQubits, ctx.workspace[at]);
  if (ctx.inventory.temporaries != peakBefore)
    ctx.inventory.temporaries = exact.max(peakBefore, exact.add(andQubits, ctx.inventory.temporaries));
  if (pass == PricePass::gates)
    ctx.workspace.push_back(andQubits);
  return mlir::success();
}

// ---- kinds with blocks: not yet interpreted (a stop at price, an internal error where written) ----

mlir::LogicalResult priceNotYet(PriceContext &ctx, const Step &step, PricePass) {
  return ctx.stop(step, std::format("a {} step (no exact lemma yet)", step.kind->name));
}

struct ControlScope final : BlockScope {
  ControlScope(circuit::CircuitBuilder &builder, llvm::ArrayRef<circuit::Control> controls)
      : scope(builder, controls) {}
  circuit::CircuitBuilder::Controlled scope;
};

// A block the rule writes without the outer controls: they are off while it is open (the
// scope of its kind is made inside, and undone first).
struct UncontrolledScope final : BlockScope {
  explicit UncontrolledScope(circuit::CircuitBuilder &builder) : none(builder) {}
  mlir::LogicalResult leave(WriteContext &ctx) override { return inner->leave(ctx); }
  circuit::CircuitBuilder::Uncontrolled none;
  std::unique_ptr<BlockScope> inner;
};

// A repeat: its body priced once with the binder symbolic (see the repeat kind's layout in StepList.h).
mlir::LogicalResult priceRepeat(PriceContext &ctx, const Step &step, PricePass pass) {
  auto &exact = ctx.exact;
  const Value count = step.values[0];
  const Value first = step.values[1];
  const Binder &binder = *step.binder;
  const auto groupsFrom = ctx.inventory.groups.size();
  const auto workspaceFrom = ctx.workspace.size();
  const auto ancillasFrom = ctx.ancillas.size();
  const auto extentsBefore = ctx.groupedExtents;
  const Value heldBefore = ctx.inventory.ancillas;
  const Value peakBefore = ctx.inventory.temporaries;
  {
    // The body's groups are summed over the items below: its steps are priced beside each other.
    const llvm::SaveAndRestore flat(ctx.inOrder, false);
    MARBLE_CHECK_OK(price_block(ctx, step.blocks.front(), pass, 0, number(exact, 1)));
  }
  if (ctx.groupedExtents != extentsBefore)
    return ctx.stop(step, "states grouped by extent inside a repeat");
  for (std::size_t at = workspaceFrom; at < ctx.workspace.size(); ++at)
    if (readsBinder(exact, ctx.workspace[at], binder))
      return ctx.stop(step, "a temporary whose width reads a repeat's index");
  if (readsBinder(exact, ctx.inventory.ancillas, binder) || readsBinder(exact, ctx.inventory.temporaries, binder))
    return ctx.stop(step, "qubits kept beside the data whose number reads a repeat's index");
  // The qubits the body keeps beside the data (a padding's flags) are kept once per value, its temporaries live only
  // where it runs: none at a count of 0 (loaded-values 22); a count of 1 leaves them as the body priced them.
  const auto decided = exact.rational(count);
  if (decided && decided->is_zero()) {
    ctx.inventory.ancillas = heldBefore;
    ctx.inventory.temporaries = peakBefore;
    ctx.workspace.resize(workspaceFrom);
  } else if (!decided || *decided != Rational(1)) {
    if (ctx.inventory.ancillas != heldBefore)
      ctx.inventory.ancillas = exact.add(heldBefore, exact.mul(count, exact.sub(ctx.inventory.ancillas, heldBefore)));
    const Value runs = exact.positive(count);
    if (ctx.inventory.temporaries != peakBefore)
      ctx.inventory.temporaries = exact.max(peakBefore, exact.mul(runs, ctx.inventory.temporaries));
    for (std::size_t at = workspaceFrom; at < ctx.workspace.size(); ++at)
      ctx.workspace[at] = exact.mul(runs, ctx.workspace[at]);
  }
  for (std::size_t at = ancillasFrom; at < ctx.ancillas.size(); ++at) {
    if (readsBinder(exact, ctx.ancillas[at], binder))
      return ctx.stop(step, "a fresh register whose width reads a repeat's index");
    ctx.ancillas[at] = exact.mul(count, ctx.ancillas[at]);
  }
  std::vector<select::GateGroup> body(ctx.inventory.groups.begin() + static_cast<std::ptrdiff_t>(groupsFrom),
                                      ctx.inventory.groups.end());
  std::vector<const Step *> owners(body.size(), &step);
  for (std::size_t at = 0; at < body.size(); ++at)
    if (groupsFrom + at < ctx.groupSteps.size() && ctx.groupSteps[groupsFrom + at])
      owners[at] = ctx.groupSteps[groupsFrom + at];
  ctx.inventory.groups.resize(groupsFrom);
  ctx.groupSteps.resize(std::min(ctx.groupSteps.size(), groupsFrom));
  for (std::size_t at = 0; at < body.size(); ++at) {
    const auto &group = body[at];
    const bool readsIndex =
        readsBinder(exact, group.count, binder) || (group.angle && readsBinder(exact, *group.angle, binder));
    if (!readsIndex) {
      auto times = group;
      times.count = exact.mul(count, group.count);
      ctx.inventory.groups.push_back(times);
      continue;
    }
    std::optional<std::vector<select::GateGroup>> summed;
    for (const auto &lemma : summationLemmas()) {
      summed = lemma.sum(ctx, *owners[at], group, binder, count, first);
      if (summed)
        break;
    }
    if (!summed)
      return ctx.stop(*owners[at], std::format("a {} step whose gates read a repeat's index (no summation lemma takes "
                                               "them)",
                                               owners[at]->kind->name));
    llvm::append_range(ctx.inventory.groups, *summed);
  }
  return mlir::success();
}

mlir::FailureOr<Integer> repeatIterations(WriteContext &ctx, const Step &step) { return ctx.count(step.values[0]); }

std::unique_ptr<BlockScope> enterRepeat(WriteContext &, const Step &) { return std::make_unique<BlockScope>(); }

// Under a register's value: the chain [q = v] computed under no control, the body under its last control (and the
// controls in force, which the chain does not take), the chain uncomputed under no control when the body is left.
struct ValueScope final : BlockScope {
  ValueScope(circuit::CircuitBuilder &builder, llvm::ArrayRef<circuit::Control> literals) : builder(builder) {
    {
      const circuit::CircuitBuilder::Uncontrolled none(builder);
      allHeld.emplace(builder, literals);
    }
    const std::optional<circuit::Control> chosen = allHeld->control();
    under.emplace(builder, chosen ? llvm::ArrayRef<circuit::Control>(*chosen) : llvm::ArrayRef<circuit::Control>());
  }
  mlir::LogicalResult leave(WriteContext &) override {
    under.reset();
    const circuit::CircuitBuilder::Uncontrolled none(builder);
    allHeld.reset();
    return mlir::success();
  }
  circuit::CircuitBuilder &builder;
  std::optional<circuit::AllControlsHeld> allHeld;
  std::optional<circuit::CircuitBuilder::Controlled> under;
};

// A register never holds a value outside [0, 2^w(q)): the body under it runs no time (whenEquals writes nothing).
mlir::FailureOr<Integer> controlledIterations(WriteContext &ctx, const Step &step) {
  if (!testsAValue(step))
    return Integer(1);
  const auto &test = step.condition->tests.front();
  MARBLE_CHECK(qubits, ctx.qubits(test.wires));
  MARBLE_CHECK(value, ctx.count(test.values.front()));
  return Integer(circuit::equalityLiterals(*qubits, *value) ? 1 : 0);
}

std::unique_ptr<BlockScope> enterControlled(WriteContext &ctx, const Step &step) {
  if (testsAValue(step)) {
    const auto &test = step.condition->tests.front();
    const auto qubits = ctx.qubits(test.wires);
    if (mlir::failed(qubits))
      return nullptr;
    const auto value = ctx.count(test.values.front());
    if (mlir::failed(value))
      return nullptr;
    const std::optional<std::vector<circuit::Control>> literals = circuit::equalityLiterals(*qubits, *value);
    if (!literals)
      return nullptr;
    return std::make_unique<ValueScope>(ctx.builder(), *literals);
  }
  llvm::SmallVector<circuit::Control, 2> controls;
  for (const auto &test : step.condition->tests) {
    auto qubits = ctx.qubits(test.wires);
    if (mlir::failed(qubits) || qubits->size() != 1)
      return nullptr;
    controls.push_back({.qubit = qubits->front(), .value = !test.negated});
  }
  return std::make_unique<ControlScope>(ctx.builder(), controls);
}

} // namespace

// ---- kinds ----

// Opening a register is no gate: a controlled step's body may open one (its qubits kept).
const StepKind allocate{.name = "fresh register",
                        .passes = bit(PricePass::storage),
                        .price = priceAllocate,
                        .write = writeAllocate,
                        .underControls = true};
const StepKind postselectZero{.name = "postselect zero", .passes = 0, .write = writePostselectZero};
const StepKind padding{.name = "padding flags",
                       .passes = bit(PricePass::gates),
                       .price = pricePadding,
                       .write = writePadding,
                       .samePayload = sameShape,
                       .writtenWires = 0};
const StepKind copy{
    .name = "copy", .passes = bit(PricePass::gates), .price = priceCopy, .write = writeCopy, .writtenWires = 0b10};
const StepKind addConstant{.name = "add constant",
                           .passes = bit(PricePass::gates),
                           .price = priceAddConstant,
                           .write = writeAddConstant,
                           .writtenWires = 0b1,
                           .underControls = true};
const StepKind compute{.name = "compare into a flag",
                       .passes = bit(PricePass::gates),
                       .price = priceCompute,
                       .write = writeCompute,
                       .writtenWires = 0b1};
const StepKind uniformState{.name = "uniform state",
                            .passes = bit(PricePass::gates),
                            .price = priceUniformState,
                            .write = writeUniformState,
                            .writtenWires = 0b1,
                            .underControls = true};
const StepKind state{.name = "state",
                     .passes = static_cast<std::uint8_t>(bit(PricePass::gates) | bit(PricePass::grouped)),
                     .price = priceState,
                     .write = writeState,
                     .samePayload = sameState,
                     .writtenWires = 0b1,
                     .underControls = true};
const StepKind swap{.name = "swap", .passes = bit(PricePass::exchanges), .price = priceSwap, .write = writeSwap};
const StepKind moveOnto{.name = "move", .passes = bit(PricePass::exchanges), .price = priceMove, .write = writeMove};
const StepKind phase{.name = "global phase",
                     .passes = bit(PricePass::exchanges),
                     .price = pricePhase,
                     .write = writePhaseStep,
                     .writtenWires = 0,
                     .underControls = true};
const StepKind part{
    .name = "part", .passes = bit(PricePass::parts), .price = pricePart, .write = writeNothing, .underControls = true};
const StepKind belowBound{.name = "flag at or above a bound",
                          .passes = bit(PricePass::gates),
                          .price = priceBelow,
                          .write = writeBelow,
                          .writtenWires = 0};
const StepKind relabel{.name = "relabel", .passes = 0, .write = writeRelabel, .writtenWires = 0};
const StepKind scopeBegin{.name = "fresh scope", .passes = 0, .write = writeScopeBegin, .writtenWires = 0};
const StepKind scopeEnd{.name = "end of a fresh scope", .passes = 0, .write = writeScopeEnd};
const StepKind controlled{
    .name = "controlled",
    .passes = bits(PricePass::storage, PricePass::gates, PricePass::grouped, PricePass::exchanges, PricePass::parts),
    .price = priceControlled,
    .write = writeNothing,
    .enter = enterControlled,
    .iterations = controlledIterations,
    .writtenWires = 0};
const StepKind rotateY{.name = "rotate about Y",
                       .passes = bit(PricePass::gates),
                       .price = priceRotateY,
                       .write = writeRotateY,
                       .writtenWires = 0b1,
                       .underControls = true};
const StepKind repeat{.name = "repeat",
                      .passes = bits(PricePass::storage, PricePass::gates, PricePass::grouped, PricePass::exchanges),
                      .price = priceRepeat,
                      .write = writeNothing,
                      .enter = enterRepeat,
                      .iterations = repeatIterations,
                      .writtenWires = 0,
                      .underControls = true};
const StepKind xGate{.name = "x",
                     .passes = bit(PricePass::gates),
                     .price = priceGate<select::GateKind::x>,
                     .write = writeGate<&circuit::CircuitBuilder::x, &circuit::CircuitBuilder::x>,
                     .underControls = true};
const StepKind yGate{
    .name = "y", .passes = bit(PricePass::gates), .price = priceY, .write = writeY, .underControls = true};
const StepKind zGate{.name = "z",
                     .passes = bit(PricePass::gates),
                     .price = priceGate<select::GateKind::z>,
                     .write = writeGate<&circuit::CircuitBuilder::z, &circuit::CircuitBuilder::z>,
                     .underControls = true};
const StepKind hGate{.name = "h",
                     .passes = bit(PricePass::gates),
                     .price = priceGate<select::GateKind::h>,
                     .write = writeGate<&circuit::CircuitBuilder::h, &circuit::CircuitBuilder::h>,
                     .underControls = true};
const StepKind sGate{.name = "s",
                     .passes = bit(PricePass::gates),
                     .price = priceGate<select::GateKind::s>,
                     .write = writeGate<&circuit::CircuitBuilder::s, &circuit::CircuitBuilder::sdg>,
                     .underControls = true};
const StepKind rotateZ{.name = "rotate about Z",
                       .passes = bit(PricePass::gates),
                       .price = priceRotateZ,
                       .write = writeRotateZ,
                       .writtenWires = 0b1,
                       .underControls = true};
const StepKind compareConstant{.name = "compare with a constant",
                               .passes = bit(PricePass::gates),
                               .price = priceCompareConstant,
                               .write = writeCompareConstant,
                               .inverse = sameStep,
                               .writtenWires = 0b10};
const StepKind unitaryCompletion{.name = "unitary completion",
                                 .passes = bit(PricePass::gates),
                                 .price = priceCompletion,
                                 .write = writeCompletion,
                                 .inverse = noInverse,
                                 .samePayload = sameCompletion,
                                 .underControls = true};
const StepKind eachValue{
    .name = "for each value", .passes = bit(PricePass::gates), .price = priceNotYet, .write = writeNothing};

llvm::ArrayRef<SummationLemma> summationLemmas() {
  static const std::vector<SummationLemma> lemmas = {
      // ---- summation lemmas of phases-bits ----
      {.name = "phases by the weights of the bits", .sum = phases_bits::sumBinaryWeights},
      {.name = "rotations multiplexed on bits by a power of two scaled exponent", .sum = phases_bits::sumMultiplexed},
      // ---- summation lemmas of loaded-values ----
      // ---- summation lemmas of arithmetic-maps ----
      // ---- summation lemmas of transforms-bases ----
      {.name = "phases at c pi / 2^(n - 1 - j) on the bits of a register", .sum = steps::bitPhases},
      // ---- summation lemmas of many-body ----
      // ---- summation lemmas of the block constructions ----
      // ---- summation lemmas of coupling and assembly ----
  };
  return lemmas;
}

bool readsBinder(const math::ExactExprs &exact, Value value, const Binder &binder) {
  if (value == binder.variable)
    return true;
  // The binder's parameter: a size polynomial of one symbol, or a scalar formula's parameter.
  const auto &variable = exact.node(binder.variable);
  std::string name;
  if (variable.op == math::XOp::size) {
    const auto names = exact.context().parameter_names(math::PolyId(variable.leaf));
    if (names.size() != 1)
      return true;
    name = std::string(names.front());
  } else if (variable.op == math::XOp::scalar) {
    name = math::node(exact.formulas(), math::ExprId(variable.leaf)).name;
  } else {
    return true;
  }
  llvm::DenseSet<std::uint32_t> seen;
  llvm::SmallVector<Value, 16> waiting{value};
  while (!waiting.empty()) {
    const Value next = waiting.pop_back_val();
    if (!seen.insert(next.value).second)
      continue;
    if (next == binder.variable)
      return true;
    const auto &node = exact.node(next);
    if (node.op == math::XOp::size &&
        llvm::is_contained(exact.context().parameter_names(math::PolyId(node.leaf)), name))
      return true;
    if (node.op == math::XOp::scalar &&
        math::anySubformula(exact.formulas(), math::ExprId(node.leaf), [&](const math::Formula &f) {
          return f.op == math::FormulaOp::param && f.name == name ? math::AtSubformula::found
                                                                  : math::AtSubformula::readArguments;
        }))
      return true;
    waiting.append(node.args.begin(), node.args.end());
  }
  return false;
}

// ---- where a register lives ----

llvm::SmallVector<Value, 2> StepBuilder::movedInPlace(const Wires &from, const Wires &onto) {
  math::ExactExprs &x = exact_;
  const Value zero = number(x, 0);
  llvm::SmallVector<Value, 2> inPlace(from.spans.size(), zero);
  // Onto one span of the data's registers (the output, or the input where the coordinates share it).
  if (onto.spans.size() != 1 || (onto.spans.front().slot != Slot::output() && onto.spans.front().slot != Slot::input()))
    return inPlace;
  const Span &target = onto.spans.front();
  const Value input = list_.inputWidth_;
  // Placed on the output only at the root, onto output qubits no step wrote or read before.
  const bool placing = open_.size() == 1 && !writesOutput_ && target.slot == Slot::output();
  const auto same = [&](Value a, Value b) { return a == b || x.equals(a, b) == math::Truth::yes; };
  Value at = zero; // where the span lands in the destination
  for (std::size_t k = 0; k < from.spans.size(); ++k) {
    const Span &span = from.spans[k];
    // what of the span lands: min(width, max(0, destination - at)), from the output qubit `position` on
    const Value lands = x.neg(x.max(x.neg(span.width), x.neg(x.max(zero, x.sub(target.width, at)))));
    const Value position = x.add(target.start, at);
    const auto opened = static_cast<std::size_t>(span.slot.id) - 2;
    if (span.slot == Slot::input() || span.slot == Slot::output()) {
      if (same(span.start, position))
        inPlace[k] = lands;
    } else if (placing && span.slot.id >= 2 && !span.slot.isFamily() && opened < list_.fresh_.size() &&
               !list_.fresh_[opened].onOutput && !llvm::is_contained(closed_, span.slot)) {
      const Value first = x.max(position, input); // the first output qubit past the input's it lands on
      const Value count = x.max(zero, x.sub(x.add(position, lands), first));
      const auto decided = x.rational(count);
      if (!decided || !decided->is_zero()) {
        const bool whole = isWholeFreshRegister(span) && same(count, span.width) && same(first, position);
        list_.fresh_[opened].onOutput = SlotInfo::OnOutput{
            .from = x.add(span.start, x.sub(first, position)), .count = count, .at = first, .whole = whole};
        taken_.push_back(Span{.slot = Slot::output(), .start = first, .width = count});
        inPlace[k] = count;
      }
    }
    at = x.add(at, span.width);
  }
  return inPlace;
}

// ---- steps and lists ----

bool Step::operator==(const Step &other) const {
  const bool samePayload = payload == other.payload || (payload && other.payload && kind && kind->samePayload &&
                                                        kind->samePayload(payload.get(), other.payload.get()));
  return kind == other.kind && wires == other.wires && values == other.values && condition == other.condition &&
         blocks == other.blocks && binder == other.binder && this->part == other.part && slot == other.slot &&
         samePayload && inverse == other.inverse && pairedWithLater == other.pairedWithLater &&
         pairedWithEarlier == other.pairedWithEarlier && keepOuterControls == other.keepOuterControls &&
         fault == other.fault && description == other.description && joiner == other.joiner && sigma1 == other.sigma1;
}

bool operator==(const StepList &a, const StepList &b) {
  const auto sameFound = [](const std::shared_ptr<const declaration::FoundValue> &x,
                            const std::shared_ptr<const declaration::FoundValue> &y) {
    return x == y || (x && y && *x == *y);
  };
  return a.steps_ == b.steps_ && a.blocks_ == b.blocks_ && a.root_ == b.root_ && a.fresh_ == b.fresh_ &&
         a.parts_ == b.parts_ && a.families_ == b.families_ && a.opening_ == b.opening_ && a.closing_ == b.closing_ &&
         a.binderNames_ == b.binderNames_ && llvm::equal(a.found_, b.found_, sameFound) &&
         a.inputWidth_ == b.inputWidth_ && a.outputWidth_ == b.outputWidth_ && a.touchesOutput_ == b.touchesOutput_ &&
         a.transferAt_ == b.transferAt_ && a.header_ == b.header_;
}

// ---- price ----

Value PriceContext::width(const Wires &wires) {
  if (wires.spans.size() == 1)
    return wires.spans.front().width;
  llvm::SmallVector<Value, 2> spanWidths;
  for (const auto &span : wires.spans)
    spanWidths.push_back(span.width);
  return exact.add(spanWidths);
}

mlir::LogicalResult PriceContext::stop(const Step &step, std::string_view construct) {
  return mlir::emitError(queries.terms().here()) << "circuit steps: " << list.header() << " (line "
                                                 << step.source.line() << "): no exact lemma prices " << construct;
}

void PriceContext::weaken(const select::CountClaim &stepClaim) {
  // Gates that run together: a bound where any step's is, exact where all are (their conditions joined).
  const std::array<select::CountClaim, 2> both{claim, stepClaim};
  claim = select::CountClaim::jointly(both);
}

mlir::LogicalResult PriceContext::decline(std::string_view reason, bool notFinished) {
  declined = std::string(reason);
  declinedNotFinished = notFinished;
  return mlir::failure();
}

mlir::LogicalResult PriceContext::decline(select::NotFinished note) {
  declined = note.attempt;
  declinedNotFinished = true;
  unfinished = std::move(note);
  return mlir::failure();
}

namespace {

// One step's price for one pass, with the controls in force (none for a step written without the outer controls).
// The innermost step that appended a group owns it (a kind with blocks priced its body first).
// The top-level phases of an inventory (each phase counts the nested ones after it).
std::size_t topPhases(const select::Inventory &inventory) {
  std::size_t count = 0;
  for (auto phase = inventory.phases.begin(); phase != inventory.phases.end();
       std::advance(phase, 1 + static_cast<std::ptrdiff_t>(phase->phases)))
    ++count;
  return count;
}

mlir::LogicalResult priceStep(PriceContext &ctx, const Step &step, PricePass pass) {
  if (!(step.kind->passes & bit(pass)))
    return mlir::success();
  // The controls this step is written under: the one rule (Controls::of).
  const llvm::SaveAndRestore given(ctx.controls, ctx.controls.of(step));
  if (ctx.controls.count > 0 && !step.kind->underControls && step.kind != &controlled)
    return ctx.stop(step, std::format("a {} step under a controlled step", step.kind->name));
  const auto from = ctx.inventory.groups.size();
  // A phase a kind appends whole (its gadget's own stretch: select::appendPhase) takes the controls in force here; the
  // kind prices its other groups under them itself (appendUnderControls). Kinds with blocks and the part (priced
  // under the controls it is given) leave it to their steps.
  const bool leaf = step.blocks.empty() && step.kind != &part;
  const std::size_t phasesFrom = leaf && ctx.controls.count > 0 ? topPhases(ctx.inventory) : 0;
  MARBLE_CHECK_OK(step.kind->price(ctx, step, pass));
  if (leaf && ctx.controls.count > 0 && topPhases(ctx.inventory) > phasesFrom) {
    auto phases = select::takePhases(ctx.inventory);
    for (std::size_t at = phasesFrom; at < phases.size(); ++at)
      phases[at] = select::controlled(phases[at], ctx.controls.count);
    for (auto &phase : phases)
      select::appendPhase(ctx.inventory, std::move(phase));
  }
  const auto groups = ctx.inventory.groups.size();
  if (ctx.groupSteps.size() > groups)
    ctx.groupSteps.resize(groups);
  ctx.groupSteps.resize(groups, nullptr);
  for (std::size_t group = from; group < groups; ++group)
    if (!ctx.groupSteps[group])
      ctx.groupSteps[group] = &step;
  return mlir::success();
}

// The states grouped by extent so far (PricePass::grouped), appended and forgotten.
void appendGroupedStates(PriceContext &ctx) {
  for (const auto &[extent, count] : ctx.groupedExtents)
    llvm::append_range(ctx.inventory.groups,
                       uniformGroups(ctx.exact, ctx.exact.size(math::PolyId(extent)), number(ctx.exact, count)));
  ctx.groupedExtents.clear();
}

// One step alone through every pass but storage (its parts left out where selection composes them), into a
// stretch of its own: its groups, its temporaries (its steps' largest), what it keeps. The running inventory, the
// groups' steps, the temporaries and the grouped states are the enclosing stretch's again afterwards.
mlir::FailureOr<select::Inventory> priceStretch(PriceContext &ctx, const Step &step) {
  auto &exact = ctx.exact;
  const Value zero = number(exact, 0);
  auto enclosing = std::exchange(
      ctx.inventory, select::Inventory{.width = ctx.inventory.width, .ancillas = zero, .temporaries = zero});
  auto groupSteps = std::exchange(ctx.groupSteps, {});
  auto workspace = std::exchange(ctx.workspace, {});
  auto groupedExtents = std::exchange(ctx.groupedExtents, {});
  const auto priced = [&]() -> mlir::LogicalResult {
    for (const PricePass pass : {PricePass::gates, PricePass::grouped, PricePass::exchanges, PricePass::parts}) {
      if (pass == PricePass::parts && ctx.partsComposedBySelection)
        continue;
      MARBLE_CHECK_OK(priceStep(ctx, step, pass));
      if (pass == PricePass::grouped)
        appendGroupedStates(ctx);
    }
    return mlir::success();
  }();
  auto stretch = std::exchange(ctx.inventory, std::move(enclosing));
  if (!ctx.workspace.empty())
    stretch.temporaries = exact.max(stretch.temporaries, exact.max(ctx.workspace));
  ctx.groupSteps = std::move(groupSteps);
  ctx.workspace = std::move(workspace);
  ctx.groupedExtents = std::move(groupedExtents);
  if (mlir::failed(priced))
    return mlir::failure();
  return stretch;
}

// The list as its writer writes it (price(), StepList.h): the fresh registers (the blocks' through their
// steps' storage pass), then each root step that pays in a pass besides storage alone (priceStretch); then
// select::phased of the stretches, with every qubit the list keeps beside the data wherever a step names it.
mlir::FailureOr<StepPrice> priceStretches(PriceContext &ctx, PriceMode mode) {
  auto &exact = ctx.exact;
  const auto &list = ctx.list;
  ctx.inOrder = true;
  ctx.partsComposedBySelection = mode == PriceMode::node;
  for (const BlockId index : list.opening())
    MARBLE_CHECK_OK(priceAllocate(ctx, list.steps()[index], PricePass::storage));
  MARBLE_CHECK_OK(price_block(ctx, list.root(), PricePass::storage, 0, number(exact, 1)));
  llvm::SmallVector<Value, 4> kept(ctx.ancillas.begin(), ctx.ancillas.end());
  std::vector<select::Inventory> stretches;
  for (const BlockId index : list.block(list.root())) {
    const Step &step = list.steps()[index];
    if (!(step.kind->passes & static_cast<std::uint8_t>(~bit(PricePass::storage))))
      continue;
    const std::size_t named = ctx.ancillas.size();
    MARBLE_CHECK(stretch, priceStretch(ctx, step));
    // A width a kind states (the Fourier transform acting on the 2^n codes as n qubits) holds for the steps after it.
    ctx.inventory.width = stretch->width;
    // What the stretch keeps: its own (a part's ancillas, the padding flags) and the qubits its kinds name in a pass
    // besides storage (a flag below a bound, a one-qubit LCU's ancilla), each kept from where it is written on.
    kept.push_back(stretch->ancillas);
    kept.append(ctx.ancillas.begin() + static_cast<std::ptrdiff_t>(named), ctx.ancillas.end());
    if (stretch->phases.empty()) {
      stretches.push_back(*std::move(stretch));
      continue;
    }
    for (auto &stage : select::takePhases(*stretch))
      stretches.push_back(std::move(stage));
  }
  auto inventory = select::phased(exact, std::move(stretches), {}, ctx.inventory.width, exact.add(kept));
  return StepPrice{.inventory = std::move(inventory), .claim = std::move(ctx.claim)};
}

} // namespace

void appendUnderControls(PriceContext &ctx, const Step &step, std::vector<select::GateGroup> groups) {
  const unsigned controls = ctx.controls.count;
  const auto from = ctx.inventory.groups.size();
  if (controls == 0) {
    llvm::append_range(ctx.inventory.groups, groups);
  } else {
    const Value zero = number(ctx.exact, 0);
    const select::Inventory held{.groups = std::move(groups), .width = zero, .ancillas = zero, .temporaries = zero};
    llvm::append_range(ctx.inventory.groups, select::controlled(held, controls).groups);
  }
  // Written without the outer controls (uncontrolled(c), or inside a block that is): they do not reach these groups
  // either (a witness: a momentum basis's Hadamards inside an uncontrolled block, 4 T too many).
  markUncontrolled(ctx, step, from);
}

mlir::LogicalResult price_block(PriceContext &ctx, BlockId block, PricePass pass, unsigned controls, Value) {
  const llvm::SaveAndRestore inside(ctx.controls, ctx.controls.within(controls));
  for (const BlockId index : ctx.list.block(block))
    MARBLE_CHECK_OK(priceStep(ctx, ctx.list.steps()[index], pass));
  return mlir::success();
}

namespace {

// Stages written one after another, as phases of the inventory: what it holds so far closed into a phase of
// its own first (written before them), then each stage (a phased one its phases); what each keeps is kept.
void appendPhases(PriceContext &ctx, std::vector<select::Inventory> stages) {
  auto &exact = ctx.exact;
  auto &inventory = ctx.inventory;
  llvm::SmallVector<Value, 4> kept{inventory.ancillas};
  for (const auto &stage : stages)
    kept.push_back(stage.ancillas);
  std::vector<select::Inventory> phases;
  if (!inventory.phases.empty()) {
    phases = select::takePhases(inventory);
  } else if (!inventory.groups.empty() || !ctx.workspace.empty()) {
    Value temporaries = inventory.temporaries;
    if (!ctx.workspace.empty())
      temporaries = exact.max(temporaries, exact.max(ctx.workspace));
    ctx.workspace.clear();
    phases.push_back(select::Inventory{.groups = std::move(inventory.groups),
                                       .width = inventory.width,
                                       .ancillas = number(exact, 0),
                                       .temporaries = temporaries,
                                       .beside = inventory.beside});
  }
  for (auto &stage : stages) {
    if (stage.phases.empty()) {
      phases.push_back(std::move(stage));
      continue;
    }
    for (auto &each : select::takePhases(stage))
      phases.push_back(std::move(each));
  }
  inventory = select::phased(exact, std::move(phases), {}, inventory.width, exact.add(kept));
}

} // namespace

mlir::LogicalResult price_block_in_order(PriceContext &ctx, BlockId block, PricePass pass, unsigned controls) {
  if (pass == PricePass::storage || !ctx.inOrder)
    return price_block(ctx, block, pass, controls, number(ctx.exact, 1));
  if (pass != PricePass::gates)
    return mlir::success(); // each step went through all its passes at the gates pass
  const llvm::SaveAndRestore inside(ctx.controls, ctx.controls.within(controls));
  std::vector<select::Inventory> stretches;
  for (const BlockId index : ctx.list.block(block)) {
    const Step &step = ctx.list.steps()[index];
    if (!(step.kind->passes & static_cast<std::uint8_t>(~bit(PricePass::storage))))
      continue;
    MARBLE_CHECK(stretch, priceStretch(ctx, step));
    ctx.inventory.width = stretch->width; // a width a kind states holds for the steps after it
    stretches.push_back(*std::move(stretch));
  }
  // Each stretch was priced under the controls in force (its steps' own).
  appendPhases(ctx, std::move(stretches));
  return mlir::success();
}

void appendStages(PriceContext &ctx, std::vector<select::Inventory> stages) {
  if (ctx.inOrder) {
    // Phases a kind appends whole: priceStep gives them the controls in force.
    appendPhases(ctx, std::move(stages));
    return;
  }
  // Beside the step's other groups (a repeat's body): the stages' groups under the controls in force (a phased stage's
  // flat groups bound its phases'), their temporaries the step's own.
  auto &exact = ctx.exact;
  auto &inventory = ctx.inventory;
  llvm::SmallVector<Value, 4> kept{inventory.ancillas};
  for (auto &stage : stages) {
    if (ctx.controls.count > 0)
      stage = select::controlled(stage, ctx.controls.count);
    kept.push_back(stage.ancillas);
    llvm::append_range(inventory.groups, stage.groups);
    ctx.workspace.push_back(stage.temporaries);
    if (stage.beside)
      inventory.beside = inventory.beside ? exact.max(*inventory.beside, *stage.beside) : *stage.beside;
  }
  inventory.ancillas = exact.add(kept);
}

mlir::FailureOr<StepPrice> price(const StepList &list, math::ExactExprs &exact, normalize::Queries &queries) {
  return price(list, exact, queries, PriceMode::leaf);
}

mlir::FailureOr<StepPrice> price(const StepList &list, math::ExactExprs &exact, normalize::Queries &queries,
                                 PriceMode mode, const math::Names *fixed) {
  PriceContext ctx{.exact = exact, .queries = queries, .list = list};
  ctx.fixed = fixed;
  const Value zero = number(exact, 0);
  ctx.inventory = select::Inventory{
      .width = exact.max(list.outputWidth(), list.inputWidth()), .ancillas = zero, .temporaries = zero};
  // One rule for every list: priced as its writer writes it.
  auto priced = priceStretches(ctx, mode);
  if (mlir::failed(priced)) {
    if (!ctx.declined)
      return mlir::failure();
    // A declined candidate: no price, the reason and the budget's note kept.
    if (!ctx.unfinished && ctx.declinedNotFinished)
      ctx.unfinished =
          select::NotFinished{.attempt = *ctx.declined, .reason = select::UnfinishedReason::budget, .remedy = {}};
    return StepPrice{.inventory = select::Inventory{.width = zero, .ancillas = zero, .temporaries = zero},
                     .claim = select::ExactCount{},
                     .declined = ctx.declined,
                     .unfinished = ctx.unfinished};
  }
  return priced;
}

// ---- write ----

namespace {

math::Names withBinders(const math::Names &names, const StepList &list,
                        llvm::ArrayRef<std::pair<std::uint32_t, Integer>> bound) {
  math::Names out = names;
  for (const auto &[id, value] : bound)
    out.params.insert_or_assign(std::string(list.binderName(id)), value);
  return out;
}

// A program parameter named like a binder of the list: binding the index would read the program's value as it.
std::optional<std::string_view> binderNameTaken(const math::Names &names, const StepList &list,
                                                llvm::ArrayRef<std::pair<std::uint32_t, Integer>> bound) {
  for (const auto &[id, value] : bound)
    if (names.params.contains(list.binderName(id)))
      return list.binderName(id);
  return std::nullopt;
}

} // namespace

mlir::FailureOr<Integer> WriteContext::count(Value value) {
  if (const auto found = counts_.find(value.value); found != counts_.end())
    return found->second;
  if (bound.empty()) {
    MARBLE_CHECK(result, countAt(lower, value, list.header()));
    counts_.try_emplace(value.value, *result);
    return *std::move(result);
  }
  if (const auto taken = binderNameTaken(lower.names, list, bound))
    return lower.reportInternalError(list.header(),
                                     std::format("A program parameter is named {}, the name of a repeat's "
                                                 "index in the step list: rename the parameter",
                                                 *taken));
  auto result = lower.exact.count(value, withBinders(lower.names, list, bound));
  if (!result)
    return lower.declineOrReportFault("lowering a circuit value", std::format("cannot lower {}", list.header()),
                                      result.error());
  counts_.try_emplace(value.value, *result);
  return *std::move(result);
}

void WriteContext::rebind(std::uint32_t binder, Integer value) {
  auto *found = llvm::find_if(bound, [&](const auto &entry) { return entry.first == binder; });
  if (found == bound.end())
    bound.emplace_back(binder, std::move(value));
  else
    found->second = std::move(value);
  counts_.clear();
}

void WriteContext::unbind(std::uint32_t binder) {
  llvm::erase_if(bound, [&](const auto &entry) { return entry.first == binder; });
  counts_.clear();
}

mlir::FailureOr<math::XId> WriteContext::value(Value exactValue) { return steps::exactValue(*this, exactValue); }

void WriteContext::hold(mlir::Value held) { opened.push_back({.storage = held, .slot = std::nullopt}); }

mlir::FailureOr<llvm::SmallVector<Qubit>> WriteContext::qubits(const Wires &wires) {
  llvm::SmallVector<Qubit> out;
  for (const auto &span : wires.spans) {
    if (span.slot.isFamily()) {
      // An enclosing family's index register, by its name (the innermost of that name).
      const auto k = span.slot.id - 0x8000U;
      const auto *found = k < list.families().size() ? &list.families()[k] : nullptr;
      const auto family = found ? std::ranges::find_if(std::views::reverse(lower.families),
                                                       [&](const FamilyRegister &f) { return f.name == *found; })
                                : lower.families.rend();
      if (family == lower.families.rend())
        return lower.reportInternalError(list.header(), "A register must hold the family the steps read.");
      MARBLE_CHECK(start, count(span.start));
      MARBLE_CHECK(width, count(span.width));
      const auto first = start->as_natural_at_most(family->qubits.size());
      const auto size = width->as_natural_at_most(family->qubits.size());
      if (!first || !size || *first + *size > family->qubits.size())
        return lower.reportInternalError(list.header(), "A span must fit its family's register.");
      llvm::append_range(out, llvm::ArrayRef(family->qubits).slice(*first, *size));
      continue;
    }
    if (span.slot.id >= registers.size())
      return lower.reportInternalError(list.header(), "Use a register after it is opened.");
    const auto &reg = registers[span.slot.id];
    const Value whole = span.slot == Slot::input()                ? list.inputWidth()
                        : span.slot == Slot::output()             ? list.outputWidth()
                        : span.slot.id - 2U < list.fresh().size() ? list.fresh()[span.slot.id - 2].width
                                                                  : Value{};
    MARBLE_CHECK(start, count(span.start));
    if (start->is_zero() && span.width == whole) {
      llvm::append_range(out, reg);
      continue;
    }
    MARBLE_CHECK(width, count(span.width));
    const auto first = start->as_natural_at_most(reg.size());
    const auto size = width->as_natural_at_most(reg.size());
    if (!first || !size || *first + *size > reg.size())
      return lower.reportInternalError(list.header(), std::format("{} qubits from {} must fit a register of {}",
                                                                  width->text(), start->text(), reg.size()));
    llvm::append_range(out, llvm::ArrayRef(reg).slice(*first, *size));
  }
  return out;
}

circuit::CircuitBuilder &WriteContext::builder() { return lower.builder; }

mlir::LogicalResult WriteContext::internalError(const Step &step, std::string_view message) {
  return lower.reportInternalError(std::format("writing {} ({})", list.header(), step.kind->name), message);
}

// A step written under the controls the rule gives it in a block written under `enclosing`:
// where the rule turns every control off (uncontrolled(c): Controls::of), the builder's are off while it is written.
mlir::LogicalResult writeStep(WriteContext &ctx, const Step &step, Controls enclosing) {
  const llvm::SaveAndRestore written(ctx.controls, enclosing.of(step));
  if (step.keepOuterControls)
    return step.kind->write(ctx, step);
  const circuit::CircuitBuilder::Uncontrolled none(ctx.builder());
  return step.kind->write(ctx, step);
}

struct StepWriter::State {
  State(const StepList &steps, LowerContext &lower, llvm::ArrayRef<Qubit> in, llvm::ArrayRef<Qubit> out)
      : context(lower, steps), input(in), output(out) {}
  struct Frame {
    BlockId block;
    // The controls its steps are written under, by the pricer's rule (Controls).
    Controls controls;
    std::size_t position = 0;
    std::unique_ptr<BlockScope> scope;
    // A repeat's binder, its value now, the iterations left after this one, and the step between values (-1 for an
    // inverted repeat, whose values run downwards).
    std::optional<std::uint32_t> binder;
    Integer value;
    Integer left;
    Integer step;
  };
  WriteContext context;
  llvm::ArrayRef<Qubit> input;
  llvm::ArrayRef<Qubit> output;
  llvm::SmallVector<Frame, 4> stack;
  bool transferred = false;
  bool opened = false;

  void moveOutput() {
    if (transferred)
      return;
    transferred = true;
    if (!context.list.touchesOutput())
      transfer(context.builder(), input, output);
  }
};

StepWriter::StepWriter(const StepList &list, LowerContext &lower, llvm::ArrayRef<Qubit> input,
                       llvm::ArrayRef<Qubit> output)
    : state_(std::make_unique<State>(list, lower, input, output)) {
  auto &ctx = state_->context;
  ctx.registers.resize(2 + list.fresh().size());
  ctx.storage.resize(2 + list.fresh().size());
  ctx.registers[Slot::input().id].assign(input.begin(), input.end());
  ctx.registers[Slot::output().id].assign(output.begin(), output.end());
  state_->stack.push_back({.block = list.root()});
}

StepWriter::~StepWriter() = default;

mlir::FailureOr<std::optional<PartAt>> StepWriter::next() {
  auto &writer = *state_;
  auto &ctx = writer.context;
  const auto &list = ctx.list;
  if (!writer.opened) {
    writer.opened = true;
    for (const BlockId index : list.opening())
      MARBLE_CHECK_OK(writeStep(ctx, list.steps()[index], Controls{}));
  }
  while (!writer.stack.empty()) {
    auto &frame = writer.stack.back();
    const auto ids = list.block(frame.block);
    if (writer.stack.size() == 1 && frame.position == list.transferAt())
      writer.moveOutput();
    if (frame.position == ids.size()) {
      if (frame.left.sign() > 0) {
        frame.left = frame.left - Integer(1);
        frame.position = 0;
        if (frame.binder) {
          frame.value = frame.value + frame.step;
          ctx.rebind(*frame.binder, frame.value);
        }
        continue;
      }
      if (frame.binder)
        ctx.unbind(*frame.binder);
      if (frame.scope)
        MARBLE_CHECK_OK(frame.scope->leave(ctx));
      if (writer.stack.size() == 1)
        for (const BlockId index : list.closing())
          MARBLE_CHECK_OK(writeStep(ctx, list.steps()[index], Controls{}));
      writer.stack.pop_back();
      continue;
    }
    const Step &step = list.steps()[ids[frame.position++]];
    const Controls enclosing = frame.controls;
    const Controls given = enclosing.of(step);
    if (step.kind == &part) {
      // Where the outer controls are off (uncontrolled, or inside a block that is), the part is written without them.
      PartAt at{.part = *step.part, .keepOuterControls = !given.outerOff};
      Wires wires = step.wires[0];
      // entry_loader_axes_swapped: the part's joined registers in the other order.
      if (planted(step) && wires.spans.size() == 2)
        std::swap(wires.spans[0], wires.spans[1]);
      MARBLE_CHECK(input, ctx.qubits(wires));
      at.input = *input;
      if (step.wires.size() > 1 && step.wires[1] != step.wires[0]) {
        MARBLE_CHECK(output, ctx.qubits(step.wires[1]));
        at.output = *output;
      } else {
        at.output = at.input;
      }
      if (step.wires.size() > 2) {
        MARBLE_CHECK(zero, ctx.qubits(step.wires[2]));
        at.zero = *zero;
      }
      return std::optional(std::move(at));
    }
    if (step.kind->enter) {
      State::Frame entered{.block = step.blocks.front(), .controls = given.within(addedControls(step))};
      if (step.kind->iterations) {
        MARBLE_CHECK(times, step.kind->iterations(ctx, step));
        if (times->sign() <= 0)
          continue;
        entered.left = *times - Integer(1);
        if (step.binder) {
          MARBLE_CHECK(first, ctx.count(step.values[1]));
          entered.binder = step.binder->id;
          entered.step = Integer(step.inverse ? -1 : 1);
          entered.value = step.inverse ? *first + *times - Integer(1) : *first;
        }
      }
      // A block step the rule writes without the outer controls (uncontrolled(...) around a
      // controlled step or a repeat) writes its whole block without them, as it is priced: they stay off until the
      // block ends, its own scope opened inside (a witness: stars under two outer controls wrote
      // `negctrl ctrl x a0[0], a4[0], tmp[0]` then `ctrl z tmp[0]` where the base writes `ctrl z a4[0], data[i]`).
      const llvm::SaveAndRestore entering(ctx.controls, given);
      auto off = step.keepOuterControls ? nullptr : std::make_unique<UncontrolledScope>(ctx.builder());
      auto scope = step.kind->enter(ctx, step);
      if (!scope)
        return ctx.internalError(step, "The condition's qubits must be resolved where written.");
      if (off) {
        off->inner = std::move(scope);
        entered.scope = std::move(off);
      } else {
        entered.scope = std::move(scope);
      }
      if (entered.binder)
        ctx.rebind(*entered.binder, entered.value);
      writer.stack.push_back(std::move(entered));
      continue;
    }
    MARBLE_CHECK_OK(writeStep(ctx, step, enclosing));
  }
  writer.moveOutput();
  // Storage held outside every scope: postselected after the transfer, in allocation order.
  for (const auto &opened : ctx.opened)
    if (opened.storage && !opened.slot)
      ctx.builder().postselect(opened.storage);
  ctx.opened.clear();
  return std::optional<PartAt>{};
}

mlir::LogicalResult writeAll(const StepList &list, LowerContext &lower, llvm::ArrayRef<Qubit> input,
                             llvm::ArrayRef<Qubit> output) {
  // One arena: the list's values (angles, found values' entries) are the lowering's, and the circuit builder makes and
  // reads its gates' angles in the MLIR context's (CircuitBuilder::exact). Two arenas would read an id of one in the
  // other, out of its range or another expression.
  if (&lower.builder.exact() != &lower.exact)
    return lower.reportInternalError("writing a step list",
                                     "A step list is written in the arena of the circuit builder's angles");
  StepWriter writer(list, lower, input, output);
  while (true) {
    MARBLE_CHECK(at, writer.next());
    if (!*at)
      return mlir::success();
    const auto &child = list.parts()[(*at)->part];
    if ((*at)->keepOuterControls) {
      MARBLE_CHECK_OK(child.write(lower, (*at)->input, (*at)->output));
    } else {
      const llvm::SaveAndRestore controls(lower.branches, {});
      MARBLE_CHECK_OK(child.write(lower, (*at)->input, (*at)->output));
    }
  }
}

// ---- exact values with binders ----

mlir::FailureOr<math::XId> exactValue(WriteContext &ctx, Value value, math::Powers powers, std::string_view what) {
  if (const auto taken = binderNameTaken(ctx.lower.names, ctx.list, ctx.bound))
    return ctx.lower.reportInternalError(ctx.list.header(),
                                         std::format("A program parameter is named {}, the name of a repeat's index in "
                                                     "the step list: rename the parameter",
                                                     *taken));
  auto names = withBinders(ctx.lower.names, ctx.list, ctx.bound);
  // One code of a register among the many a kind reads a stored value at: the point is not kept with the target's (it
  // would hold a copy of the names, a table among them, for each code); what is read at the code is kept with the
  // circuit being written, by the binders' names and values (LowerContext::readAtCodes).
  names.passing = ctx.visitingCodes;
  math::PointValues *atCode = nullptr;
  if (ctx.visitingCodes) {
    std::vector<std::string> binders;
    for (const auto &[id, bound] : ctx.bound)
      binders.push_back(std::format("{}={}", ctx.list.binderName(id), bound.text()));
    marble::sort(binders);
    std::string code = powers == math::Powers::open ? "open" : "numbers";
    for (const std::string &binder : binders)
      code += ';' + binder;
    atCode = &ctx.lower.readAtCodes[std::move(code)];
  }
  auto at = ctx.lower.exact.at(value, names, powers, atCode);
  if (!at)
    return ctx.lower.declineOrReportFault(std::format("writing {}", ctx.list.header()),
                                          std::format("cannot evaluate {}", what), at.error());
  return *at;
}

mlir::FailureOr<math::XId> exactValue(PriceContext &ctx, Value value,
                                      llvm::ArrayRef<std::pair<std::uint32_t, Integer>> bound, math::Powers powers) {
  // Read at one code of a register among the many its kind prices (a closed table's angles): a passing point.
  auto names = withBinders(ctx.fixed ? *ctx.fixed : math::Names{}, ctx.list, bound);
  names.passing = !bound.empty();
  auto at = ctx.exact.at(value, names, powers, bound.empty() ? nullptr : ctx.visit.at(bound, powers));
  if (!at)
    return mlir::emitError(ctx.queries.terms().here())
           << "circuit steps: " << ctx.list.header() << ": a value read at price is not a number of its binders";
  return *at;
}

// ---- part uses ----

std::vector<PartUse> partUses(const StepList &list) {
  std::vector<PartUse> uses;
  llvm::SmallVector<Condition, 2> conditions;
  // The controls of each part by the rule the writer and the pricer apply (Controls). A block's steps are read in
  // order and each step's inner blocks one after the other, the step's condition held while one is read.
  struct Frame {
    BlockId block;
    Controls enclosing;
    std::size_t at = 0;
    std::size_t inner = 0;
    bool inside = false;
  };
  llvm::SmallVector<Frame, 8> frames;
  frames.push_back({.block = list.root(), .enclosing = Controls{}});
  while (!frames.empty()) {
    Frame &frame = frames.back();
    const llvm::ArrayRef<BlockId> indices = list.block(frame.block);
    if (frame.at == indices.size()) {
      frames.pop_back();
      continue;
    }
    const Step &step = list.steps()[indices[frame.at]];
    if (frame.inside) {
      if (step.condition)
        conditions.pop_back();
      frame.inside = false;
      ++frame.inner;
    }
    const Controls given = frame.enclosing.of(step);
    if (step.kind == &part) {
      PartUse use{.part = *step.part, .controls = given.count, .keepOuterControls = !given.outerOff};
      use.wires.assign(step.wires.begin(), step.wires.end());
      use.conditions.assign(conditions.begin(), conditions.end());
      uses.push_back(std::move(use));
      ++frame.at;
      continue;
    }
    if (frame.inner == step.blocks.size()) {
      ++frame.at;
      frame.inner = 0;
      continue;
    }
    if (step.condition)
      conditions.push_back(*step.condition);
    frame.inside = true;
    const BlockId inner = step.blocks[frame.inner];
    frames.push_back({.block = inner, .enclosing = given.within(addedControls(step))});
  }
  return uses;
}

// ---- derived facts ----

bool findsFoundBounds(const StepList &list) {
  return !list.found().empty() || !list.parts().empty() ||
         llvm::any_of(list.steps(), [](const Step &step) { return step.kind && step.kind->foundBound; });
}

DerivedFacts derive(const StepList &list) {
  DerivedFacts facts;
  for (const auto &step : list.steps()) {
    if (step.kind->facts)
      step.kind->facts(step, facts);
    facts.sigma1 = facts.sigma1 || step.sigma1;
  }
  // The forms' fragments, outer steps before their blocks, each joined to the one before by its step's joiner.
  std::vector<const Step *> fragments;
  // A step is read before the steps of its blocks, which come before the step after it.
  llvm::SmallVector<BlockId, 16> pending(llvm::reverse(list.block(list.root())));
  while (!pending.empty()) {
    const Step &step = list.steps()[pending.pop_back_val()];
    // A fragment equal to the one before says nothing new (pieces of one decomposition in a row).
    if (!step.description.empty() && (fragments.empty() || fragments.back()->description != step.description))
      fragments.push_back(&step);
    for (const BlockId inner : llvm::reverse(step.blocks))
      pending.append(list.block(inner).rbegin(), list.block(inner).rend());
  }
  if (!fragments.empty()) {
    for (const auto &[position, fragment] : llvm::enumerate(fragments))
      facts.description += (position == 0 ? "" : fragment->joiner) + fragment->description;
    if (list.parts().size() == 1)
      facts.fallback = list.parts().front().isFallback();
    return facts;
  }
  if (list.parts().size() == 1) {
    const auto &child = list.parts().front();
    const std::string family(child.family());
    facts.description = child.isFallback()       ? family
                        : family == "diagonal"   ? std::string(child.detail())
                        : child.detail().empty() ? family
                                                 : family + "⟨" + std::string(child.detail()) + "⟩";
    // A part described within its use (ChildCircuit::describedWithin).
    if (!child.within().empty())
      facts.description = std::string(child.within()) + "⟨" + facts.description + "⟩";
    facts.fallback = child.isFallback();
    return facts;
  }
  // One found matrix held as its unitary completion, on the root among steps that move or close registers only: the
  // matrix is the completion's block, so the description is its bound's and, at σ₁ exactly, the subnormalization is
  // the largest singular value.
  // [transforms-bases] Orthogonal changes of basis (a fused core's bases, its code transpositions) and the move of the
  // input onto the output leave the completion's singular values: its bound is the sum's. A controlled step counts
  // only where its body holds nothing but these (a controlled unitary), never a completion, a postselect or a part.
  const auto isOrthogonal = [&](const Step &outer) -> bool {
    llvm::SmallVector<const Step *, 8> pending{&outer};
    while (!pending.empty()) {
      const Step &step = *pending.pop_back_val();
      if (step.kind == &basisRotations || step.kind == &xGate || step.kind == &moveOnto)
        continue;
      if (step.kind != &controlled)
        return false;
      for (const BlockId body : step.blocks)
        for (const BlockId inner : list.block(body))
          pending.push_back(&list.steps()[inner]);
    }
    return true;
  };
  const Step *completion = nullptr;
  bool onlyCompletion = true;
  for (const BlockId index : list.block(list.root())) {
    const Step &step = list.steps()[index];
    if (step.kind == &unitaryCompletion && !completion)
      completion = &step;
    else if (step.kind != &allocate && step.kind != &postselectZero && step.kind != &padding && step.kind != &swap &&
             step.kind != &phase && step.kind != &scopeBegin && step.kind != &scopeEnd && step.kind != &relabel &&
             !isOrthogonal(step))
      onlyCompletion = false;
  }
  if (completion && onlyCompletion &&
      llvm::count_if(list.steps(), [](const Step &step) { return step.kind == &unitaryCompletion; }) == 1) {
    if (const auto &core = completionOf(*completion).core) {
      facts.description = core->bound ? "A ≥ σ₁" : "σ₁";
      facts.sigma1 = !core->bound;
    }
    return facts;
  }
  // State preparations alone (with fresh registers, swaps and phases): unprepare one state on the input and prepare
  // one onto the output, a rank-one matrix.
  const StatePreparation *prepared = nullptr;
  const StatePreparation *unprepared = nullptr;
  for (const auto &step : list.steps()) {
    if (step.kind == &state) {
      auto *&side = step.inverse ? unprepared : prepared;
      if (side)
        return facts;
      side = &stateOf(step);
    } else if (step.kind != &allocate && step.kind != &swap && step.kind != &phase && step.kind != &scopeBegin &&
               step.kind != &scopeEnd) {
      return facts;
    }
  }
  if (!prepared || !unprepared)
    return facts;
  const auto kind = [](const StatePreparation &side) { return side.table ? "table" : "uniform"; };
  facts.description = std::string(kind(*prepared)) + " ⊗ " + kind(*unprepared);
  facts.sigma1 = true;
  if (prepared->table || unprepared->table) {
    const auto values = [](const StatePreparation &side) {
      return side.preparation ? llvm::ArrayRef(side.preparation->values) : llvm::ArrayRef<math::XId>();
    };
    facts.fixedStates = FixedStateFactors{.rows = values(*prepared), .columns = values(*unprepared)};
  }
  return facts;
}

// ---- the plan of the adapter ----

std::optional<MissingPrice> StepPlan::missingPrice(math::ExactExprs &exact, const math::Names &names) const {
  for (const auto &premise : sizes) {
    // Today's exclusion rule: a premise excludes the size only where the size is decided at the target; where it is
    // not (a parameter without a value), the price is unknown and nothing is excluded.
    const auto size = exact.rational_at(premise.size, names);
    if (!size)
      return MissingPrice::unknown(size.error().message);
    const auto bound = exact.rational_at(premise.bound, names);
    if (!bound)
      return MissingPrice::unknown(bound.error().message);
    const bool holds = premise.atLeast ? !(*size < *bound) : *size == *bound;
    if (!holds)
      return MissingPrice::forPremise(math::Truth::no,
                                      std::format("the construction requires {} {} {} (here {})", premise.sizeText,
                                                  premise.atLeast ? "≥" : "=", bound->text(), size->text()));
  }
  for (const auto &step : list.steps())
    if (step.kind->missingPrice)
      if (auto missing = step.kind->missingPrice(step, exact, names))
        return missing;
  for (const auto &found : list.found())
    if (auto missing = found->missingPrice(exact, names))
      return missing;
  return std::nullopt;
}

std::optional<std::string> StepPlan::refusal(math::ExactExprs &exact, normalize::Queries &queries,
                                             const math::Names &names) const {
  for (const auto &child : list.parts())
    if (auto refused = child.cannotWriteAt(exact, queries, names))
      return refused;
  for (const auto &step : list.steps())
    if (step.kind->refusal)
      if (auto refused = step.kind->refusal(step, exact, queries, names))
        return refused;
  for (const auto &found : list.found())
    if (auto refused = found->refusal(exact, queries, names))
      return refused;
  return std::nullopt;
}

std::optional<std::string> StepPlan::foundRefusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                  const math::Names &names) const {
  for (const auto &child : list.parts())
    if (auto refused = child.cannotFindBoundAt(exact, queries, names))
      return refused;
  for (const auto &step : list.steps()) {
    const auto refusal = step.kind->foundRefusal ? step.kind->foundRefusal : step.kind->refusal;
    if (refusal)
      if (auto refused = refusal(step, exact, queries, names))
        return refused;
  }
  for (const auto &found : list.found())
    if (auto refused = found->foundRefusal(exact, queries, names))
      return refused;
  return std::nullopt;
}

mlir::LogicalResult StepPlan::foundBound(LowerContext &lower, math::Names &found) const {
  for (const auto &child : list.parts())
    MARBLE_CHECK_OK(child.findBound(lower, found));
  for (const auto &step : list.steps())
    if (step.kind->foundBound)
      MARBLE_CHECK_OK(step.kind->foundBound(step, lower, found));
  for (const auto &value : list.found())
    MARBLE_CHECK_OK(value->foundBound(lower, found));
  return mlir::success();
}

} // namespace marble::construct::steps
