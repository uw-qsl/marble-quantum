// A blocks node from a block family's header (Construct/BlockSumTerms.h): the term register's two preparations, the
// header's steps between them, and the node's own gates counted from those steps (Lower/LowerSteps.cpp writes them).

#include "CircuitSteps.h"
#include "BlocksPrepare.h"
#include "marble/Support/Check.h"

#include "Construct/Arithmetic.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::select {

using math::XId;

namespace {

// What the steps' own gates count: the term register's controls (each an AND chain), the flags' CNOTs, the swapped
// and the discarded units, and the level adders, in the order the steps run.
struct StepCounts {
  std::int64_t controls = 0;
  std::int64_t flagCnots = 0;
  std::vector<XId> swapped;
  std::vector<XId> discarded;
  std::vector<math::Integer> shifts;
  bool flag = false;
};

// A step that writes gates of its own (a control writes only through its body).
bool writesItself(const CircuitStep &step, unsigned levelWidth) {
  switch (step.kind) {
  case CircuitStep::Kind::whenCode:
  case CircuitStep::Kind::whenOneOf:
    return false;
  case CircuitStep::Kind::swap:
  case CircuitStep::Kind::part:
    return true;
  case CircuitStep::Kind::add:
    return !math::modulo_power2(step.shift, levelWidth).is_zero();
  case CircuitStep::Kind::discard:
    return step.first.width != XId{};
  }
  return false;
}

void count(const std::vector<CircuitStep> &steps, unsigned levelWidth, StepCounts &out) {
  forEachStep(steps, [&](const CircuitStep &step, unsigned) {
    switch (step.kind) {
    case CircuitStep::Kind::whenCode:
      if (stepWrites(step, levelWidth)) {
        ++out.controls;
      }
      break;
    case CircuitStep::Kind::whenOneOf: // the flag's equals, set and cleared, for each code
      out.flag = true;
      out.controls += 2 * static_cast<std::int64_t>(step.codes.size());
      out.flagCnots += 2 * static_cast<std::int64_t>(step.codes.size());
      break;
    case CircuitStep::Kind::swap:
      out.swapped.push_back(step.first.width);
      break;
    case CircuitStep::Kind::add:
      out.shifts.push_back(math::modulo_power2(step.shift, levelWidth));
      break;
    case CircuitStep::Kind::discard:
      if (step.first.width != XId{}) {
        out.discarded.push_back(step.first.width);
      }
      break;
    case CircuitStep::Kind::part:
      break;
    }
  });
}

} // namespace

std::vector<PartUse> partUses(const std::vector<CircuitStep> &steps) {
  std::vector<unsigned> codes;
  std::vector<std::size_t> opened; // the codes' length before each enclosing step's codes
  std::vector<PartUse> out;
  forEachStep(steps, [&](const CircuitStep &step, unsigned depth) {
    for (; opened.size() > depth; opened.pop_back()) {
      codes.resize(opened.back());
    }
    if (step.kind == CircuitStep::Kind::whenCode || step.kind == CircuitStep::Kind::whenOneOf) {
      opened.push_back(codes.size());
      codes.insert(codes.end(), step.codes.begin(), step.codes.end());
    } else if (step.kind == CircuitStep::Kind::part) {
      out.push_back(PartUse{.step = &step, .codes = codes});
    }
  });
  return out;
}

bool stepWrites(const CircuitStep &step, unsigned levelWidth) {
  if (writesItself(step, levelWidth)) {
    return true;
  }
  bool any = false;
  forEachStep(step.body, [&](const CircuitStep &inner, unsigned) { any = any || writesItself(inner, levelWidth); });
  return any;
}

mlir::FailureOr<RealizationRef> stepsNode(Combine &c, saturate::ClassId cls, MatrixType type, StepsPlan plan,
                                          const std::vector<RealizationRef> &parts) {
  math::ExactExprs &x = c.exact;
  const std::size_t codes = plan.rows.size();
  const auto levelWidth = static_cast<unsigned>(math::register_width(math::Integer(plan.levels)));
  const auto termWidth =
      static_cast<unsigned>(math::register_width(math::Integer(static_cast<std::int64_t>(codes) + 2)));
  const auto number = [&](std::int64_t v) { return x.number(math::Rational(v)); };
  StepCounts counts;
  count(plan.steps, levelWidth, counts);
  // the term register's controls sit beside the parts' ladders: a bound on the qubits
  const auto out = std::make_shared<Realization>(CountBound{});
  out->op = Op::blocks;
  out->cls = cls;
  out->type = type;
  const XId zero = number(0);
  const XId one = number(1);
  // the term register, and the flag qubit where a step runs under one of several codes
  out->own = Inventory{.width = zero, .ancillas = number(termWidth + (counts.flag ? 1 : 0)), .temporaries = zero};
  out->widthPlus = number(levelWidth);
  out->register_ = plan.dataWidth;
  out->times = one;
  mlir::FailureOr<std::vector<std::vector<XId>>> right =
      preparation(c, levelWidth, termWidth, plan.cols, plan.rightSquares, codes);
  mlir::FailureOr<std::vector<std::vector<XId>>> left =
      preparation(c, levelWidth, termWidth, plan.rows, plan.leftSquares, codes + 1);
  if (mlir::failed(right) || mlir::failed(left)) {
    return mlir::failure();
  }
  rotations(x, *right, false, out->own);
  rotations(x, *left, true, out->own);
  std::vector<XId> carries{zero};
  for (const math::Integer &shift : counts.shifts) {
    carries.push_back(
        construct::controlledAdderLemma(x, number(levelWidth), x.number(math::Rational(shift)), one, out->own));
  }
  // each control on the term register is an AND chain of w_T − 1, an equals' last with a CNOT
  out->own.groups.push_back(GateGroup{.kind = GateKind::andGate, .count = number(counts.controls * (termWidth - 1))});
  if (counts.flag) {
    out->own.groups.push_back(GateGroup{.kind = GateKind::x, .controls = 1, .count = number(counts.flagCnots)});
  }
  // the swaps of two spans, a qubit pair at a time, under their code's control; and the discarded spans swapped onto
  // as many fresh qubits under their flag
  out->own.groups.push_back(
      GateGroup{.kind = GateKind::swap, .inForce = 1, .count = counts.swapped.empty() ? zero : x.add(counts.swapped)});
  if (!counts.discarded.empty()) {
    const XId moved = x.add(counts.discarded);
    out->own.groups.push_back(GateGroup{.kind = GateKind::swap, .inForce = 1, .count = moved});
    out->own.ancillas = x.add(out->own.ancillas, moved);
  }
  out->blocks = Blocks{.rows = std::move(plan.rows),
                       .cols = std::move(plan.cols),
                       .levelWidth = levelWidth,
                       .termWidth = termWidth,
                       .alpha = plan.alpha,
                       .carries = x.max(carries),
                       .prepare = *std::move(right),
                       .unprepare = *std::move(left),
                       .shared = true,
                       .steps = std::move(plan.steps)};
  for (const RealizationRef &p : parts) {
    ++c.fallbackWork;
    out->efficient = out->efficient && p->efficient;
    out->holdsFallback = out->holdsFallback || p->holdsFallback;
    out->parts.push_back(p);
  }
  return RealizationRef(out);
}

} // namespace marble::select
