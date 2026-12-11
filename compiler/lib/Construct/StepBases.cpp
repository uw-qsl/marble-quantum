// A basis's rotations as a step (StepBases.h): priced by basesLemma, written by writeRotations.

#include "Construct/StepBases.h"

#include <format>

#include "Construct/FusedSides.h"
#include "Construct/RegisterCircuit.h"
#include "marble/Support/Check.h"

namespace marble::construct::steps {
namespace {

const BasisRotations &basisOf(const Step &step) { return *static_cast<const BasisRotations *>(step.payload.get()); }

bool sameBasis(const void *a, const void *b) {
  return *static_cast<const BasisRotations *>(a) == *static_cast<const BasisRotations *>(b);
}

mlir::LogicalResult priceBasis(PriceContext &ctx, const Step &step, PricePass) {
  const BasisRotations &basis = basisOf(step);
  const Value zero = ctx.exact.number(math::Rational(0));
  select::Inventory own{.width = ctx.width(step.wires.front()), .ancillas = zero, .temporaries = zero};
  basesLemma(ctx.exact, basis.rotations, basis.width, step.inverse, own);
  // Under the controls the walk gives the step (Controls), cancelling the outer ones where
  // they are off.
  appendUnderControls(ctx, step, std::move(own.groups));
  return mlir::success();
}

mlir::LogicalResult writeBasis(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(target, ctx.qubits(step.wires.front()));
  const BasisRotations &basis = basisOf(step);
  if (target->size() != basis.width)
    return ctx.internalError(step, std::format("A basis of {} qubits is written on {}.", basis.width, target->size()));
  writeRotations(ctx.builder(), *target, basis.rotations, step.inverse);
  return mlir::success();
}

} // namespace

const StepKind basisRotations{.name = "basis rotations",
                              .passes = 1U << static_cast<unsigned>(PricePass::gates),
                              .price = priceBasis,
                              .write = writeBasis,
                              .samePayload = sameBasis,
                              .writtenWires = 0b1,
                              .underControls = true};

bool acceptsBasis(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *found = parts.size() == 2 ? builder.found(parts[0]) : nullptr;
  return found && found->as<BasisRotations>();
}

mlir::LogicalResult emitBasis(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *found = builder.found(parts[0]);
  const auto *held = found ? found->as<BasisRotations>() : nullptr;
  const auto wires = builder.wires(parts[1]);
  if (!held || !wires)
    return builder.stop(node, "circuit_of a basis on qubits with no exact place");
  builder.emit(Step{.kind = &basisRotations,
                    .wires = {*wires},
                    .payload = std::make_shared<const BasisRotations>(*held),
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

mlir::LogicalResult stopNotBasis(StepBuilder &builder, Term node) {
  return builder.stop(node,
                      "unitary_circuit_of a matrix that holds no basis (not a unitary's circuit under this verb)");
}

} // namespace marble::construct::steps
