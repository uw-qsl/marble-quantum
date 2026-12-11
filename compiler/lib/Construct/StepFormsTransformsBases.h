#pragma once

// What group transforms-bases brings to the step list (StepList.h): the form of the verb `fourier_transform`, with its
// kind, listed in the group's block of the forms table (StepVerbs.cpp). Everything else the group's headers write
// (with_fresh_qubits, a coordinate's padding, postselect below an exact bound, unitary_completion of a found
// completion, postselect_zero, phase, move) is the core's forms and kinds.
//
// - fourier_transform(q, modulus[, twist]): one step of kind `fourierTransform`; its price is the lemma
//   (qftLemma, characterLemma, fourierInventory), its write `transform` (the QFT, the character block, the
//   Chinese-remainder glue and the odd transform), the block's register postselected at its end.

#include "Construct/StepList.h"

namespace marble::construct::steps {

// Step layout: wires[0] = q; values[0] = the modulus, values[1] = the twist (a closed nonzero integer; 1 where the verb
// was written without one). Priced in PricePass::gates; has no inverse (the backward transform is twist -1).
extern const StepKind fourierTransform;

// The group's forms (listed in StepVerbs.cpp's table, the transforms-bases block).
[[nodiscard]] bool acceptsFourierTransform(const StepBuilder &builder, Term node);
mlir::LogicalResult emitFourierTransform(StepBuilder &builder, Term node);

// The summation lemma of a repeat over the bits j of a register whose body is a phase at c pi / 2^(n - 1 - j): the
// bits' classes by the angle's 2-adic valuation (listed in StepList.cpp's transforms-bases block of the lemmas).
[[nodiscard]] std::optional<std::vector<select::GateGroup>> bitPhases(PriceContext &ctx, const Step &body,
                                                                      const select::GateGroup &group,
                                                                      const Binder &binder, Value count, Value first);

} // namespace marble::construct::steps
