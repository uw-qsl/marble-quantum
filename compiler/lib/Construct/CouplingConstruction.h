#pragma once

#include "Construct/BasisCircuitTerms.h"
#include "Construct/Declaration.h"
#include "Construct/PartsWords.h"

namespace marble::declaration {

// X = summand + rest on one register, where a small input space and a small output space hold everything the
// summand does and `rest` maps each into the other: inside those spaces X is a small matrix, the core, and outside
// them X is `rest` alone. The circuit turns the input space onto the lowest codes, writes the core there and rest's
// own circuit elsewhere, each branch scaled to the larger of the two subnormalizations, and turns the lowest codes
// onto the output space.
struct Coupling : Construction<{.family = "coupled", .name = ""}>, OfferedBySelection {
  struct FromSelection {
    unsigned width;                    // the register's qubits
    std::vector<TwoLevel> inputBasis;  // the rotations that take the input space onto the lowest codes
    std::vector<TwoLevel> outputBasis; // the same for the output space
    std::uint64_t inputDimension;
    std::uint64_t outputDimension;
    DenseCore core;     // the small matrix between the two spaces, completed to a unitary
    unsigned coreWidth; // the qubits of the register the core acts on
  };
  struct Prepared {
    Qubits data;
    // `rest`, as the circuit selection chose for it.
    Matrix rest;
    Formula restNormalization;
    // The two spaces, each a basis found as its rotations.
    Matrix inputs;
    Matrix outputs;
    Index inputDimension;
    Index outputDimension;
    // The core's unitary, written by unitary_completion on the lowest `coreWidth` qubits and one added qubit.
    Matrix core;
    Formula coreNormalization;
    Index coreWidth;
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &piece) const {
    const Matrix rest = part_chosen_by_selection(registers);
    const auto spaces = coupling_spaces(registers, piece.width, piece.inputBasis, piece.outputBasis,
                                        piece.inputDimension, piece.outputDimension, piece.core, piece.coreWidth);
    return Prepared{.data = column.qubits(),
                    .rest = rest,
                    .restNormalization = subnormalization_of(rest),
                    .inputs = spaces.inputs,
                    .outputs = spaces.outputs,
                    .inputDimension = spaces.input_dimension,
                    .outputDimension = spaces.output_dimension,
                    .core = spaces.core,
                    .coreNormalization = spaces.core_normalization,
                    .coreWidth = spaces.core_width};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return maximum(prepared.coreNormalization, prepared.restNormalization);
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits data = prepared.data;
    const Formula scale = subnormalization(prepared);
    // The turn that leaves a branch its share of the scale: amplitude part / scale stays on 0.
    const auto share_of = [&](Formula part) { return Formula(2) * acos(part / scale); };
    return with_fresh_qubits({Index(1), Index(1), Index(1)}, [&](const std::vector<Qubits> &fresh) {
      const Qubits outside = fresh[0];   // 1 where the data is outside the space at hand
      const Qubits amplitude = fresh[1]; // each branch's share of the scale
      const Qubits added = fresh[2];     // the core's added qubit
      return sequence({
          inverse(unitary_circuit_of(prepared.inputs, data)),
          compute(data >= prepared.inputDimension, outside),
          controlled_by(outside.bit(0) == 1, sequence({unitary_circuit_of(prepared.inputs, data),
                                                       rotate_y(amplitude.bit(0), share_of(prepared.restNormalization)),
                                                       circuit_of(prepared.rest, data),
                                                       inverse(unitary_circuit_of(prepared.outputs, data))})),
          controlled_by(outside.bit(0) == 0,
                        sequence({rotate_y(amplitude.bit(0), share_of(prepared.coreNormalization)),
                                  unitary_completion(prepared.core, prepared.coreNormalization,
                                                     joined({data.lowest(prepared.coreWidth), added}))})),
          compute(data >= prepared.outputDimension, outside),
          unitary_circuit_of(prepared.outputs, data),
          postselect_zero(outside),
          postselect_zero(amplitude),
          postselect_zero(added),
      });
    });
  }
};

} // namespace marble::declaration
