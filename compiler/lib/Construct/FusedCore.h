#pragma once

#include "Construct/BasisCircuitTerms.h"
#include "Construct/Declaration.h"

namespace marble::declaration {

// The sum in orthogonal bases of the row and column spans: the circuit writes the inverse of the input basis, the
// core between them, and the output basis.
struct FusedCore : Construction<{.family = "fused sum", .name = "core"}>, OfferedBySelection {
  struct FromSelection {
    std::vector<math::Integer> rowExtents;
    std::vector<math::Integer> columnExtents;
    unsigned rowWidth;
    unsigned columnWidth;
    unsigned inputBits;
    BasisTurns rows;
    BasisTurns columns;
    std::vector<CodeTransposition> rowOrder;
    std::vector<CodeTransposition> columnOrder;
    DenseCore core;
  };
  struct Prepared {
    // The bases selection solved, found values: the circuit writes inverse(input), the input's transpositions, the
    // core, the output's transpositions last first, output.
    std::vector<ComponentBasis> input;
    std::vector<ComponentBasis> output;
    std::vector<Transposition> inputOrder;
    std::vector<Transposition> outputOrder; // last first
    // The core's unitary, written by unitary_completion on `data`, its fresh qubits and the added one.
    Matrix core;
    Formula normalization;
    Qubits data;
    Index freshData;
    // The input's qubits at and above inputBits are 0 and swapped out for the core's duration.
    Index inputBits;
    Index unusedHigh;
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &piece) const {
    if (piece.inputBits > piece.columnWidth || piece.rows.size() != piece.rowExtents.size() ||
        piece.columns.size() != piece.columnExtents.size())
      return {};
    auto bases = fused_core_bases(registers, column.qubits(), row.qubits(), piece.rowExtents, piece.columnExtents,
                                  piece.rowWidth, piece.columnWidth, piece.inputBits, piece.rows, piece.columns,
                                  piece.rowOrder, piece.columnOrder, piece.core);
    return Prepared{.input = std::move(bases.input),
                    .output = std::move(bases.output),
                    .inputOrder = std::move(bases.input_order),
                    .outputOrder = std::move(bases.output_order),
                    .core = bases.core,
                    .normalization = bases.normalization,
                    .data = bases.data,
                    .freshData = bases.fresh_data,
                    .inputBits = bases.input_bits,
                    .unusedHigh = bases.unused_high};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return prepared.normalization; }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    // Each component's change of basis: its tail, then its head under no control in force.
    const auto basis = [](const ComponentBasis &component) {
      return sequence({unitary_circuit_of(component.tail, component.part),
                       uncontrolled(unitary_circuit_of(component.head, component.part))});
    };
    return sequence({
        repeat(prepared.input, [&](const ComponentBasis &component) { return inverse(basis(component)); }),
        transpositions(column.qubits(), prepared.inputOrder),
        with_fresh_qubits({prepared.unusedHigh},
                          [&](const std::vector<Qubits> &above) {
                            const Qubits high = above[0];
                            return sequence({
                                swap(column.qubits().from(prepared.inputBits), high),
                                with_fresh_qubits({prepared.freshData, Index(1)},
                                                  [&](const std::vector<Qubits> &fresh) {
                                                    return sequence({
                                                        unitary_completion(prepared.core, prepared.normalization,
                                                                           joined({prepared.data, fresh[0], fresh[1]})),
                                                        postselect_zero(fresh[1]),
                                                        postselect_zero(fresh[0]),
                                                    });
                                                  }),
                                postselect_zero(high),
                            });
                          }),
        transpositions(row.qubits(), prepared.outputOrder),
        repeat(prepared.output, basis),
    });
  }

private:
  // Each transposition in turn: X on its bit where the register's other qubits hold the codes' bits.
  [[nodiscard]] static ReversibleCircuit transpositions(Qubits side, const std::vector<Transposition> &flips) {
    return repeat(flips, [&](const Transposition &flip) {
      return controlled_if(bits_hold(side, flip.others, flip.values), x(side.bit(flip.bit)));
    });
  }
};

} // namespace marble::declaration
