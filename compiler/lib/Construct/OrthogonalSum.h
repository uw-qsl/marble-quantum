#pragma once

#include "Construct/BasisCircuitTerms.h"
#include "Construct/Declaration.h"

namespace marble::declaration {

// The sum L^T D R of orthogonal bases L and R and a diagonal D on few codes.
struct FusedSum : Construction<{.family = "fused sum", .name = "orthogonal"}>, OfferedBySelection {
  struct FromSelection {
    std::vector<math::Integer> extents;
    BasisTurns left;
    BasisTurns right;
    KeyedAmplitudes diagonal;
    std::vector<std::size_t> sharedPrefix;
    math::XId maximum;
  };
  struct Prepared {
    // The bases selection solved, found values: the circuit writes inverse(right), the diagonal, left. The first
    // rotations both bases share take no control in force.
    std::vector<ComponentBasis> right;
    std::vector<ComponentBasis> left;
    // D / A on the keys' register, one found matrix for each way of writing it, in the order selection prices them:
    // the multiplexed rotations of the table first, then each decision tree on its few nonzero codes.
    std::vector<Matrix> diagonals;
    Formula maximum;
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &piece) const {
    auto bases = orthogonal_sum_bases(registers, column.qubits(), piece.extents, piece.right, piece.left,
                                      piece.diagonal, piece.sharedPrefix, piece.maximum);
    if (!bases)
      return {};
    return Prepared{.right = std::move(bases->right),
                    .left = std::move(bases->left),
                    .diagonals = std::move(bases->diagonals),
                    .maximum = bases->maximum};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return prepared.maximum; }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    // Each component's change of basis: its tail, then its head under no control in force. The input stage inverts
    // each component on its own: the inverse of the whole repeat would put every head before every tail.
    const auto basis = [](const ComponentBasis &component) {
      return sequence({unitary_circuit_of(component.tail, component.part),
                       uncontrolled(unitary_circuit_of(component.head, component.part))});
    };
    std::vector<Circuit> candidates;
    candidates.reserve(prepared.diagonals.size());
    for (const Matrix &diagonal : prepared.diagonals)
      candidates.push_back(sequence(
          {repeat(prepared.right, [&](const ComponentBasis &component) { return inverse(basis(component)); }),
           circuit_of(diagonal, column.qubits()), repeat(prepared.left, basis), move(column.qubits(), row.qubits())}));
    return alternatives(candidates);
  }
};

} // namespace marble::declaration
