#pragma once

#include "Construct/FixedMatrixTerms.h"

namespace marble::declaration {

// A block B of fixed rationals: a unitary whose first columns are [B/α; L], with one more qubit projected away.
struct Dense : Construction<{.family = "dense", .name = ""}> {
  struct Prepared {
    // The completion U of the block, as unitary_completion writes it, and its normalization α: the largest singular
    // value of B, or the rational bound just above it that the completion used.
    Matrix completion;
    Formula normalization;
    // The register U acts on besides its added qubit: the wider of the rows' and the columns' registers, and fresh
    // qubits where both are narrower than the block needs.
    Qubits data;
    Index freshData;
  };

  [[nodiscard]] EntryPattern lhs() const { return fixed_rational_entries(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    const auto block = fixed_block_completion(registers, row.qubits(), column.qubits());
    if (!block)
      return {};
    return Prepared{.completion = block->completion,
                    .normalization = block->normalization,
                    .data = block->data,
                    .freshData = block->fresh_data};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return prepared.normalization; }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    return with_fresh_qubits({prepared.freshData, Index(1)}, [&](const std::vector<Qubits> &fresh) {
      return sequence({
          unitary_completion(prepared.completion, prepared.normalization, joined({prepared.data, fresh[0], fresh[1]})),
          postselect_zero(fresh[1]),
          postselect_zero(fresh[0]),
      });
    });
  }
};

} // namespace marble::declaration
