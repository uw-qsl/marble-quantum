#pragma once

#include "Construct/DiagonalEntryTerms.h"

namespace marble::declaration {

// The kept fraction of M in [0, A) below g(row) = 2^s·row + b is g(row)/A.
struct ComparatorDiagonal : Construction<{.family = "diagonal", .name = "comparator"}> {
  struct Prepared {
    // g(row) = 2^shift · row + offset.
    Index shift;
    Index offset;
    // A = g(last row): the number of sampled values.
    Index samples;
    Formula coefficient;
  };

  [[nodiscard]] EntryPattern lhs() const { return diagonal_entries(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    const auto terms = comparator_terms(registers);
    if (!terms)
      return {};
    return Prepared{
        .shift = terms->shift, .offset = terms->offset, .samples = terms->samples, .coefficient = terms->coefficient};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.coefficient) * prepared.samples;
  }

  // Keep the rows (the padding flags), compute g(row) into a threshold register, sample a value below A uniformly,
  // keep it where it is below the threshold, and uncompute.
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Range values = Range(prepared.samples + 1);
    return sequence({
        postselect(column.qubits().in(row.range())),
        with_fresh_qubits(
            width_of(values),
            [&](Qubits threshold) {
              return sequence({
                  compute_use_uncompute(
                      sequence({copy(column.qubits(), threshold.slice(prepared.shift, column.qubits().width())),
                                add(threshold, prepared.offset)}),
                      with_fresh_qubits(width_of(values),
                                        [&](Qubits sample) {
                                          return sequence({
                                              compute_use_uncompute(
                                                  prepare_state(uniform(prepared.samples), sample),
                                                  with_fresh_qubits(1,
                                                                    [&](Qubits flag) {
                                                                      return sequence(
                                                                          {compute(sample >= threshold, flag),
                                                                           postselect_zero(flag)});
                                                                    })),
                                              postselect_zero(sample),
                                          });
                                        })),
                  postselect_zero(threshold),
              });
            }),
        phase(arg(prepared.coefficient)),
    });
  }
};

} // namespace marble::declaration
