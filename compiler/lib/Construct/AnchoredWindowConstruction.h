#pragma once

#include <vector>

#include "Construct/IndexedConstructionTerms.h"
#include "Construct/RegisterConstructionTerms.h"

namespace marble::declaration {

// A sum over one tuple of indices, with a weight or none, of a small operator on a window of qubits the tuple names
// (its anchors): prepare the indices, bring the anchors' qubits to a work register, apply the operator's unitary
// there, take the qubits back.
struct AnchoredWindow : Construction<{.family = "anchored", .name = "indexed family"}>, OfferedBySelection {
  struct FromSelection {
    const std::vector<Monomial> &monomials;
  };
  struct Prepared {
    std::vector<Index> extents; // each index's number of values
    std::vector<Matrix> weight; // the weight the indices carry, where they carry one
    Formula total;              // the sum of the weight's magnitudes; with no weight, the number of index tuples
    Matrix window;              // the monomials' sum on the anchors' qubits, completed to a unitary
    Formula bound;              // its subnormalization
    Index anchors;              // the window's qubits
    Index workWidth;            // the qubits of its unitary: the anchors' and the added ones
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &piece) const {
    std::vector<Prepared> accepted;
    for (const IndexedWindowTerms &terms : indexed_windows(registers, piece.monomials))
      accepted.push_back(Prepared{.extents = terms.extents,
                                  .weight = terms.weight,
                                  .total = terms.total,
                                  .window = terms.window,
                                  .bound = terms.bound,
                                  .anchors = terms.anchors,
                                  .workWidth = terms.work_width});
    return Accepted<Prepared>(std::move(accepted));
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return prepared.total * prepared.bound; }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits system = column.qubits();
    std::vector<Index> widths;
    for (const Index extent : prepared.extents)
      // NOLINTNEXTLINE(performance-inefficient-vector-operation): a header writes no native arithmetic, a few entries
      widths.push_back(width_of(Range(extent)));
    widths.push_back(Index(1));
    return with_fresh_qubits(widths, [&](const std::vector<Qubits> &fresh) {
      const Qubit root = fresh.back().bit(0); // holds the controls in force: everything else runs under its own
      std::vector<Qubits> indices;
      for (const std::size_t index : places(prepared.extents.size()))
        indices.push_back(fresh[index]);
      // The indices' state: uniform on each, or with a weight the square roots of its magnitudes over the tuples;
      // the weight's sign is a phase under the root.
      const bool weighted = !prepared.weight.empty();
      const ReversibleCircuit prepare =
          weighted ? prepare_state(
                         [&](Index tuple) {
                           return power(abs(diagonal_entry(prepared.weight.front(), tuple)), Formula(1) / 2);
                         },
                         joined(indices))
                   : repeat(places(indices.size()), [&](const std::size_t &index) {
                       return prepare_state(uniform(prepared.extents[index]), indices[index]);
                     });
      const Circuit sign =
          weighted ? Circuit(uncontrolled(controlled_by(root, for_each_value_of(joined(indices),
                                                                                [&](Index tuple) {
                                                                                  return phase(arg(diagonal_entry(
                                                                                      prepared.weight.front(), tuple)));
                                                                                }))))
                   : Circuit(sequence());
      return sequence({
          x(root),
          uncontrolled(prepare),
          sign,
          with_fresh_qubits(prepared.workWidth,
                            [&](Qubits work) {
                              const ReversibleCircuit bring = gather(system, indices, anchor_positions(prepared.window),
                                                                     work.lowest(prepared.anchors));
                              return sequence({
                                  uncontrolled(controlled_by(root, bring)),
                                  unitary_completion(prepared.window, prepared.bound, work),
                                  uncontrolled(controlled_by(root, inverse(bring))),
                              });
                            }),
          uncontrolled(inverse(prepare)),
          x(root),
          repeat(places(indices.size()), [&](const std::size_t &index) { return postselect_zero(indices[index]); }),
          postselect_zero(fresh.back()),
      });
    });
  }

private:
  // 0, 1, ..., count - 1: the places of a list the circuit runs over.
  [[nodiscard]] static std::vector<std::size_t> places(std::size_t count) {
    std::vector<std::size_t> all(count);
    for (std::size_t place = 0; place < count; ++place)
      all[place] = place;
    return all;
  }
};

} // namespace marble::declaration
