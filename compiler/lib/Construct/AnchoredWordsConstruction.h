#pragma once

#include <vector>

#include "Construct/IndexedConstructionTerms.h"
#include "Construct/RegisterConstructionTerms.h"

namespace marble::declaration {

// A sum over one tuple of indices, with a weight or none, of monomials, each a word of one-qubit gates at qubits the
// tuple names: prepare the indices, choose a monomial by a register prepared with the square roots of the
// coefficients' magnitudes, apply its word at the indices' values with the coefficient's phase, and undo the two
// preparations.
struct AnchoredWords : Construction<{.family = "anchored", .name = "indexed family"}>, OfferedBySelection {
  struct FromSelection {
    const std::vector<Monomial> &monomials;
  };
  struct Prepared {
    std::vector<Index> extents;        // each index's number of values
    std::vector<Matrix> weight;        // the weight the indices carry, where they carry one
    Formula total;                     // the sum of its magnitudes; with no weight, the number of index tuples
    Matrix words;                      // a word for each monomial; a word's operator for each value of the indices
    std::vector<Formula> coefficients; // each monomial's coefficient
    std::vector<Formula> amplitudes;   // the square roots of their magnitudes
    Formula magnitudes;                // the sum of their magnitudes
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &piece) const {
    const auto terms = indexed_words(registers, piece.monomials);
    if (!terms)
      return {};
    return Prepared{.extents = terms->extents,
                    .weight = terms->weight,
                    .total = terms->total,
                    .words = terms->words,
                    .coefficients = terms->coefficients,
                    .amplitudes = terms->amplitudes,
                    .magnitudes = terms->magnitudes};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return prepared.total * prepared.magnitudes;
  }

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
      // Monomial m's word at the indices' values, then its coefficient's phase.
      const auto word = [&](Index monomial) {
        return sequence({for_each_value_of(joined(indices),
                                           [&](Index tuple) {
                                             return pauli_word(value_at(value_at(prepared.words, monomial), tuple),
                                                               system);
                                           }),
                         phase(arg(value_at(prepared.coefficients, monomial)))});
      };
      return sequence({
          x(root),
          uncontrolled(prepare),
          sign,
          chosen_word(prepared, root, word),
          uncontrolled(inverse(prepare)),
          x(root),
          repeat(places(indices.size()), [&](const std::size_t &index) { return postselect_zero(indices[index]); }),
          postselect_zero(fresh.back()),
      });
    });
  }

private:
  // One monomial: its word under the root. Several: a register that chooses among them, and a copy of the root for
  // the choice, since running over the register's values changes the qubit it runs under and the words read the root.
  template <class Word> [[nodiscard]] static Circuit chosen_word(const Prepared &prepared, Qubit root, Word word) {
    const Index monomials(prepared.coefficients.size());
    if (prepared.coefficients.size() == 1)
      return uncontrolled(controlled_by(root, word(Index(0))));
    return with_fresh_qubits(width_of(Range(monomials)), [&](Qubits choice) {
      return sequence({
          uncontrolled(prepare_state(prepared.amplitudes, choice)),
          with_fresh_qubits(
              1,
              [&](Qubits copy) {
                return sequence({
                    uncontrolled(controlled_by(root, x(copy))),
                    uncontrolled(controlled_by(
                        root, controlled_by(copy.bit(0), for_each_value_of(choice, Range(monomials), word)))),
                    uncontrolled(controlled_by(root, x(copy))),
                });
              }),
          uncontrolled(inverse(prepare_state(prepared.amplitudes, choice))),
      });
    });
  }
  // 0, 1, ..., count - 1: the places of a list the circuit runs over.
  [[nodiscard]] static std::vector<std::size_t> places(std::size_t count) {
    std::vector<std::size_t> all(count);
    for (std::size_t place = 0; place < count; ++place)
      all[place] = place;
    return all;
  }
};

} // namespace marble::declaration
