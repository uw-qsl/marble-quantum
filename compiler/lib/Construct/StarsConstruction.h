#pragma once

#include <algorithm>
#include <iterator>
#include <vector>

#include "Construct/IndexedConstructionTerms.h"
#include "Construct/RegisterConstructionTerms.h"

namespace marble::declaration {

// A common head Pauli times a sum of anticommuting members, translated over a two-lane torus: prepare the anchor
// (lane, x, y) uniformly, bring its window to fixed sites, turn the carrier member into the members' normalized sum
// by a cascade of rotations around the carrier (under the root) and the head (under the root), take the window back.
struct Stars : Construction<{.family = "stars", .name = "Pauli cascade"}>, OfferedBySelection {
  struct FromSelection {
    const std::vector<Monomial> &monomials;
  };

  struct Prepared {
    Index lanes;                    // the torus's lanes (2)
    Index side;                     // its side L: the modes are lane * L^2 + x * L + y
    std::vector<Index> columns;     // the window's sites the members act on (the anchor at column 1, row 1)
    std::vector<Index> rows;        //
    Formula weightNorm;             // the norm of the retained members' weights
    std::vector<Matrix> generators; // the cascade's rotations in order: -i P_b P_a in the window's frame
    std::vector<Formula> angles;    // each one's angle theta (e^((theta / 2) P_b P_a))
    Matrix carrier;                 // the carrier member in the window's frame
    Matrix head;                    // -i times the head's Majorana at the anchor
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &piece) const {
    auto terms = pauli_cascade_terms(registers, piece.monomials);
    if (!terms)
      return {};
    return Prepared{.lanes = terms->lanes,
                    .side = terms->side,
                    .columns = std::move(terms->columns),
                    .rows = std::move(terms->rows),
                    .weightNorm = terms->weight_norm,
                    .generators = std::move(terms->generators),
                    .angles = std::move(terms->angles),
                    .carrier = terms->carrier,
                    .head = terms->head};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return Formula(prepared.lanes * prepared.side * prepared.side) * prepared.weightNorm;
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Index lanes = prepared.lanes;
    const Index side = prepared.side;
    const Qubits modes = column.qubits().lowest(lanes * side * side);
    const std::vector<Index> widths{width_of(Range(lanes)), width_of(Range(side)), width_of(Range(side)), Index(1)};
    return with_fresh_qubits(widths, [&](const std::vector<Qubits> &fresh) {
      const Qubit root = fresh[3].bit(0); // holds the controls in force: everything else runs under its own
      // the window's sites, each in both lanes; at the anchor (lane, x, y), the modes there (the anchor at (1, 1))
      std::vector<Qubits> homes;
      for (const std::size_t t : places(prepared.columns.size()))
        for (const int lane : {0, 1})
          homes.push_back(modes.slice(lane * side * side + prepared.columns[t] * side + prepared.rows[t], 1));
      const auto window = [&](const std::vector<Index> &anchor) {
        std::vector<Index> positions;
        for (const std::size_t t : places(prepared.columns.size()))
          for (const int lane : {0, 1})
            positions.push_back(side * side * mod(anchor[0] + lane, lanes) +
                                side * mod(anchor[1] + (prepared.columns[t] - 1), side) +
                                mod(anchor[2] + (prepared.rows[t] - 1), side));
        return positions;
      };
      const ReversibleCircuit prepare = sequence(
          prepare_state(uniform(lanes), fresh[0]), prepare_state(uniform(side), fresh[1]),
          prepare_state(uniform(side), fresh[2]), gather(modes, {fresh[0], fresh[1], fresh[2]}, window, joined(homes)));
      // e^((theta / 2) P_b P_a) = e^(-i (-theta) / 2 Q) for Q = -i P_b P_a: the cascade W' is at -theta, W'^dagger at
      // +theta in the reverse order
      const ReversibleCircuit undo = repeat(backwards(prepared.generators.size()), [&](const std::size_t &r) {
        return rotate_about(prepared.generators[r], modes, prepared.angles[r]);
      });
      const ReversibleCircuit turn = repeat(places(prepared.generators.size()), [&](const std::size_t &r) {
        return rotate_about(prepared.generators[r], modes, -prepared.angles[r]);
      });
      const Circuit act = sequence(undo, controlled_by(root, pauli_word(prepared.carrier, modes)), turn,
                                   controlled_by(root, pauli_word(prepared.head, modes)));
      return sequence({x(root), uncontrolled(compute_use_uncompute(prepare, act)), x(root), postselect_zero(fresh[0]),
                       postselect_zero(fresh[1]), postselect_zero(fresh[2]), postselect_zero(fresh[3])});
    });
  }

private:
  // 0, 1, ..., count - 1: the places of a list the circuit runs over; and the same backwards.
  [[nodiscard]] static std::vector<std::size_t> places(std::size_t count) {
    std::vector<std::size_t> all(count);
    for (std::size_t place = 0; place < count; ++place)
      all[place] = place;
    return all;
  }
  [[nodiscard]] static std::vector<std::size_t> backwards(std::size_t count) {
    std::vector<std::size_t> all = places(count);
    std::ranges::reverse(all);
    return all;
  }
};

} // namespace marble::declaration
