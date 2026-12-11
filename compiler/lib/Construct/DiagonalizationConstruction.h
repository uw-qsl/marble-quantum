#pragma once

#include <vector>

#include "Construct/IndexedConstructionTerms.h"
#include "Construct/RegisterConstructionTerms.h"

namespace marble::declaration {

// A translation-invariant one-body operator, diagonal in the momentum basis: prepare a lane uniformly and a momentum
// with amplitude sqrt|eigenvalue|, change the modes to the momentum basis, flip the sign of the mode at the prepared
// lane and momentum (with the sign of its eigenvalue), change back, unprepare.
struct Diagonalization : Construction<{.family = "diagonalization", .name = "momentum basis"}>, OfferedBySelection {
  struct FromSelection {
    const std::vector<Monomial> &monomials;
    normalize::TermId term;
  };

  struct Prepared {
    Index lanes;      // the torus's lanes
    Index side;       // its side L, a power of 2: the modes are lane * L^2 + x * L + y
    Matrix hopping;   // the one-body matrix of the translated hops
    Matrix basis;     // the Fourier basis of the torus's two coordinates (the identity on the lanes)
    Formula energies; // the sum of the magnitudes of its eigenvalues
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &piece) const {
    const auto terms = momentum_basis_terms(registers, piece.monomials, piece.term);
    if (!terms)
      return {};
    return Prepared{.lanes = terms->lanes,
                    .side = terms->side,
                    .hopping = terms->hopping,
                    .basis = terms->basis,
                    .energies = terms->energies};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return (Formula(prepared.lanes) / 2) * prepared.energies;
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Index bits = width_of(Range(prepared.side));
    const Index momenta = prepared.side * prepared.side;
    const Qubits modes = column.qubits().lowest(prepared.lanes * momenta);
    const std::vector<Index> widths{Index(1), Index(1), width_of(Range(prepared.lanes)), 2 * bits};
    return with_fresh_qubits(widths, [&](const std::vector<Qubits> &fresh) {
      const Qubit root = fresh[0].bit(0); // holds the controls in force: everything else runs under its own
      const Qubit parity = fresh[1].bit(0);
      const Qubits lanes = fresh[2];
      const Qubits momentum = fresh[3];
      const auto eigenvalue = [&](Index k) { return diagonal_in_basis(prepared.hopping, prepared.basis, k); };
      const ReversibleCircuit lanesState = prepare_state(uniform(prepared.lanes), lanes);
      const ReversibleCircuit weights = prepare_state([&](Index k) { return abs(eigenvalue(k)); }, momentum);
      const ReversibleCircuit toMomenta = inverse(change_mode_basis(modes, prepared.basis, parity));
      const Circuit select = controlled_by(
          root, for_each_value_of(joined({momentum.lowest(bits), momentum.from(bits), lanes}),
                                  Range(prepared.lanes * momenta), [&](Index mode) {
                                    return sequence(z(modes.bit(mode)), phase(arg(-eigenvalue(mod(mode, momenta)))));
                                  }));
      // each preparation holds the next, so they are undone in the reverse order
      const Circuit body =
          compute_use_uncompute(lanesState, compute_use_uncompute(weights, compute_use_uncompute(toMomenta, select)));
      return sequence({x(root), uncontrolled(body), x(root), postselect_zero(fresh[0]), postselect_zero(fresh[1]),
                       postselect_zero(fresh[2]), postselect_zero(fresh[3])});
    });
  }
};

} // namespace marble::declaration
