#pragma once

#include "Construct/AnchoredPlan.h"
#include "Construct/AnchoredStars.h"
#include "Construct/Diagonalization.h"
#include "Construct/RegisterTerms.h"

namespace marble::construct {
class TranslatedPauliRegisters;
} // namespace marble::construct

namespace marble::declaration {

using construct::anticommute;
using construct::BalancedPauliRotations;
using construct::DenseWindow;
using construct::FamilyGroup;
using construct::FourierStencil;
using construct::IndexedPauliProducts;
using construct::IndexWeight;
using construct::Monomial;
using construct::Site;
using construct::StarSite;

[[nodiscard]] std::vector<FamilyGroup> shared_index_groups(const std::vector<Monomial> &monomials);
[[nodiscard]] std::optional<math::PolyId> system_qubit_count(const EntryRegisters &registers);
[[nodiscard]] std::optional<math::PolyId> flat_system_qubit_count(const EntryRegisters &registers);
[[nodiscard]] math::XId index_tuple_cardinality(const EntryRegisters &registers, llvm::ArrayRef<math::PolyId> extents);
[[nodiscard]] bool register_read_failed(const EntryRegisters &registers);

[[nodiscard]] std::optional<IndexedPauliProducts> indexed_pauli_products(const EntryRegisters &registers,
                                                                         const FamilyGroup &group);
[[nodiscard]] std::optional<IndexWeight> sum_of_index_weights(const EntryRegisters &registers,
                                                              const FamilyGroup &group);
[[nodiscard]] std::optional<FamilyGroup> reindex_for_smaller_window(const EntryRegisters &registers,
                                                                    const FamilyGroup &group);
[[nodiscard]] std::optional<DenseWindow> dense_window(const EntryRegisters &registers, const FamilyGroup &group);
[[nodiscard]] bool shifts_indices(const DenseWindow &window);
[[nodiscard]] std::vector<math::XId> coefficient_moduli(const EntryRegisters &registers,
                                                        const IndexedPauliProducts &products);

[[nodiscard]] std::optional<construct::ProductsOfGatesWithEarlierQubitSigns>
products_with_earlier_qubit_signs(const EntryRegisters &registers, const std::vector<Monomial> &monomials);
[[nodiscard]] std::optional<construct::WeightedProductsOfGatesWithEarlierQubitSigns>
weighted_products_with_earlier_qubit_signs(const EntryRegisters &registers, const std::vector<Monomial> &monomials);
[[nodiscard]] bool has_x_heads(const construct::ProductsOfGatesWithEarlierQubitSigns &products);
[[nodiscard]] std::optional<construct::TranslationsOfPauliMembers>
relative_pauli_members(const EntryRegisters &registers,
                       const construct::ProductsOfGatesWithEarlierQubitSigns &products);
[[nodiscard]] math::XId euclidean_norm(const EntryRegisters &registers, llvm::ArrayRef<math::XId> values);

struct SignedCoefficients {
  std::vector<bool> negative;
  std::vector<std::size_t> nonzero;
  std::vector<math::XId> moduli;
};
[[nodiscard]] std::optional<SignedCoefficients> signed_coefficients(const EntryRegisters &registers,
                                                                    llvm::ArrayRef<math::XId> values);
[[nodiscard]] BalancedPauliRotations balanced_pauli_rotations(const EntryRegisters &registers,
                                                              const SignedCoefficients &coefficients);
[[nodiscard]] std::vector<Site> window_sites(llvm::ArrayRef<std::vector<StarSite>> members,
                                             llvm::ArrayRef<std::size_t> retained, Site head);

[[nodiscard]] std::optional<FourierStencil>
translated_xy_hops(const EntryRegisters &registers,
                   const construct::WeightedProductsOfGatesWithEarlierQubitSigns &products);
[[nodiscard]] bool all_coefficients_are_zero(const EntryRegisters &registers, const FourierStencil &stencil);
[[nodiscard]] bool has_equal_mirror_coefficients(const EntryRegisters &registers, const FourierStencil &stencil);

struct FoundSum {
  std::uint32_t id;
  ExactNumber value;
};
[[nodiscard]] FoundSum found_sum(const EntryRegisters &registers, normalize::TermId term);
[[nodiscard]] construct::FourierEnergyOperands fourier_energy_operands(const FourierStencil &hops, math::XId width,
                                                                       FoundSum sum);

// The one-body matrix of the translated hops, held as their stencil with the found sum of its eigenvalues' magnitudes
// (diagonal_in_basis reads its eigenvalues in the torus's Fourier basis, exactly, per size).
[[nodiscard]] Matrix hopping_matrix(const EntryRegisters &registers, construct::FourierEnergyOperands operands);
// The Fourier basis of a torus's two coordinates of `side` values each, the identity on its `lanes`.
[[nodiscard]] Matrix torus_fourier_basis(const EntryRegisters &registers, std::int64_t lanes, math::XId side);
// A translation-invariant one-body operator diagonal in the momentum basis, in the nouns a header writes with: the
// torus's lanes and its side (a power of 2), the one-body matrix of the translated hops, the Fourier basis of the
// torus's two coordinates and the sum of the magnitudes of the eigenvalues.
struct MomentumBasisTerms {
  Index lanes;
  Index side;
  Matrix hopping;
  Matrix basis;
  Formula energies;
};
// None where the monomials are not translated hops on one torus with a sum of eigenvalues to read.
[[nodiscard]] std::optional<MomentumBasisTerms>
momentum_basis_terms(const EntryRegisters &registers, const std::vector<Monomial> &monomials, normalize::TermId term);
// A common head Pauli times a sum of anticommuting members translated over a two-lane torus, in the nouns a header
// writes with: the torus's lanes and side, the window's sites the members act on (columns and rows, the anchor at
// column 1, row 1), the norm of the retained members' weights, the cascade's rotations (each a generator and an angle),
// the carrier member and the head's Majorana at the anchor, each in the window's frame.
struct PauliCascadeTerms {
  Index lanes;
  Index side;
  std::vector<Index> columns;
  std::vector<Index> rows;
  Formula weight_norm;
  std::vector<Matrix> generators;
  std::vector<Formula> angles;
  Matrix carrier;
  Matrix head;
};
// None where the monomials are not such a star.
[[nodiscard]] std::optional<PauliCascadeTerms> pauli_cascade_terms(const EntryRegisters &registers,
                                                                   const std::vector<Monomial> &monomials);
// A star's realisation read from its members (Stars): the window's targets (the anchor at (1, 1)), the cascade, the
// signs; and a Pauli word of its window held as found (a rotation's generator, the carrier, the head).
[[nodiscard]] construct::TranslatedPauliOperands
translated_pauli_operands(const EntryRegisters &registers, const construct::TranslationsOfPauliMembers &members,
                          const SignedCoefficients &coefficients, math::XId width);
[[nodiscard]] Matrix torus_pauli(const EntryRegisters &registers, const construct::TranslatedPauliOperands &star,
                                 construct::TorusPauliRole role, std::size_t rotation = 0);
using construct::TorusPauliRole;

// What a family of operators indexed by one tuple is read as where the monomials' sum is one operator on a window of
// qubits its anchors name, in the nouns its header writes with: each index's number of values; the weight the
// indices carry (a found diagonal over the index tuples; none: no weight) and its total (the sum of its magnitudes,
// or the number of tuples); the window (a found matrix: its anchors and the unitary completion of the sum), its
// subnormalization, the number of its anchors and the qubits of its unitary. The window as written, then the same
// with the indices translated for a smaller window where that helps; none where the family is no such sum. Under a
// weight only a window that leaves the index registers as they are is read.
struct IndexedWindowTerms {
  std::vector<Index> extents;
  std::vector<Matrix> weight;
  Formula total;
  Matrix window;
  Formula bound;
  Index anchors;
  Index work_width;
};
[[nodiscard]] std::vector<IndexedWindowTerms> indexed_windows(const EntryRegisters &registers,
                                                              const std::vector<Monomial> &monomials);

// What a family of operators indexed by one tuple is read as where each monomial is a word of one-qubit gates at
// qubits the tuple names, in the nouns its header writes with: each index's number of values; the weight the indices
// carry and its total (as above); the words (a found matrix: a word for each monomial, its operator at each value of
// the indices), each word's coefficient, the amplitudes of the state that chooses among the words (the square roots
// of the coefficients' magnitudes), and the sum of those magnitudes. None where the family is no such sum.
struct IndexedWordsTerms {
  std::vector<Index> extents;
  std::vector<Matrix> weight;
  Formula total;
  Matrix words;
  std::vector<Formula> coefficients;
  std::vector<Formula> amplitudes;
  Formula magnitudes;
};
[[nodiscard]] std::optional<IndexedWordsTerms> indexed_words(const EntryRegisters &registers,
                                                             const std::vector<Monomial> &monomials);

using construct::IndexedOperatorOperands;
using construct::TranslatedPauliOperands;

} // namespace marble::declaration
