#pragma once

// The gather: ⟦Π_d [x_d = (e_d + t_d) mod M_d]⟧ from (e_1 .. e_D, z) to x, z on a parameter-free range
// c, t_d = z or T_d[z] for an index table T_d of constant entries, or plain, ⟦Π_d [x_d = e_d + t_d]⟧ with no modulus
// (free boundaries, where a node at an edge has fewer preimages). And its mirror from x to (e, z). At α = √c, since an
// interior x has c preimages, one per z.

#include <optional>
#include <span>

#include "Construct/OffsetTerms.h"
#include "Construct/RegisterCircuit.h"

namespace marble::construct {

// A table's largest offset t̄ (its entries at least 0: an offset below 0 would need an element below the grid), or none
// where an entry is below 0.
std::optional<math::Integer> offsetTop(std::span<const math::Integer> offsets);

// The tight gather: comp a plain gather (free boundaries) whose cell is a box, each dimension's
// offset 0 or 1 and every corner of {0,1}^D one value of z, built on the offset bits b (bit d dimension d's) in z's
// place: each node reached with amplitude 1/√(its elements), forward ⟨x|B|e, b⟩ = [x = e +
// b]/√m_x with m_x = Π_d (2 inside, 1 at an end), the mirror its transpose; α = 1. It encodes D^−½·G (D the nodes'
// element counts), not G, so no class takes it as G's: the classes' route builds it into its own product
// (SelectionBoundaryRegime.cpp). `bits[z]` is corner z's offset bits, by which the caller relabels its block.
struct TightGather {
  Leaf leaf;
  std::vector<std::size_t> bits;
  bool mirror = false; // from x to (e, b): a product's right factor; else its left
};
mlir::FailureOr<std::optional<marble::declaration::IndependentOffsets>>
readIndependentOffsets(MatchContext &match, const normalize::Term &entry, const normalize::Env &env);

} // namespace marble::construct
