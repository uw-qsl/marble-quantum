#pragma once

// The map with fibres' match: ⟦c·[A(x) = y]⟧ with A many-to-one and a fibre x = g(y, z) that only rearranges bits, so
// the fibre's free part z can sit in its uniform state on fresh qubits: A(x) = x >> k (z the k low bits, α = 2^(k/2)),
// x mod 2^k (z the high bits, Z = ⌈m_x / 2^k⌉ values, α = √Z) and a projection of a product shape (z its other
// components, α = √ of their sizes). Each α is σ₁: the columns are orthogonal, of norms √|fibre|. The adjoint
// ⟦c·[x = A(y)]⟧ (as [i = j >> 1]), at the same α, is the inverse circuit: z's qubits un-prepared and postselected.
//
// Flags, each an indicator in the parameters so that the lemma is exact at every size: x >> k flags x ≥ m_x where some
// code of the narrow side reaches it, 2^(w(m_y) + k) > m_x, and the narrow side's padding where m_y·2^k < m_x leaves
// a padded y's fibre inside the rows (Range 8 ← Range 3 at k = 1 maps the padding code 3 onto rows 6 and 7);
// x mod 2^k flags x ≥ m_x where the top fibre is partial; a projection flags the narrow side's padding. The adjoints
// flag the wide side's padding (a held component's, for a projection: a free one's padding is orthogonal to its
// uniform state) and the narrow side where A reaches past it.

#include <optional>
#include <vector>

#include "Construct/OffsetTerms.h"
#include "Construct/RegisterCircuit.h"

namespace marble::construct {

struct FibreMatch {
  marble::declaration::FibreCoordinates coordinates;
  std::vector<math::ExprId> constants;
};

mlir::FailureOr<std::optional<FibreMatch>> readFibres(MatchContext &match, const normalize::Term &entry,
                                                      const normalize::Env &env);

} // namespace marble::construct
