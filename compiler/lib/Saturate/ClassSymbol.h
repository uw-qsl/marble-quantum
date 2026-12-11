#pragma once

// A class read as a circulant (the σ₁ certificate's symbol): a sum of cyclic shifts Σ_d c_d·S^(d_1) ⊗ … ⊗ S^(d_r), S
// the shift by one modulo m_j on component j, read through the class's nodes: a periodic stencil (Stencil.h), a ⊗, a
// sum on the same moduli, or a scale by a closed factor. The certificate's bounds and the symbol route's candidate
// share this one reader, so they agree on the symbol.

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "Saturate/EGraph.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"

namespace marble::saturate {

struct ClassSymbol {
  std::vector<math::PolyId> moduli;
  std::map<std::vector<math::Integer>, math::XId> terms; // the coefficients as exact expressions (consts left open)
  // by parameter, the size from which the matrix is this symbol's (a Toeplitz matrix's ends in order; the
  // certificate's Thresholds), the latest of its parts'
  std::map<std::string, math::Integer> from;
};

class ClassSymbols {
public:
  ClassSymbols(const EGraph &graph, normalize::Queries &queries, math::ExactExprs &x)
      : graph_(graph), queries_(queries), x_(x) {}

  // c's symbol through the first of its nodes that gives one; none where none does. Each class once, unless a budget
  // cut its reading short (math::BudgetCuts: read again when asked again); a class met on its own path (a cycle) gives
  // none.
  std::optional<ClassSymbol> of(ClassId c);

private:
  // of's step on the shared frames: classes nest as deep as the program's terms.
  Traversal<std::optional<ClassSymbol>> ofStep(ClassId c);
  const EGraph &graph_;
  normalize::Queries &queries_;
  math::ExactExprs &x_;
  std::map<std::uint32_t, std::optional<ClassSymbol>> symbols_;
  std::vector<std::uint32_t> reading_;
};

} // namespace marble::saturate
