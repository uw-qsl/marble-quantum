#pragma once

// A comprehension's formula distributed into terms (EntryTerms.h): each term a product of a closed
// coefficient, the powers of the rows' and columns' variables, and brackets (equalities and strict inequalities).

#include <map>
#include <optional>
#include <vector>

#include "Certify/Failures.h"
#include "Normalize/Queries.h"
#include "marble/math/ExactExpr.h"

namespace marble::certify {

// (is a row variable, component of the shape)
using VarKey = std::pair<bool, std::size_t>;

struct Partial {
  std::vector<math::XId> coefficient;
  std::map<VarKey, std::uint32_t> powers;
  std::vector<math::ExprId> brackets;
};

// The most terms a formula is distributed into (a witness's sums are made for each): 2^8, eight brackets' two cases
// each; a formula that distributes into more is declined.
inline constexpr std::size_t kMostTerms = 256;

// `formula`'s terms under comp's scope (the variables comp.row and comp.col), or none where a factor reads them other
// than as a bracket or a polynomial.
std::optional<std::vector<Partial>> expand(normalize::Queries &queries, Failures &failures, math::ExactExprs &x,
                                           const normalize::Term &comp, const normalize::Env &env,
                                           math::ExprId formula);

// Whether a power or an operation symbol has an argument that reads comp's row or column variable.
bool readsAxes(const math::Context &ctx, const normalize::Term &comp, const math::Symbol &sym);

} // namespace marble::certify
