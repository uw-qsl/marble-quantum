#pragma once

// Rewriting formula trees, for the normalization rules: a variable replaced by a formula, a binder's variable given a
// value or made free, a free variable bound. Each builds new nodes in the arena and never edits one, and visits a node
// once for each binder depth it is reached at, so a shared formula is not walked as its tree. Bound variables are de
// Bruijn indices (Formula::bound, 1 the innermost binder). Images preserve the replaced sort. A scalar supplied for an
// Index is written as image div 1 when provably integral. An incompatible image gives error.misuse.

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "marble/math/Budget.h"
#include "marble/math/Error.h"
#include "marble/math/Formula.h"

namespace marble::math {

// A free variable, or one component of it, and the formula that replaces it. A variable over several axes is read by
// component: replacing the whole variable by a tuple gives each component its item, by a variable its component of
// the same number, and by another formula its projection.
struct Substitution {
  std::string name;
  std::vector<std::uint32_t> path; // empty: the whole variable
  ExprId image;
};

// e with each free variable that `substitutions` names replaced by its image. An image is a formula of e's own scope:
// under e's binders, the bound indices free in it move out as many binders.
std::expected<ExprId, Error> substitute(Formulas &formulas, ExprId e, std::span<const Substitution> substitutions,
                                        const Budget &budget = {});

// The body of a sum or a product with its variable given the value `image`, a formula of the binder's scope: the
// body where the binder stood (pinned-sum collapse). Made the free variable `$x` (an image that is a variable), the
// binder's variable is opened (sum lifting, the inner-sum product).
std::expected<ExprId, Error> instantiate(Formulas &formulas, ExprId body, ExprId image, const Budget &budget = {});

// e with the free variable `name` made the variable of a new binder around e: its body (selector pushing's
// Σ t. [x₀ = t]·[t = y₀]·m). The bound indices free in e move one binder out.
std::expected<ExprId, Error> abstract(Formulas &formulas, ExprId e, std::string_view name, const Budget &budget = {});

// e with each subformula of `images` replaced, where it occurs: a subformula that reads no bound variable, so that it
// means the same at every binder depth (index-map extraction's A, replaced by k + lo). An image is walked too, so a
// subformula of `images` inside another's image is replaced there as well (the exponential split's factor in another's
// pieces). error.misuse for a subformula that reads a bound variable, or an image that holds what it replaces.
std::expected<ExprId, Error> replace(Formulas &formulas, ExprId e, std::span<const std::pair<ExprId, ExprId>> images,
                                     const Budget &budget = {});

// The node f made with the units of its arguments left out: a sum's 0 summands (0 for none), a product's 1 factors (1
// for none), a − 0 made a and 0 − b made −b; and a product with a 0 factor, or a negation of 0, made 0. A unit is an
// integer or a decimal literal (0, 0.0), and the result has f's sort: a scalar unit goes only where a scalar argument
// stays (1.0 * N is kept), and a scalar product's 0 is 0.0. f's arguments are kept as they are; equal to f as a
// formula. For a rewriting that leaves units behind, as a substitution of 0 does (normalization's formulas as they
// read).
std::expected<ExprId, Error> without_units(Formulas &formulas, Formula f, const Budget &budget = {});

// e with every node's units left out (without_units), from its leaves up, each node once: i + 0 − 0 is i.
std::expected<ExprId, Error> pruned(Formulas &formulas, ExprId e, const Budget &budget = {});

// The free variables e reads, by name, each once, in the order the tree first reads them.
std::vector<std::string> free_variables(const Formulas &formulas, ExprId e);

} // namespace marble::math
