#pragma once

// The decider's local form (steps 2 and 3): the polynomial in its own numbered variables, the
// parameters shifted to their minima and the power symbols replaced. Internal to math/lib.

#include <cstdint>
#include <expected>
#include <vector>

#include "LocalPoly.h"
#include "Store.h"
#include "marble/math/Context.h"
#include "marble/math/Domain.h"
#include "marble/math/Formula.h"

namespace marble::math::detail {

// The variables of the local form: the parameters, then the power symbols, then one E per power symbol. A variable of
// e, free or bound by a binder around the question (a sum's body), is a natural number (its type is a product of
// Ranges), so steps 2 to 4 take it as a parameter of minimum 0; its extent, where the scope gives it, bounds it in
// step 5b (the atom table) and step 6.
struct LocalVariables {
  std::vector<SymbolId> params; // e's parameters, in exponents and arguments too, by name; then its variables
  std::size_t parameters = 0;   // params[0, parameters) are parameters, the rest variables
  std::vector<SymbolId> powers; // e's power symbols, in canonical order
  bool other = false;           // e has an opaque symbol
  [[nodiscard]] std::size_t vars() const { return params.size() + 2 * powers.size(); }
  [[nodiscard]] bool variable(std::size_t i) const { return i >= parameters; }
};

// e's variables, with the parameters of its variables' extents in `scope` too, which the witness search evaluates.
// Each variable e reads that `scope` bounds must be read by a component of its axes there: by none over one axis, by
// one of k over k (path_names_component); else error.misuse, rather than taking the variable as unbounded. The
// scope's variables are found by name in the scope's index, which is built once.
std::expected<LocalVariables, Error> local_variables_of(const Context &ctx, PolyId e, const IndexedScope &scope);
// Step 6: a point of {k_p, ..., k_p + 4}^P where e < 0 once e >= 0 at another, or nullopt; a variable takes the
// values of that box below its extent in `scope` at the point's parameters (none where the extent is 0 there: a
// Range is nonempty on the domain, not on the box), or 0 alone where the scope has none. Refused over the budget
// (Witness.cpp).
std::expected<std::optional<Assignment>, Error>
witness_search(const Context &ctx, PolyId e, const LocalVariables &variables, const Scope &scope, Meter &meter);
// p * scale in the local variables (scale clears p's denominators, so every coefficient is an integer): dense
// exponent vectors, charged to `meter` by their size.
std::expected<LocalPoly, Error> to_local(const Context &ctx, PolyId p, const LocalVariables &variables,
                                         const Integer &scale, Meter &meter);
// Step 2: p = k_p + p' for each parameter, refused over the term budget.
std::expected<LocalPoly, Error> shift(LocalPoly p, const LocalVariables &variables, const std::vector<Integer> &minima,
                                      Meter &meter);
// Shift every parameter of a quadratic together, visiting each written monomial once.
std::expected<LocalPoly, Error> shift_quadratic(LocalPoly p, const std::vector<Integer> &minima, Meter &meter);

// Step 3's lower bound of a prime's or a parameter's power (PowerBounds.cpp has the one account of both): growth uses
// c^m >= 1 + m, positive uses c^m > 0 where 1 + m has a negative coefficient. Neither decides all that the other does:
// 2^(n - m) + m - n needs the first, 2^(-m) the second.
enum class Bound : std::uint8_t { growth, positive };
// The largest constant k step 3 takes out of a power c^(k + m') as the number or polynomial c^k: part of the decider's
// definition, so its answers do not depend on a budget. Past it, c^m is bounded whole.
// Judgment: the size of the default degree budget.
inline constexpr std::uint32_t kMaxSplitDegree = 4'096;

// Step 3 of the decider: each power symbol replaced by a lower bound with a variable E >= 0 (PowerBounds.cpp).
class PowerBounds {
public:
  PowerBounds(const Context *ctx, const LocalVariables *variables, const std::vector<Integer> *minima, Meter *meter);

  // e (shifted, step 2) with each power replaced by its `bound`.
  std::expected<LocalPoly, Error> replace(const LocalPoly &e, Bound bound);
  // Whether the positive bound differs from the growth bound for some power, so that trying it may decide more.
  std::expected<bool, Error> differs();

private:
  std::expected<LocalPoly, Error> replace_with(LocalPoly e, Bound bound);
  std::expected<const LocalPoly *, Error> exponent(std::size_t j); // power j's exponent, shifted, computed once
  std::optional<LocalPoly> base_power(std::size_t j, std::uint32_t k);
  [[nodiscard]] Integer least(std::size_t j) const; // the base's least value on the box

  const Context &ctx_;
  const LocalVariables &variables_;
  const std::vector<Integer> &minima_;
  Meter &meter_;
  std::vector<std::optional<LocalPoly>> exponents_;
};

} // namespace marble::math::detail
