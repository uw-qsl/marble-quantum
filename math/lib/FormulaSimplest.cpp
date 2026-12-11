// A scale's factor at its simplest (Canonical.h, as_powers), written as powers of its distinct factors
// (FormulaPowers.h): each factor in its canonical form where that form expands nothing and prints no longer, and the
// powers of literals (the signs) together in theirs.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "FormulaArena.h"
#include "FormulaBounds.h"
#include "FormulaPowers.h"
#include "marble/math/Canonical.h"

namespace marble::math {
namespace {

// Where a factor is printed: alone, among a product's factors, or as the base of a power to k.
struct Place {
  bool inProduct = false;
  std::optional<Integer> power;
};

// The length of x's text as printed at `place`; past the text budget, its size in that budget's unit.
std::expected<SaturatingCount, Error> printed(Formulas &formulas, ExprId x, const Place &place, const Budget &budget) {
  ExprId shown = x;
  if (place.power.has_value()) {
    MARBLE_TRY(k, formula(formulas, Formula{.op = FormulaOp::integer, .number = Rational(*place.power)}, budget));
    MARBLE_ASSIGN_OR_RETURN(shown, formula(formulas, Formula{.op = FormulaOp::pow, .args = {x, k}}, budget));
  } else if (place.inProduct) { // printed as x · x, to measure x as a product's operand
    MARBLE_ASSIGN_OR_RETURN(shown, formula(formulas, Formula{.op = FormulaOp::mul, .args = {x, x}}, budget));
  }
  const SaturatingCount size = text_size(formulas, shown).tree;
  return size.exceeds(budget.text_size) ? size : SaturatingCount(text(formulas, shown, budget).size());
}

// f's canonical form where making it stays within f's own text (Bounds) and it prints no longer at `place`; else f.
std::expected<ExprId, Error> simplest(Context &ctx, Formulas &formulas, ExprId f, const Place &place,
                                      const Scope &scope, const Budget &budget) {
  if (!detail::canonical_within(formulas, f, text_size(formulas, f).tree, ctx.budget())) {
    return f;
  }
  MARBLE_TRY(p, canonical(ctx, formulas, f, scope));
  MARBLE_TRY(g, formula_of(ctx, formulas, p, budget));
  if (g == f) {
    return f;
  }
  MARBLE_TRY(written, printed(formulas, f, place, budget));
  MARBLE_TRY(shorter, printed(formulas, g, place, budget));
  return shorter.exceeds(written) ? f : g;
}

// One pass of as_powers (below).
std::expected<ExprId, Error> powers_once(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope,
                                         const Budget &budget) {
  if (!detail::is_product(formulas, e)) {
    return simplest(ctx, formulas, e, Place{}, scope, budget); // a factor alone
  }
  const bool scalar = sort(formulas, e) == Sort::scalar;
  detail::Powers powers;
  MARBLE_ASSIGN_OR_RETURN(powers, detail::powers_of(formulas, e, budget));
  const bool several = powers.factors.size() + (powers.coefficient == Rational(1) ? 0 : 1) > 1;
  bool simplified = false;
  for (auto &[f, m] : powers.factors) {
    const Place place{.inProduct = several, .power = m == Integer(1) ? std::nullopt : std::optional(m)};
    MARBLE_TRY(g, simplest(ctx, formulas, f, place, scope, budget));
    simplified = simplified || g != f;
    f = g;
  }
  MARBLE_TRY(first, detail::product_of(formulas, powers, scalar, budget));
  ExprId product = first;
  if (simplified) { // a simplified factor may be a literal, a product, or another's equal: merged and folded again
    MARBLE_ASSIGN_OR_RETURN(powers, detail::powers_of(formulas, product, budget));
    MARBLE_ASSIGN_OR_RETURN(product, detail::product_of(formulas, powers, scalar, budget));
  }
  // Some factors cancel or fold only together, such as ((-1) ^ N) ^ 2 or 16 ^ 2: the literals and the powers of a
  // literal (the signs (-1) ^ a, 2 ^ n) take their canonical form together where that is no larger, so the result
  // does not depend on the order the rules ran in. The other factors are kept as they are, since the product's own
  // canonical form would expand them ((N + 1) ^ 3).
  detail::Powers cancelling;
  std::erase_if(powers.factors, [&](const std::pair<ExprId, Integer> &factor) {
    const Formula &node = formulas.arena().at(factor.first).formula;
    const bool literalFactor = detail::literal(formulas, factor.first).has_value() ||
                               (node.op == FormulaOp::pow && detail::literal(formulas, node.args[0]).has_value());
    if (literalFactor) {
      cancelling.factors.push_back(factor);
    }
    return literalFactor;
  });
  if (cancelling.factors.empty()) {
    return product;
  }
  MARBLE_TRY(together, detail::product_of(formulas, cancelling, scalar, budget));
  MARBLE_TRY(simplest_together, simplest(ctx, formulas, together, Place{}, scope, budget));
  if (simplest_together == together) {
    return product;
  }
  MARBLE_TRY(others, detail::product_of(formulas, powers, scalar, budget));
  MARBLE_TRY(whole, formula(formulas, Formula{.op = FormulaOp::mul, .args = {others, simplest_together}}, budget));
  MARBLE_TRY(merged, detail::powers_of(formulas, whole, budget));
  return detail::product_of(formulas, merged, scalar, budget);
}

} // namespace

// A pass can leave what the next one folds: a literal simplified in one pass joins the other literals in the next
// ((3 / 4) ^ 2 * (1 / 2 * (3 / 4) ^ 2 * 2) becomes (9 / 16) ^ 2, then 81 / 256). Passes go on only while they make
// the text smaller, so each is a step down and the loop ends.
std::expected<ExprId, Error> as_powers(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope,
                                       const Budget &budget) {
  for (ExprId current = e;;) {
    MARBLE_TRY(next, powers_once(ctx, formulas, current, scope, budget));
    if (next == current || !text_size(formulas, current).tree.exceeds(text_size(formulas, next).tree)) {
      return next;
    }
    current = next;
  }
}

} // namespace marble::math
