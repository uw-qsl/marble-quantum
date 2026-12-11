#pragma once

// The evaluator behind Context::evaluate: exact values, with opaque symbols by the denotation.
// An isum is summed without iterating when it can be: a body polynomial in its variables by power sums
// (ClosedSums.cpp), one with floors of affine forms by constants over polytopes (Lowering.cpp, Polytope.h); at a cost
// polynomial in the size of the extents, not linear in their values. Any other binder is iterated within
// Budget::compilation_steps.

#include "marble/math/TraversalFrame.h"

#include <map>
#include <optional>
#include <vector>

#include "OpenPoly.h"
#include "Store.h"
#include "marble/math/Assignment.h"

namespace marble::math::detail {

// A sum over a polytope, from lowering an isum (Lowering.cpp): the ranges of the binders' variables, the definition of
// each floor variable (two constraints that make it a function of the others, so adding one to a piece leaves its sum
// unchanged), each constraint an affine form f of the slots meaning f <= 0, and a polynomial weight.
struct Lowered {
  std::vector<OpenPoly> ranges;
  std::map<std::size_t, std::vector<OpenPoly>> floors; // by slot
  OpenPoly weight;
};

// The component of its binder's tuple of `width` that a bound variable reads (from 0), or nullopt.
std::optional<std::size_t> component(const Symbol &data, std::size_t width);

// Whether the evaluator gives the opaque operation a value: the integer operations of the denotation and floor, a
// table's lookup, the binders, and the scalar inv, eq, lt and spow (a rational where it is one). The rest (a const's
// value, im, pi, exp, log, sqrt, conj, a scalar table's lookup) it refuses. The one definition: Evaluator::opaque
// refuses by it, and find_point (Points.cpp) asks it before it searches.
constexpr bool has_value(OpaqueOp op) {
  return op < OpaqueOp::value || op == OpaqueOp::inv || op == OpaqueOp::eq || op == OpaqueOp::lt ||
         op == OpaqueOp::spow;
}

class Evaluator {
public:
  Evaluator(const Context *ctx, const Assignment *values, TableLookup lookup, Meter *meter)
      : ctx_(*ctx), values_(values), lookup_(lookup), meter_(*meter) {}

  // Use each parameter's minimum directly when only one ordering witness is needed.
  Evaluator(const Context *ctx, Meter *meter) : Evaluator(ctx, nullptr, {}, meter) {}

  std::expected<Rational, Error> poly(PolyId p);

private:
  Traversal<std::expected<Rational, Error>> polyFrame(PolyId p);
  // A binder being evaluated, innermost last: the tuple of values when it is iterated, or its open slots (the first
  // one, and as many as it has components) when it is summed in closed form.
  struct Level {
    std::vector<Integer> tuple;
    std::optional<std::size_t> first_slot;
    std::size_t width = 0;
  };

  // Evaluate.cpp: numbers.
  Traversal<std::expected<Integer, Error>> integerFrame(PolyId p);
  Traversal<std::expected<Rational, Error>> symbolFrame(SymbolId s);
  std::expected<Rational, Error> given(SymbolId s);
  Traversal<std::expected<Rational, Error>> computeFrame(SymbolId s);
  std::expected<Rational, Error> variable(SymbolId s, const Symbol &data);
  Traversal<std::expected<Rational, Error>> powerFrame(const Symbol &data);
  std::expected<void, Error> within_bits(const Rational &v); // math.value-bits past the bits budget
  Traversal<std::expected<Rational, Error>> opaqueFrame(const Symbol &data);

  // Sums.cpp: binders. nullopt from the open evaluation means "not a polynomial in the open slots".
  Traversal<std::expected<Rational, Error>> binderFrame(const Symbol &data);
  Traversal<std::expected<Rational, Error>> iterateFrame(const Symbol &data);
  [[nodiscard]] Traversal<bool> readsOpenPolyFrame(PolyId p, std::uint32_t inside) const;
  [[nodiscard]] Traversal<bool> readsOpenSymbolFrame(SymbolId s, std::uint32_t inside) const;
  Traversal<std::expected<std::optional<OpenPoly>, Error>> openFrame(PolyId p);
  Traversal<std::expected<std::optional<OpenPoly>, Error>> openTermFrame(const Term &term);
  Traversal<std::expected<std::optional<OpenPoly>, Error>> openSymbolFrame(SymbolId s);

  // ClosedSums.cpp: polynomial bodies by power sums, with extents polynomial in the variables outside.
  Traversal<std::expected<std::optional<OpenPoly>, Error>> closedSumFrame(const Symbol &data);

  // Lowering.cpp: bodies with floors of affine forms, over polytopes (Polytope.h); slots numbered from next_slot_.
  Traversal<std::expected<std::optional<Rational>, Error>> polytopeSumFrame(const Symbol &data);
  Traversal<std::expected<std::optional<std::vector<Lowered>>, Error>> lowerFrame(PolyId p);
  Traversal<std::expected<std::optional<std::vector<Lowered>>, Error>> lowerSymbolFrame(SymbolId s);
  Traversal<std::expected<std::optional<std::vector<Lowered>>, Error>> lowerBinderFrame(const Symbol &data);
  std::expected<std::vector<Lowered>, Error> products(const std::vector<Lowered> &left,
                                                      const std::vector<Lowered> &right);

  const Context &ctx_;
  const Assignment *values_;
  TableLookup lookup_;
  Meter &meter_;
  std::vector<Level> binders_;
  std::vector<std::optional<Integer>> slot_max_; // per open slot: its largest value, when known
  std::size_t next_slot_ = 0;                    // the next variable of the lowering in progress
  ankerl::unordered_dense::map<std::uint32_t, Rational> cache_;
};

} // namespace marble::math::detail
