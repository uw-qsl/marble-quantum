// One comprehension of an anchored family read as monomials (AnchoredWalker.h): its entry an operator on the qubits at
// its anchors, a factor that reads only the enclosing indices a weight, the scalar sum that is its body a family index
// of its own.

#include "marble/Support/Check.h"
#include <algorithm>
#include <ranges>

#include "Construct/AnchoredWalker.h"
#include "Construct/AnchoredWeight.h"
#include "marble/math/Rewrite.h"

namespace marble::construct {

using detail::Read;
using detail::Walker;

using math::ExprId;
using math::FormulaOp;
using normalize::TermId;

Read Walker::comp(TermId id, const normalize::Env &env) {
  const normalize::Term &c = cx_.queries.terms().at(id);
  if (c.type.getRows() != c.type.getCols()) {
    return decline();
  }
  std::optional<std::vector<math::PolyId>> extents = cx_.queries.extents(c.type.getRows());
  if (!extents || extents->size() != 1) {
    if (!extents) {
      return mlir::failure();
    }
    return decline();
  }
  MARBLE_CHECK(width, registerWidth(cx_, extents->front()));
  if (!width->has_value()) {
    return decline(); // not Qubits n: the bits of j would be past the shape
  }
  // A scalar sum that is a factor of the entry becomes a family index of its own; the other factors, which cannot read
  // its bound variable, stay factors of the entry.
  const math::Formulas &fs = cx_.queries.formulas();
  const math::Formula &top = math::node(fs, c.formula);
  std::vector<ExprId> others;
  std::optional<ExprId> binder;
  for (const ExprId f : top.op == FormulaOp::mul ? top.args : std::vector<ExprId>{c.formula}) {
    if (!binder && math::node(fs, f).op == FormulaOp::sum && math::node(fs, f).shape.size() == 1) {
      binder = f;
    } else {
      others.push_back(f);
    }
  }
  Monomial m{.comp = id, .slots = {}, .coef = x_.number(math::Rational(1)), .factors = {}};
  // the factors that read the indices of the sums around it and nothing of i and j are a weight (a diagonal the
  // normalization wrote for a scale that reads an index)
  std::vector<ExprId> weighted;
  std::vector<ExprId> kept;
  for (const ExprId f : others) {
    const std::vector<std::string> names = math::free_variables(fs, f);
    const bool indices = !names.empty() && std::ranges::none_of(names, [&](const std::string &name) {
      return name == c.row || name == c.col;
    });
    (indices && math::free_bound(fs, f) == 0 ? weighted : kept).push_back(f);
  }
  if (!weighted.empty()) {
    std::optional<ExprId> product = cx_.build.product(weighted);
    if (!product) {
      return mlir::failure(); // the meter's refusal, after its diagnostic (as the entry's product below)
    }
    std::optional<Weight> weight = weightOf(cx_, scope_, *product);
    if (!weight) {
      return decline(); // not a weight a table can hold; a decline, as no meter refusal is behind it
    }
    m.weight = *weight;
    others = std::move(kept);
    if (!binder && others.empty()) {
      return decline(); // nothing but the weight
    }
  }
  normalize::Env inner = env;
  ExprId entry = c.formula;
  if (!weighted.empty() && !binder) {
    const std::optional<ExprId> whole = cx_.build.product(others);
    if (!whole) {
      return mlir::failure(); // the meter's refusal, after its diagnostic
    }
    entry = *whole;
  }
  const std::size_t depth = scope_.slots.size();
  if (binder) {
    std::optional<normalize::Queries::Opened> opened = cx_.queries.opened(*binder, env);
    std::optional<math::PolyId> extent = cx_.queries.canonicalIn(c, env, math::node(fs, *binder).shape.front());
    if (!opened || !extent) {
      return mlir::failure();
    }
    others.push_back(opened->body);
    std::optional<ExprId> product = cx_.build.product(others);
    if (!product) {
      return mlir::failure();
    }
    entry = *product;
    inner = opened->env;
    m.slots.push_back(IndexSlot{
        .id = next_++, .name = opened->probe(), .extent = *extent, .size = math::node(fs, *binder).shape.front()});
    scope_.slots.push_back(m.slots.back());
  }
  mlir::FailureOr<std::optional<Factor>> factor = readEntry(cx_, c, inner, entry, scope_, **width);
  scope_.slots.resize(depth);
  MARBLE_CHECK_OK(factor);
  if (!factor->has_value()) {
    return decline();
  }
  m.factors.push_back(**factor);
  return std::optional(std::vector{std::move(m)});
}

} // namespace marble::construct
