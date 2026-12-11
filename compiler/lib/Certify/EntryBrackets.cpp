// The brackets of one term of a comprehension's entries (EntryBrackets.h).

#include "Certify/EntryBrackets.h"

#include <algorithm>

#include "Certify/Ring.h"
#include "marble/math/Formula.h"

namespace marble::certify {
namespace {

using math::ExprId;
using math::FormulaOp;
using math::Integer;
using math::PolyId;
using math::Rational;

} // namespace

std::optional<std::size_t> Brackets::axisOf(VarKey key) const {
  const std::vector<std::size_t> &list = key.first ? shape_.rowComponents : shape_.colComponents;
  const auto at = std::ranges::find(list, key.second);
  return at == list.end() ? std::nullopt : std::optional(static_cast<std::size_t>(at - list.begin()));
}

std::optional<PolyId> Brackets::canonical(ExprId e) {
  const mlir::FailureOr<PolyId> p = q_.canonicalIn(comp_, env_, e);
  return mlir::succeeded(p) ? std::optional(foldLookups(ctx_, failures_, *p)) : std::nullopt;
}

std::optional<Affine> Brackets::affineOf(ExprId e) {
  const std::optional<PolyId> p = canonical(e);
  return p ? affine(ctx_, failures_, comp_, *p) : std::nullopt;
}

Outcome Brackets::bound(const Rational &gamma, PolyId c0, Bounds &into) {
  if (gamma == Rational(1) || gamma == Rational(-1)) {
    // Faulhaber's sums run over integer ends: [i < N/2] at odd N is no sum up to N/2
    if (ctx_.sort(c0) != math::Sort::index) {
      return Outcome::declined;
    }
    if (gamma == Rational(-1)) {
      into.uppers.push_back(c0);
      return Outcome::kept;
    }
    const std::optional<PolyId> low = ring_.sub(ctx_.constant(Rational(1)), c0);
    if (!low) {
      return Outcome::declined;
    }
    into.lowers.push_back(*low);
    return Outcome::kept;
  }
  if (!gamma.is_zero()) {
    return Outcome::declined;
  }
  const std::optional<PolyId> holds = ring_.sub(c0, ctx_.constant(Rational(1)));
  const std::optional<PolyId> never = ring_.neg(c0);
  if (holds && order_.always(*holds)) {
    return Outcome::kept;
  }
  return never && order_.always(*never) ? Outcome::zero : Outcome::declined;
}

Outcome Brackets::shiftedBound(const Affine &g, const Rational &gamma, const Rational &onCol, const Integer &offset,
                               Bounds &into) {
  const std::optional<PolyId> c0 = ring_.add(g.rest, ctx_.constant(onCol * Rational(offset)));
  return c0 ? bound(gamma, *c0, into) : Outcome::declined;
}

Outcome Brackets::pairing(const math::Formula &node, Pairs &pairs, Thresholds &from) {
  const math::Formulas &f = q_.formulas();
  const math::Formula &l = math::node(f, node.args[0]);
  const math::Formula &r = math::node(f, node.args[1]);
  std::optional<Pair> pair;
  std::optional<std::size_t> row;
  if ((l.op == FormulaOp::mod) != (r.op == FormulaOp::mod)) { // (variable + c) mod M against a variable
    const math::Formula &shifted = l.op == FormulaOp::mod ? l : r;
    const ExprId bare = l.op == FormulaOp::mod ? node.args[1] : node.args[0];
    const std::optional<Affine> inner = affineOf(shifted.args[0]);
    const std::optional<Affine> side = affineOf(bare);
    const std::optional<PolyId> modulus = canonical(shifted.args[1]);
    const std::optional<Rational> c = inner ? ctx_.constant_value(inner->rest) : std::nullopt;
    if (!inner || !side || !modulus || !c || !c->is_integer() || inner->coefficients.size() != 1 ||
        side->coefficients.size() != 1 || !ctx_.constant_value(side->rest).value_or(Rational(1)).is_zero() ||
        inner->coefficients.begin()->second != Rational(1) || side->coefficients.begin()->second != Rational(1)) {
      return Outcome::declined;
    }
    const VarKey in = inner->coefficients.begin()->first;
    const VarKey other = side->coefficients.begin()->first;
    if (in.first == other.first) {
      return Outcome::declined;
    }
    const VarKey rowKey = in.first ? in : other;
    const VarKey colKey = in.first ? other : in;
    const std::optional<std::size_t> a = axisOf(rowKey);
    const std::optional<std::size_t> b = axisOf(colKey);
    if (!a || !b || !(shape_.rowExtents[*a] == *modulus) || !(shape_.colExtents[*b] == *modulus)) {
      return Outcome::declined; // the modulus is not both components' extent
    }
    // (row + c) mod M = col, or (col + c) mod M = row
    pair = Pair{.column = *b, .offset = in.first ? c->numerator() : -c->numerator(), .periodic = true};
    row = a;
  } else {
    const std::optional<PolyId> left = canonical(node.args[0]);
    const std::optional<PolyId> right = canonical(node.args[1]);
    if (!left || !right) {
      return Outcome::declined;
    }
    const std::optional<PolyId> d = ring_.sub(*left, *right);
    const std::optional<Affine> a = d ? affine(ctx_, failures_, comp_, *d) : std::nullopt;
    if (!a || a->coefficients.size() != 2) {
      return Outcome::declined; // a pin of one side, or a relation of several components
    }
    const auto first = a->coefficients.begin();
    const auto second = std::next(first);
    if (first->first.first == second->first.first || !(first->second == -second->second)) {
      return Outcome::declined;
    }
    const auto rowEntry = first->first.first ? first : second;
    const auto colEntry = first->first.first ? second : first;
    const std::optional<Rational> rest = ctx_.constant_value(a->rest);
    const std::optional<std::size_t> ra = axisOf(rowEntry->first);
    const std::optional<std::size_t> cb = axisOf(colEntry->first);
    if (!rest || !ra || !cb) {
      return Outcome::declined;
    }
    // α·row − α·col + rest = 0: col = row + rest/α, an integer
    const Rational shift = *math::divide(*rest, rowEntry->second);
    if (!shift.is_integer()) {
      return Outcome::declined;
    }
    pair = Pair{.column = *cb, .offset = shift.numerator(), .periodic = false};
    row = ra;
  }
  const auto [at, made] = pairs.try_emplace(*row, *pair);
  if (!made && !(at->second == *pair)) {
    if (at->second.column != pair->column || at->second.periodic != pair->periodic) {
      return Outcome::declined;
    }
    if (!pair->periodic) {
      return Outcome::zero; // column = row + a and column = row + b: never together
    }
    // modulo M they are together exactly where M divides a − b: never from M > |a − b|
    const Integer gap =
        at->second.offset < pair->offset ? pair->offset - at->second.offset : at->second.offset - pair->offset;
    const std::optional<PolyId> room = ring_.sub(shape_.rowExtents[*row], ctx_.constant(Rational(gap)));
    const std::optional<Thresholds> where = room ? order_.positive(*room) : std::nullopt;
    if (!where) {
      return Outcome::declined;
    }
    from = laterOf(std::move(from), *where);
    return Outcome::zero;
  }
  return Outcome::kept;
}

std::optional<Affine> Brackets::inequality(const math::Formula &node) {
  const std::optional<PolyId> left = canonical(node.args[0]);
  const std::optional<PolyId> right = canonical(node.args[1]);
  if (!left || !right) {
    return std::nullopt;
  }
  const std::optional<PolyId> d = ring_.sub(*right, *left); // [a < b]: b − a > 0
  return d ? affine(ctx_, failures_, comp_, *d) : std::nullopt;
}

Outcome Brackets::cut(const Affine &g, const Pairs &pairs, std::vector<Bounds> &rows, std::vector<Bounds> &cols) {
  if (g.coefficients.empty()) {
    return Outcome::declined; // read nothing: closed, and filtered already
  }
  // the one row axis and the one column axis it reads, paired or the same position
  std::optional<std::size_t> rowAxis;
  std::optional<std::size_t> colAxis;
  Rational onRow;
  Rational onCol;
  for (const auto &[key, c] : g.coefficients) {
    std::optional<std::size_t> &side = key.first ? rowAxis : colAxis;
    const std::optional<std::size_t> axis = axisOf(key);
    if (!axis || side) {
      return Outcome::declined; // not a large component, or a second one of a side (one axis would overwrite the other)
    }
    side = axis;
    (key.first ? onRow : onCol) = c;
  }
  if (rowAxis && colAxis) { // both: paired (not modulo), the column the row plus d
    const auto pair = pairs.find(*rowAxis);
    if (pair == pairs.end() || pair->second.column != *colAxis || pair->second.periodic) {
      return Outcome::declined;
    }
    return shiftedBound(g, onRow + onCol, onCol, pair->second.offset, rows[*rowAxis]);
  }
  if (rowAxis) {
    return bound(onRow, g.rest, rows[*rowAxis]);
  }
  // a column bound: on the column, or on the row it is paired with
  const auto pair = std::ranges::find_if(pairs, [&](const auto &kv) { return kv.second.column == *colAxis; });
  if (pair == pairs.end()) {
    return bound(onCol, g.rest, cols[*colAxis]);
  }
  return pair->second.periodic ? Outcome::declined
                               : shiftedBound(g, onCol, onCol, pair->second.offset, rows[pair->first]);
}

} // namespace marble::certify
