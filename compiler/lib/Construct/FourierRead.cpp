// Reading a comprehension as characters (Fourier.h): the one factor that reads both sides must be an integer phase
// (Normalize/IntegerPhase.h) phase(e, m) whose turn is a·x·y / M, with M the larger side's extent and a a closed
// nonzero integer. m is M, compared as an exact value (its sort may differ from the extent's), or any other modulus
// of the same turn, M = k·m for a positive rational k read off the canonical form of M / m (phase(i·j, 2^(n − 1)) and
// phase(4·i·j, 2^(n + 1)) are phase(2·i·j, 2^n)), with k·e = a·x·y (linear in x with no constant part, its
// coefficient linear in y with none); a narrower side needs K ≤ N decided on the domain.

#include "Construct/Characters.h"
#include "Construct/Fourier.h"
#include "Construct/Registers.h"
#include "Normalize/IntegerPhase.h"
#include "marble/Support/Check.h"
#include "marble/math/Canonical.h"

namespace marble::construct {

using math::PolyId;
using math::Rational;

mlir::FailureOr<std::optional<CharacterForm>> characterOf(MatchContext &cx, const normalize::Term &comp,
                                                          const normalize::Env &env) {
  using Out = std::optional<CharacterForm>;
  mlir::FailureOr<std::optional<Wave>> found = waveOf(cx, comp, env);
  std::optional<std::vector<PolyId>> rows = cx.queries.extents(comp.type.getRows());
  std::optional<std::vector<PolyId>> cols = cx.queries.extents(comp.type.getCols());
  const auto scope = cx.queries.scopeOf(comp, env);
  if (mlir::failed(found) || !rows || !cols || mlir::failed(scope)) {
    return mlir::failure();
  }
  math::Formulas &formulas = cx.queries.formulas();
  if (!found->has_value() || rows->size() != 1 || cols->size() != 1) {
    return Out();
  }
  mlir::FailureOr<std::optional<normalize::IntegerPhase>> w =
      normalize::integerPhaseOf(cx.build, comp, env, (*found)->wave);
  if (mlir::failed(w) || !w->has_value()) {
    return mlir::failed(w) ? mlir::FailureOr<Out>(mlir::failure()) : Out();
  }
  math::Context &ctx = cx.queries.context();
  math::ExactExprs &x = cx.exact;
  MARBLE_CHECK(nonlinear, cx.queries.answered(math::proves_nonlinear_index(ctx, formulas, (*w)->e, *scope)));
  if (*nonlinear) {
    return Out();
  }
  std::optional<PolyId> e = cx.queries.answered(math::canonical(ctx, formulas, (*w)->e, *scope));
  std::optional<PolyId> modulus = cx.queries.answered(math::canonical(ctx, formulas, (*w)->m));
  std::optional<math::SymbolId> row = cx.queries.answered(ctx.var(comp.row));
  std::optional<math::SymbolId> col = cx.queries.answered(ctx.var(comp.col));
  if (!e || !modulus || !row || !col) {
    return mlir::failure();
  }
  const auto same = [&](PolyId a, PolyId b) { return x.equals(x.size(a), x.size(b)) == math::Truth::yes; };
  // k with extent = k·m, a positive rational number, by the canonical form of extent / m; nullopt where it is none.
  const auto ratio = [&](PolyId extent) -> mlir::FailureOr<std::optional<Rational>> {
    if (same(extent, *modulus)) {
      return std::optional(Rational(1));
    }
    MARBLE_CHECK(size, cx.queries.answered(math::formula_of(ctx, formulas, extent, cx.queries.dialect().getBudget())));
    MARBLE_CHECK(quotient, cx.build.formula(math::Formula{.op = math::FormulaOp::quotient, .args = {*size, (*w)->m}}));
    MARBLE_CHECK(value, cx.queries.answered(math::canonical(ctx, formulas, *quotient, *scope)));
    const std::optional<Rational> k = ctx.constant_value(*value);
    return k && k->sign() > 0 ? k : std::nullopt;
  };
  CharacterForm out{.constants = (*found)->constants, .a = math::Integer(0), .modulus = rows->front()};
  if (!same(rows->front(), cols->front())) { // one side narrower: the modulus is the other's, K ≤ N decided
    out.narrowRows = same(cols->front(), *modulus);
    out.modulus = out.narrowRows ? cols->front() : rows->front();
    out.narrow = out.narrowRows ? rows->front() : cols->front();
    std::optional<PolyId> gap = cx.queries.answered(ctx.sub(out.modulus, *out.narrow));
    if (!gap) {
      return mlir::failure();
    }
    MARBLE_CHECK(within, cx.queries.decidedNonnegative(comp, env, *gap));
    if (!*within) {
      return Out();
    }
  }
  MARBLE_CHECK(times, ratio(out.modulus));
  if (!times->has_value()) {
    return Out(); // phase(·, m) with m the larger side's size M, or another modulus of the same turn
  }
  if (**times != Rational(1)) {
    MARBLE_CHECK(scaled, cx.queries.answered(ctx.scale(ctx.to_scalar(*e), **times)));
    e = *scaled;
  }
  // a·x·y: linear in x with no constant part, its coefficient linear in y with none, and a closed integer
  std::optional<std::optional<Linear>> inX = cx.queries.answered(linear(ctx, *e, *row));
  if (!inX) {
    return mlir::failure();
  }
  if (!inX->has_value() || ctx.constant_value((*inX)->b) != Rational(0)) {
    return Out();
  }
  std::optional<std::optional<Linear>> inY = cx.queries.answered(linear(ctx, (*inX)->a, *col));
  if (!inY) {
    return mlir::failure();
  }
  if (!inY->has_value() || ctx.constant_value((*inY)->b) != Rational(0)) {
    return Out();
  }
  const std::optional<Rational> a = ctx.constant_value((*inY)->a);
  if (!a || a->is_zero() || a->denominator() != math::Integer(1)) {
    return Out();
  }
  out.a = a->numerator();
  return Out(std::move(out));
}

mlir::FailureOr<bool> atMost(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, math::XId n,
                             std::uint64_t s) {
  const math::ExactExprs &x = cx.exact;
  const Rational bound(static_cast<std::int64_t>(s));
  if (const std::optional<Rational> v = x.rational(n)) {
    return bound <= *v;
  }
  if (x.node(n).op != math::XOp::size) {
    return false;
  }
  math::Context &ctx = cx.queries.context();
  std::optional<PolyId> rest = cx.queries.answered(ctx.sub(PolyId(x.node(n).leaf), ctx.constant(bound)));
  if (!rest) {
    return mlir::failure();
  }
  return cx.queries.decidedNonnegative(comp, env, *rest);
}

bool unitModulo(const math::ExactExprs &x, math::XId n, const math::Integer &u) {
  if (u == math::Integer(1) || u == math::Integer(-1)) {
    return true;
  }
  const std::optional<Rational> v = x.rational(n);
  return v && v->is_integer() && math::gcd(math::abs(u), math::abs(v->numerator())) == math::Integer(1);
}

} // namespace marble::construct
