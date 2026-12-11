#include "Normalize/Declarations/Matching.h"
#include "Saturate/Coefficients.h"
// A periodic stencil read off a comprehension's formula (Stencil.h): a linear combination of brackets with rational
// coefficients, each bracket a shift [(i + a) mod m = (j + b) mod m] or a difference [(i − j) mod m = c].

#include "Stencil.h"
#include "marble/Support/Check.h"

#include "Coefficients.h"
#include "marble/math/Canonical.h"
#include "marble/math/TraversalFrame.h"

namespace marble::saturate {
namespace {

using math::ExprId;
using math::FormulaOp;
using math::Rational;
using normalize::Term;

// One side of a bracket: the variable `name`, bare, or (name + c) mod M (either order) or (name − c) mod M: its offset
// and its modulus.
struct Side {
  std::string name;
  math::Integer offset; // exact, so an offset of any size (2^63 − 1 and past) never wraps
  std::optional<ExprId> modulus;
};

std::optional<Side> side(const math::Formulas &formulas, ExprId e) {
  const auto bare = [&](ExprId v) -> std::optional<std::string> {
    const math::Formula &g = math::node(formulas, v);
    return g.op == FormulaOp::variable && g.bound == 0 && g.path.empty() ? std::optional(g.name) : std::nullopt;
  };
  if (std::optional<std::string> name = bare(e)) {
    return Side{.name = *name, .offset = math::Integer(0), .modulus = std::nullopt};
  }
  const math::Formula &f = math::node(formulas, e);
  if (f.op != FormulaOp::mod) {
    return std::nullopt;
  }
  if (std::optional<std::string> name = bare(f.args[0])) {
    return Side{.name = *name, .offset = math::Integer(0), .modulus = f.args[1]};
  }
  const math::Formula &s = math::node(formulas, f.args[0]);
  if (s.args.size() != 2 || (s.op != FormulaOp::add && s.op != FormulaOp::sub)) {
    return std::nullopt;
  }
  if (s.op == FormulaOp::sub) { // (name − k) mod M: the offset −k
    const std::optional<std::string> name = bare(s.args[0]);
    const std::optional<Rational> k = rationalConstant(formulas, s.args[1]);
    return name && k && k->is_integer()
               ? std::optional(Side{.name = *name, .offset = -k->numerator(), .modulus = f.args[1]})
               : std::nullopt;
  }
  for (const auto &[v, c] : {std::pair{s.args[0], s.args[1]}, std::pair{s.args[1], s.args[0]}}) {
    const std::optional<std::string> name = bare(v);
    const std::optional<Rational> k = rationalConstant(formulas, c);
    if (name && k && k->is_integer()) {
      return Side{.name = *name, .offset = k->numerator(), .modulus = f.args[1]};
    }
  }
  return std::nullopt;
}

using StencilOffsets = std::map<math::Integer, Rational>;

class Stencil {
public:
  Stencil(normalize::Queries &queries, const Term &comp, const normalize::Env &env)
      : queries_(queries), formulas_(queries.formulas()), comp_(comp), env_(env) {}

  // comp's stencil, s_δ by δ (zero coefficients dropped); nullopt where comp is no periodic stencil, failure() after
  // a diagnostic.
  mlir::FailureOr<std::optional<StencilOffsets>> read() {
    if (comp_.type.getRows() != comp_.type.getCols() || comp_.type.getRows().getSizes().size() != 1) {
      return std::optional<StencilOffsets>(); // a circulant is square, on one range: its columns' extent the modulus
                                              // too
    }
    StencilOffsets out;
    MARBLE_CHECK(linear, sum(comp_.formula, Rational(1), out));
    std::erase_if(out, [](const auto &kv) { return kv.second.is_zero(); });
    return *linear ? std::optional(std::move(out)) : std::nullopt;
  }

private:
  // e·scale added into `out`: e a linear combination of brackets with rational coefficients.
  mlir::FailureOr<bool> sum(ExprId e, const Rational &scale, StencilOffsets &out) {
    return Traversal<mlir::FailureOr<bool>>::run(visit(&Stencil::sumStep, this, e, scale, out));
  }
  // sum's step on the shared frames: sums nested at any depth, left to right.
  Traversal<mlir::FailureOr<bool>> sumStep(ExprId e, const Rational &scale, StencilOffsets &out) {
    const math::Formula &f = math::node(formulas_, e);
    if (f.op == FormulaOp::add) {
      for (const ExprId a : f.args) {
        mlir::FailureOr<bool> ok = co_await visit(&Stencil::sumStep, this, a, scale, out);
        if (mlir::failed(ok) || !*ok) {
          co_return ok;
        }
      }
      co_return true;
    }
    if (f.op == FormulaOp::sub) {
      mlir::FailureOr<bool> ok = co_await visit(&Stencil::sumStep, this, f.args[0], scale, out);
      if (mlir::failed(ok) || !*ok) {
        co_return ok;
      }
      co_return co_await visit(&Stencil::sumStep, this, f.args[1], -scale, out);
    }
    if (f.op == FormulaOp::neg) {
      co_return co_await visit(&Stencil::sumStep, this, f.args[0], -scale, out);
    }
    if (f.op == FormulaOp::mul) { // constants and one bracket
      Rational c = scale;
      std::optional<ExprId> rest;
      for (const ExprId a : f.args) {
        if (const std::optional<Rational> k = rationalConstant(formulas_, a)) {
          c *= *k;
        } else if (rest) {
          co_return false;
        } else {
          rest = a;
        }
      }
      if (!rest) {
        co_return mlir::FailureOr<bool>(false); // a constant alone is no stencil
      }
      co_return co_await visit(&Stencil::sumStep, this, *rest, c, out);
    }
    co_return f.op == FormulaOp::eq ? bracket(f, scale, out) : mlir::FailureOr<bool>(false);
  }

  // [(i + a) mod m = (j + b) mod m] (either side either variable): s_(a − b) += scale; or an offset written as a
  // difference, [(i − j) mod m = c] (or j − i): s_(−c) (s_c) += scale.
  mlir::FailureOr<bool> bracket(const math::Formula &f, const Rational &scale, StencilOffsets &out) {
    for (const auto &[d, k] : {std::pair{f.args[0], f.args[1]}, std::pair{f.args[1], f.args[0]}}) {
      const std::optional<Rational> c = rationalConstant(formulas_, k);
      const math::Formula &g = math::node(formulas_, d);
      if (!c || !c->is_integer() || g.op != FormulaOp::mod) {
        continue;
      }
      mlir::FailureOr<std::optional<bool>> forward = differenceMod(queries_, comp_, env_, d);
      if (mlir::failed(forward) || !forward->has_value()) {
        return mlir::failed(forward) ? mlir::FailureOr<bool>(mlir::failure()) : false;
      }
      const math::Integer offset = c->numerator();
      if (offset.sign() < 0) {
        return true; // a residue is never negative: the bracket is 0 everywhere
      }
      mlir::FailureOr<bool> below = extentAtLeast(queries_, comp_, env_, offset + math::Integer(1)); // c ≤ m − 1
      if (mlir::failed(below) || !*below) {
        return below;
      }
      out[**forward ? -offset : offset] += scale; // i − j ≡ c: j − i ≡ −c
      return true;
    }
    std::optional<Side> l = side(formulas_, f.args[0]);
    std::optional<Side> r = side(formulas_, f.args[1]);
    if (!l || !r) {
      return false;
    }
    if (l->name == comp_.col) {
      std::swap(l, r);
    }
    if (l->name != comp_.row || r->name != comp_.col) {
      return false;
    }
    for (const Side *s : {&*l, &*r}) {
      if (!s->modulus) {
        if (!s->offset.is_zero()) {
          return false; // not periodic
        }
        continue;
      }
      mlir::FailureOr<bool> extent = isExtentOf(queries_, comp_, env_, *s->modulus);
      if (mlir::failed(extent) || !*extent) {
        return extent;
      }
    }
    out[l->offset - r->offset] += scale;
    return true;
  }

  normalize::Queries &queries_;
  math::Formulas &formulas_;
  const Term &comp_;
  const normalize::Env &env_;
};

} // namespace

mlir::FailureOr<bool> isExtentOf(normalize::Queries &queries, const Term &comp, const normalize::Env &env, ExprId m) {
  math::Formulas &formulas = queries.formulas();
  mlir::FailureOr<std::vector<math::Axis>> reads = queries.reads(comp, env, m);
  const auto scope = queries.scopeOf(comp, env);
  std::optional<std::vector<math::PolyId>> rows = queries.extents(comp.type.getRows());
  if (mlir::failed(reads) || mlir::failed(scope) || !rows) {
    return mlir::failure();
  }
  if (!reads->empty()) {
    return false;
  }
  math::Context &ctx = queries.context();
  MARBLE_CHECK(poly, queries.answered(math::canonical(ctx, formulas, m, *scope)));
  MARBLE_CHECK(diff, queries.answered(ctx.sub(*poly, rows->front())));
  const std::optional<Rational> v = ctx.constant_value(*diff);
  return v.has_value() && v->is_zero();
}

mlir::FailureOr<bool> extentAtLeast(normalize::Queries &queries, const Term &comp, const normalize::Env &env,
                                    const math::Integer &k) {
  std::optional<std::vector<math::PolyId>> rows = queries.extents(comp.type.getRows());
  if (!rows) {
    return mlir::failure();
  }
  math::Context &ctx = queries.context();
  mlir::FailureOr<math::PolyId> slack = queries.answered(ctx.sub(rows->front(), ctx.constant(Rational(k))));
  return mlir::failed(slack) ? mlir::FailureOr<bool>(mlir::failure()) : queries.decidedNonnegative(comp, env, *slack);
}

mlir::FailureOr<std::optional<bool>> differenceMod(normalize::Queries &queries, const Term &comp,
                                                   const normalize::Env &env, ExprId e) {
  using Out = std::optional<bool>;
  const math::Formulas &formulas = queries.formulas();
  const math::Formula &mod = math::node(formulas, e);
  if (mod.op != FormulaOp::mod || mod.args.size() != 2) {
    return Out();
  }
  const math::Formula &difference = math::node(formulas, mod.args[0]);
  if (difference.op != FormulaOp::sub || difference.args.size() != 2) {
    return Out();
  }
  for (const bool forward : {true, false}) {
    if (math::is_free_variable(formulas, difference.args[0], forward ? comp.row : comp.col) &&
        math::is_free_variable(formulas, difference.args[1], forward ? comp.col : comp.row)) {
      MARBLE_CHECK(extent, isExtentOf(queries, comp, env, mod.args[1]));
      return *extent ? Out(forward) : Out();
    }
  }
  return Out();
}

mlir::FailureOr<std::optional<StencilOffsets>> readStencil(normalize::Queries &queries, const Term &comp,
                                                           const normalize::Env &env) {
  return Stencil(queries, comp, env).read();
}

std::optional<bool> matchPeriodicSum(normalize::declaration::Scope &scope, ExprId subject,
                                     const normalize::declaration::ExpressionRef &pattern) {
  using namespace normalize::declaration;
  if (pattern->form != Form::eachSum) {
    return std::nullopt;
  }
  const auto &shift = pattern->operands.front();
  const auto &scaled = *pattern->operands.back();
  if (!shift->separate || scaled.form != Form::formulaProduct || scaled.operands.size() != 2) {
    return std::nullopt;
  }
  // The coefficient and the bracket in either order: the order of a product's factors is no part of its value (a
  // header's pattern lists the factors that are patterns before its placeholders).
  const bool coefficientFirst = scaled.operands.front()->separate;
  const auto &coefficient = scaled.operands[coefficientFirst ? 0 : 1];
  if (!coefficient->separate) {
    return std::nullopt;
  }
  const auto &equality = *scaled.operands[coefficientFirst ? 1 : 0];
  if (equality.form != Form::formulaOperation || equality.operation != FormulaOp::eq ||
      equality.operands.front()->side != column) {
    return std::nullopt;
  }
  const auto &residue = *equality.operands.back();
  if (residue.form != Form::formulaOperation || residue.operation != FormulaOp::mod ||
      residue.operands.back()->form != Form::rangeSize) {
    return std::nullopt;
  }
  const auto &range = residue.operands.back()->declaredRange;
  if (!range || !range->side || range->indexExpression() || range->low) {
    return std::nullopt;
  }
  // The row and the shift in either order, as the coefficient and the bracket above.
  const auto &sum = *residue.operands.front();
  if (sum.form != Form::formulaSum || sum.operands.size() != 2) {
    return std::nullopt;
  }
  const bool rowFirst = sum.operands.front() != shift;
  if (sum.operands[rowFirst ? 0 : 1]->side != row || sum.operands[rowFirst ? 1 : 0] != shift) {
    return std::nullopt;
  }
  using Stencil = llvm::SmallVector<std::pair<ExprId, ExprId>>;
  static constexpr const char *kQuestion = "a residue's stencil";
  const auto *values = scope.scopedReading<Stencil>(kQuestion, subject, [&]() -> mlir::FailureOr<Stencil> {
    auto comp = scope.entry();
    comp.formula = subject;
    MARBLE_CHECK(read, readStencil(scope.queries, comp, scope.env));
    Stencil result;
    if (*read) {
      normalize::Build build(scope.queries);
      for (const auto &[offset, weight] : **read) {
        MARBLE_CHECK(delta, build.integer(offset));
        MARBLE_CHECK(scale, rationalFormula(build, weight));
        result.emplace_back(*delta, *scale);
      }
    }
    return result;
  });
  if (!values || values->empty()) {
    return false;
  }
  scope.attach(shift);
  scope.attach(coefficient);
  shift->pairedParts = true;
  coefficient->pairedParts = true;
  for (const auto &[position, value] : llvm::enumerate(*values)) {
    if (!matchAt(scope, shift, value.first, position, Form::formulaSum) ||
        !matchAt(scope, coefficient, value.second, position, Form::formulaSum)) {
      return false;
    }
  }
  return true;
}

} // namespace marble::saturate
