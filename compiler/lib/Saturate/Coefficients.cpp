#include "Coefficients.h"

#include "marble/math/TraversalFrame.h"

namespace marble::saturate {

using math::ExprId;
using math::FormulaOp;
using math::Rational;

std::optional<Rational> rationalConstant(const math::Formulas &formulas, ExprId root) {
  if (const math::Formula &f = math::node(formulas, root); f.op == FormulaOp::integer || f.op == FormulaOp::rational) {
    return f.number; // a literal: no walk
  }
  using Frame = TraversalFrame<ExprId, std::optional<Rational>>; // arithmetic nested at any depth, arguments in order
  return Frame::run(root, [&](ExprId e) -> Frame {
    const math::Formula &f = math::node(formulas, e);
    if (f.op == FormulaOp::integer || f.op == FormulaOp::rational) {
      co_return f.number;
    }
    std::vector<Rational> a;
    for (const ExprId arg : f.args) {
      std::optional<Rational> v = co_await arg;
      if (!v) {
        co_return std::nullopt;
      }
      a.push_back(*std::move(v));
    }
    if (f.op == FormulaOp::neg) {
      co_return -a[0];
    }
    if (f.op == FormulaOp::sub) {
      co_return a[0] - a[1];
    }
    if (f.op == FormulaOp::add || f.op == FormulaOp::mul) {
      Rational out(f.op == FormulaOp::add ? 0 : 1);
      for (const Rational &v : a) {
        out = f.op == FormulaOp::add ? out + v : out * v;
      }
      co_return out;
    }
    if (f.op == FormulaOp::quotient && !a[1].is_zero()) { // s / 0 = 0 is not read as a coefficient
      std::expected<Rational, math::Error> q = math::divide(a[0], a[1]);
      co_return q.has_value() ? std::optional(*q) : std::nullopt;
    }
    co_return std::nullopt;
  });
}

mlir::FailureOr<ExprId> rationalFormula(normalize::Build &b, const Rational &r) {
  mlir::FailureOr<ExprId> p =
      b.formula(math::Formula{.op = FormulaOp::integer, .number = Rational(math::abs(r.numerator()))});
  mlir::FailureOr<ExprId> q = b.formula(math::Formula{.op = FormulaOp::integer, .number = Rational(r.denominator())});
  if (mlir::failed(p) || mlir::failed(q)) {
    return mlir::failure();
  }
  mlir::FailureOr<ExprId> out =
      r.is_integer() ? p : b.formula(math::Formula{.op = FormulaOp::quotient, .args = {*p, *q}});
  return mlir::failed(out) || r.sign() >= 0 ? out : b.formula(math::Formula{.op = FormulaOp::neg, .args = {*out}});
}

} // namespace marble::saturate
