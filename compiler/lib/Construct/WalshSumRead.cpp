// Reads a weight as a polynomial in the signs of x's bits: the atoms of WalshSumAtoms.cpp, closed factors, +, ·, the
// square, and a sum over a family index k, which the windows' positions may read affinely or modulo a closed size. A
// product of three windows, or two sums over different indices, is not read.

#include "Construct/BitFactors.h"
#include "Construct/WalshSumReader.h"
#include "marble/Support/Check.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {

using math::ExprId;
using math::FormulaOp;
using math::PolyId;
using math::XId;

// Σ_k body(k) over a family index: the body read with k open, each of its monomials under the sum
Traversal<Read> Reader::familyStep(ExprId e, const math::Formula &sum, const normalize::Env &env) {
  if (probe_) { // one family index: the probe is one name
    co_return decline();
  }
  std::optional<normalize::Queries::Opened> opened = cx_.queries.opened(e, env);
  std::optional<PolyId> extent = cx_.queries.canonicalIn(comp_, env, sum.shape.front());
  std::optional<math::SymbolId> symbol =
      opened ? cx_.queries.answered(ctx_.var(opened->probe())) : std::optional<math::SymbolId>();
  if (!opened || !extent || !symbol) {
    co_return mlir::failure();
  }
  probe_ = *symbol;
  Read body = (co_await marble::visit(&Reader::readStep, this, opened->body, opened->env));
  probe_.reset();
  if (mlir::failed(body) || !body->has_value()) {
    co_return body;
  }
  for (Mono &m : **body) {
    m.extent = *extent;
  }
  co_return body;
}

Read Reader::product(const std::vector<Poly> &factors) {
  Poly out = constant(number(1));
  for (const Poly &f : factors) {
    if (!cx_.permitsNodes(math::SaturatingCount(out.size()) * f.size(),
                          "Walsh expansion")) { // the product's monomials stay within the nodes budget
      return decline();
    }
    Poly next;
    for (const Mono &a : out) {
      for (const Mono &b : f) {
        if ((a.extent && b.extent) || a.forms.size() + b.forms.size() > kMostForms) {
          return decline();
        }
        Mono m{.coef = x_.mul(a.coef, b.coef), .forms = a.forms, .extent = a.extent ? a.extent : b.extent};
        m.forms.insert(m.forms.end(), b.forms.begin(), b.forms.end());
        next.push_back(std::move(m));
      }
    }
    out = std::move(next);
  }
  return std::optional(std::move(out));
}

Read Reader::read(ExprId e, const normalize::Env &env) {
  return Traversal<Read>::run(marble::visit(&Reader::readStep, this, e, env));
}

Traversal<Read> Reader::readStep(ExprId e, const normalize::Env &env) {
  math::Formulas &fs = cx_.queries.formulas();
  if (closed(e)) {
    co_return std::optional(constant(x_.scalar(e)));
  }
  const math::Formula &node = math::node(fs, e);           // the arena is a deque: it never moves
  const auto all = [&](bool multiply) -> Traversal<Read> { // every argument read, as a child each
    std::vector<Poly> parts;
    for (const ExprId a : node.args) {
      Read r = co_await marble::visit(&Reader::readStep, this, a, env);
      if (mlir::failed(r) || !r->has_value()) {
        co_return r;
      }
      parts.push_back(**r);
    }
    if (multiply) {
      co_return product(parts);
    }
    Poly sum;
    for (const Poly &p : parts) {
      if (!cx_.permitsNodes(math::SaturatingCount(sum.size()) + p.size(), "Walsh expansion")) {
        co_return decline();
      }
      sum.insert(sum.end(), p.begin(), p.end());
    }
    co_return std::optional(std::move(sum));
  };
  if (node.op == FormulaOp::add || node.op == FormulaOp::mul) {
    co_return co_await [&] { return all(node.op == FormulaOp::mul); };
  }
  if (node.op == FormulaOp::pow) {
    const math::Formula &k = math::node(fs, node.args[1]);
    if (k.op != FormulaOp::integer || k.number.sign() < 0 || k.number > math::Rational(kMostForms)) {
      co_return decline();
    }
    Read base = (co_await marble::visit(&Reader::readStep, this, node.args[0], env));
    if (mlir::failed(base) || !base->has_value()) {
      co_return base;
    }
    const std::optional<std::uint64_t> times = k.number.numerator().as_natural_at_most(kMostForms); // checked above
    if (!times) {
      co_return decline();
    }
    co_return product(std::vector<Poly>(*times, **base));
  }
  if (node.op == FormulaOp::quotient) {
    if (!closed(node.args[1])) {
      co_return decline();
    }
    Read top = (co_await marble::visit(&Reader::readStep, this, node.args[0], env));
    if (mlir::failed(top) || !top->has_value()) {
      co_return top;
    }
    const XId by = x_.quotient(number(1), x_.scalar(node.args[1]));
    for (Mono &m : **top) {
      m.coef = x_.mul(m.coef, by);
    }
    co_return top;
  }
  if (node.op == FormulaOp::sum) {
    if (node.shape.size() != 1) {
      co_return decline();
    }
    Read window = windowSum(node, env);
    if (mlir::failed(window) || window->has_value()) {
      co_return window;
    }
    co_return (co_await marble::visit(&Reader::familyStep, this, e, node, env));
  }
  if (node.op == FormulaOp::bit_and || node.op == FormulaOp::mod) {
    MARBLE_CO_CHECK(at, bitOf(cx_, e, variable_));
    if (at->has_value()) {
      co_return bitForm(**at, env, true);
    }
    if (node.op == FormulaOp::bit_and) {
      co_return decline();
    }
  }
  if (node.op == FormulaOp::eq) { // [bit = 0] or [bit = 1]
    for (std::size_t k = 0; k < 2; ++k) {
      const math::Formula &literal = math::node(fs, node.args[1 - k]);
      MARBLE_CO_CHECK(at, bitOf(cx_, node.args[k], variable_));
      if (at->has_value() && literal.op == FormulaOp::integer &&
          (literal.number.is_zero() || literal.number == math::Rational(1))) {
        co_return bitForm(**at, env, !literal.number.is_zero());
      }
    }
    co_return decline();
  }
  if (node.op == FormulaOp::mod) {
    Read value = window(e, env);
    if (mlir::failed(value) || value->has_value()) {
      co_return value;
    }
  }
  if (!math::is_defined(node.op)) {
    co_return decline();
  }
  std::optional<ExprId> unfolded = cx_.queries.answered(math::unfold(fs, e));
  if (!unfolded) {
    co_return mlir::failure();
  }
  co_return (co_await marble::visit(&Reader::readStep, this, *unfolded, env));
}

Read readPoly(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, ExprId g,
              const std::string &variable) {
  return Reader(cx, comp, variable).read(g, env);
}

} // namespace marble::construct
