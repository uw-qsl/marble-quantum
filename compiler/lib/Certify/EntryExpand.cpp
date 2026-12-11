// A comprehension's formula distributed into terms (EntryExpand.h).

#include "Certify/EntryExpand.h"
#include "Certify/Ring.h"

#include <algorithm>

#include "marble/math/CompactViews.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::certify {
namespace {

using math::ExprId;
using math::FormulaOp;
using math::PolyId;
using math::Rational;

class Expander {
public:
  Expander(normalize::Queries &queries, Failures &failures, math::ExactExprs &x, const normalize::Term &comp,
           const normalize::Env &env)
      : q_(queries), ring_(queries.context(), failures), x_(x), ctx_(queries.context()), f_(queries.formulas()),
        comp_(comp), env_(env) {}

  // e's summands each continued from `cur`.
  bool sum(ExprId e, const Partial &cur, std::vector<Partial> &out) {
    return Traversal<bool>::run(marble::visit(&Expander::sumStep, this, e, cur, out));
  }

private:
  // sum's and product's steps on the shared frames: summands, and factors one after another, at any depth.
  Traversal<bool> sumStep(ExprId e, const Partial &cur, std::vector<Partial> &out) {
    const std::expected<std::vector<ExprId>, math::Error> parts = math::compact_summands(ctx_, f_, e);
    if (!parts || parts->empty()) {
      co_return false;
    }
    if (parts->size() > 1) {
      for (const ExprId s : *parts) {
        if (!co_await marble::visit(&Expander::sumStep, this, s, cur, out)) {
          co_return false;
        }
      }
      co_return true;
    }
    const std::expected<std::vector<ExprId>, math::Error> factors = math::compact_factors(ctx_, f_, parts->front());
    co_return factors &&co_await marble::visit(&Expander::productStep, this, *factors, 0, cur, out);
  }

  // The factors from `at`, each continued from `cur`: a closed one a coefficient, an equality or an inequality a
  // bracket, a polynomial in the variables its monomials (one partial each), a defined form (not, or, ≠, ≤, …) its
  // definition, a sum distributed.
  Traversal<bool> productStep(const std::vector<ExprId> &factors, std::size_t at, Partial cur,
                              std::vector<Partial> &out) {
    if (out.size() > kMostTerms) {
      co_return false;
    }
    if (at == factors.size()) {
      out.push_back(std::move(cur));
      co_return true;
    }
    const ExprId e = factors[at];
    const mlir::FailureOr<math::Reading> reading = q_.reading(comp_, env_, e);
    if (mlir::failed(reading)) {
      co_return false;
    }
    if (*reading == math::Reading::closed) {
      cur.coefficient.push_back(x_.scalar(e));
      co_return co_await marble::visit(&Expander::productStep, this, factors, at + 1, std::move(cur), out);
    }
    const math::Formula &node = math::node(f_, e);
    if (node.op == FormulaOp::eq || node.op == FormulaOp::lt) {
      cur.brackets.push_back(e);
      co_return co_await marble::visit(&Expander::productStep, this, factors, at + 1, std::move(cur), out);
    }
    if (std::optional<std::vector<Partial>> monomials = polynomial(e, cur)) {
      for (const Partial &m : *monomials) {
        if (!co_await marble::visit(&Expander::productStep, this, factors, at + 1, m, out)) {
          co_return false;
        }
      }
      co_return true;
    }
    ExprId expanded = e;
    if (math::is_defined(node.op)) {
      const std::expected<ExprId, math::Error> unfolded = math::unfold(f_, e);
      if (!unfolded) {
        co_return false;
      }
      expanded = *unfolded;
    } else if (node.op != FormulaOp::add && node.op != FormulaOp::mul) {
      co_return false; // a weight that reads the rows or columns other than as a bracket or a polynomial
    }
    std::vector<Partial> heads;
    if (!co_await [&] { return sumStep(expanded, cur, heads); }) { // heads filled by the child
      co_return false;
    }
    for (const Partial &h : heads) {
      if (!co_await marble::visit(&Expander::productStep, this, factors, at + 1, h, out)) {
        co_return false;
      }
    }
    co_return true;
  }

  // e as a polynomial in the rows' and columns' variables (and the parameters): `cur` continued by each monomial; none
  // where e's canonical form has another atom (a bracket, a function).
  std::optional<std::vector<Partial>> polynomial(ExprId e, const Partial &cur) {
    const mlir::FailureOr<PolyId> p = q_.canonicalIn(comp_, env_, e);
    if (mlir::failed(p)) {
      return std::nullopt;
    }
    std::vector<Partial> out;
    for (const math::Term &t : ctx_.terms(*p)) {
      Partial next = cur;
      PolyId parameters = ctx_.constant(Rational(1));
      for (const math::Factor &fac : ctx_.factors(t.monomial)) {
        const math::Symbol &sym = ctx_.data(fac.symbol);
        if (sym.kind == math::SymbolKind::var && (sym.name == comp_.row || sym.name == comp_.col)) {
          next.powers[{sym.name == comp_.row, sym.path.empty() ? 0 : sym.path.front() - 1}] += fac.exponent;
        } else if (sym.kind == math::SymbolKind::param ||
                   (sym.kind == math::SymbolKind::power && !readsAxes(ctx_, comp_, sym))) {
          const std::optional<PolyId> power = ring_.pow(ctx_.symbol(fac.symbol), fac.exponent);
          const std::optional<PolyId> product = power ? ring_.mul(parameters, *power) : std::nullopt;
          if (!product) {
            return std::nullopt;
          }
          parameters = *product;
        } else {
          return std::nullopt;
        }
      }
      next.coefficient.push_back(x_.mul(x_.number(t.coefficient),
                                        ctx_.is_constant(parameters) ? x_.number(Rational(1)) : x_.size(parameters)));
      out.push_back(std::move(next));
    }
    return out;
  }

  normalize::Queries &q_;
  Ring ring_;
  math::ExactExprs &x_;
  math::Context &ctx_;
  math::Formulas &f_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
};

} // namespace

std::optional<std::vector<Partial>> expand(normalize::Queries &queries, Failures &failures, math::ExactExprs &x,
                                           const normalize::Term &comp, const normalize::Env &env, ExprId formula) {
  std::vector<Partial> out;
  return Expander(queries, failures, x, comp, env).sum(formula, Partial{}, out) ? std::optional(std::move(out))
                                                                                : std::nullopt;
}

bool readsAxes(const math::Context &ctx, const normalize::Term &comp, const math::Symbol &sym) {
  llvm::SmallVector<const math::Symbol *, 8> waiting{&sym}; // the symbols whose arguments are still to read (an or)
  while (!waiting.empty()) {
    for (const PolyId a : waiting.pop_back_val()->args) {
      for (const math::Term &t : ctx.terms(a)) {
        for (const math::Factor &fac : ctx.factors(t.monomial)) {
          const math::Symbol &s = ctx.data(fac.symbol);
          if (s.kind == math::SymbolKind::var && (s.name == comp.row || s.name == comp.col)) {
            return true;
          }
          if (s.kind != math::SymbolKind::param && s.kind != math::SymbolKind::var) {
            waiting.push_back(&s);
          }
        }
      }
    }
  }
  return false;
}

} // namespace marble::certify
