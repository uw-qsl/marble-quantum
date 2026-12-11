// A scalar formula as exact operations (ExactExpr.h, scalar): its literals, π, i, sums, products, quotients, powers,
// roots, exp, log and conj as the expressions' own, an Index used as a Value as its polynomial in the parameters (a
// size; so a closed polynomial with whole coefficients in Index formulas: integer_polynomial), and a finite geometric
// sum Σ_{k<m} c·r^(a·k + b) or c·e^(s·k + t) in closed form, c·r^b·(1 − r^(a·m))/(1 − r^a), its power kept symbolic
// where it is past the bits budget (ExactExprs::pow), so that a target past 2^64 has its value and a decimal from a
// ball. A formula that reads a free variable, and a part with no exact operation (a lookup, a bracket, a const), is the
// opaque scalar leaf: what the expressions decide (a sign, a phase, a growth class) they then decide by its form.

#include "Metered.h"
#include "Predicates.h"
#include "marble/math/Canonical.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Interval.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {
namespace {

// The innermost binder's variable, whole (de Bruijn 1).
bool bound(const Formula &n) { return n.op == FormulaOp::variable && n.bound == 1 && n.path.empty(); }

} // namespace

std::optional<XId> ExactExprs::scalar_leaf(ExprId f) {
  const Formula &n = math::node(formulas_, f); // the arena is a deque: the reference survives interning
  if (n.op == FormulaOp::integer || n.op == FormulaOp::rational) {
    return number(n.number); // a literal is its number, so that its sign and its phase are decided by its form
  }
  if (reads_free(formulas_, f) || free_bound(formulas_, f) != 0) {
    return make(Node{.op = XOp::scalar, .leaf = f.value()}); // a value of the comprehension's variables, or a binder's
  }
  // An Index used as a Value, and a closed polynomial with whole coefficients in Index formulas (conj(N) − 1, an
  // Index's conjugate; −1.0 + N, a decided bracket's value 1.0 in a certificate's entry): its
  // polynomial in the parameters, a size, as the Index of its value is, so that its sign and its growth are a
  // polynomial's.
  if (integer_polynomial(formulas_, f)) {
    std::optional<PolyId> index;
    if (const std::expected<PolyId, Error> p = canonical(ctx_, formulas_, f); p.has_value()) {
      // a scalar's form is embedded in the scalars, as its formula's sort is: retagged an Index where it is one
      const std::expected<std::optional<PolyId>, Error> retagged =
          detail::integer_form(ctx_, *p, detail::meter_of(ctx_));
      index = retagged.has_value() ? *retagged : std::nullopt;
    }
    if (index.has_value()) {
      return size(*index);
    }
    if (math::sort(formulas_, f) == Sort::index) {
      return make(Node{.op = XOp::scalar, .leaf = f.value()});
    }
  }
  if (n.op == FormulaOp::pi) {
    return pi();
  }
  if (n.op == FormulaOp::im) {
    return imag();
  }
  return std::nullopt;
}

auto ExactExprs::scalar_of(ExprId f) {
  // what scalar() keeps: a form made with no refusal standing
  const auto keep = [this, f](XId out) {
    if (out != XId{} && !ctx_.meter_refused()) {
      scalarForms_.emplace(f.value(), out);
    }
    return out;
  };
  std::optional<XId> known;
  if (const auto found = scalarForms_.find(f.value()); found != scalarForms_.end()) {
    known = found->second;
  } else if (const std::optional<XId> leaf = scalar_leaf(f)) {
    known = keep(*leaf);
  }
  return ChildRequest{.known = known, .make = [this, f] { return scalar_form_step(f); }, .take = keep};
}

XId ExactExprs::scalar(ExprId f) { return answerOf(scalar_of(f)); }

XId ExactExprs::opaque_scalar(ExprId f) {
  const Formula &n = math::node(formulas_, f);
  if (n.op == FormulaOp::integer || n.op == FormulaOp::rational) {
    return number(n.number);
  }
  return make(Node{.op = XOp::scalar, .leaf = f.value()});
}

// Made by scalar_of only, for a formula that is no leaf (scalar_leaf).
Traversal<XId> ExactExprs::scalar_form_step(ExprId f) {
  const Formula n = math::node(formulas_, f); // a copy: canonical() may grow the arena
  if (n.op == FormulaOp::add || n.op == FormulaOp::mul) {
    std::vector<XId> out;
    out.reserve(n.args.size());
    for (const ExprId a : n.args) {
      out.push_back(co_await scalar_of(a));
    }
    co_return n.op == FormulaOp::add ? add(out) : mul(out);
  }
  if ((n.op == FormulaOp::sub || n.op == FormulaOp::quotient) && n.args.size() == 2) {
    const XId a = co_await scalar_of(n.args[0]);
    const XId b = co_await scalar_of(n.args[1]);
    co_return n.op == FormulaOp::sub ? sub(a, b) : quotient(a, b);
  }
  if (n.op == FormulaOp::neg) {
    co_return neg(co_await scalar_of(n.args[0]));
  }
  if (n.op == FormulaOp::exp || n.op == FormulaOp::log || n.op == FormulaOp::sqrt || n.op == FormulaOp::conj) {
    const XId a = co_await scalar_of(n.args[0]);
    co_return n.op == FormulaOp::exp ? exp(a)
    : n.op == FormulaOp::log         ? log(a)
    : n.op == FormulaOp::sqrt        ? sqrt(a)
                                     : conj(a);
  }
  if (n.op == FormulaOp::pow) { // a scalar base to an Index exponent
    const XId base = co_await scalar_of(n.args[0]);
    co_return pow(base, co_await scalar_of(n.args[1]));
  }
  if (n.op == FormulaOp::phase && n.args.size() == 2) { // exp(2π·i·e/m), 1 at m = 0 as e/0 = 0: |phase(g, 2^n)| is 1
    const XId two = number(Rational(2));
    const XId half_turn = pi();
    const XId i = imag();
    const XId top = co_await scalar_of(n.args[0]);
    const std::vector<XId> angle{two, half_turn, i, quotient(top, co_await scalar_of(n.args[1]))};
    co_return exp(mul(angle));
  }
  if (n.op == FormulaOp::sum) {
    if (const std::optional<XId> closed = co_await visit(&ExactExprs::geometric_sum_step, this, n)) {
      co_return *closed;
    }
  }
  co_return make(Node{.op = XOp::scalar, .leaf = f.value()});
}

Traversal<std::optional<std::pair<XId, XId>>> ExactExprs::linear_in_bound_step(ExprId e) {
  const Formula n = math::node(formulas_, e);
  if (bound(n)) {
    co_return std::pair(number(Rational(1)), number(Rational(0)));
  }
  if (free_bound(formulas_, e) == 0) {
    const XId zero = number(Rational(0));
    co_return std::pair(zero, co_await scalar_of(e));
  }
  if (n.op == FormulaOp::neg) {
    const auto inner = co_await visit(&ExactExprs::linear_in_bound_step, this, n.args[0]);
    co_return inner ? std::optional(std::pair(neg(inner->first), neg(inner->second))) : std::nullopt;
  }
  if (n.op == FormulaOp::add || n.op == FormulaOp::sub) {
    XId slope = number(Rational(0));
    XId intercept = number(Rational(0));
    for (std::size_t k = 0; k < n.args.size(); ++k) {
      const auto part = co_await visit(&ExactExprs::linear_in_bound_step, this, n.args[k]);
      if (!part) {
        co_return std::nullopt;
      }
      const bool minus = n.op == FormulaOp::sub && k > 0;
      slope = add(slope, minus ? neg(part->first) : part->first);
      intercept = add(intercept, minus ? neg(part->second) : part->second);
    }
    co_return std::pair(slope, intercept);
  }
  if (n.op == FormulaOp::mul) { // one factor linear in the variable, the others closed
    std::optional<std::pair<XId, XId>> linear;
    XId scale = number(Rational(1));
    for (const ExprId a : n.args) {
      if (free_bound(formulas_, a) == 0) {
        scale = mul(scale, co_await scalar_of(a));
        continue;
      }
      if (linear) {
        co_return std::nullopt; // the variable twice: not linear
      }
      linear = co_await visit(&ExactExprs::linear_in_bound_step, this, a);
      if (!linear) {
        co_return std::nullopt;
      }
    }
    co_return linear ? std::optional(std::pair(mul(scale, linear->first), mul(scale, linear->second))) : std::nullopt;
  }
  co_return std::nullopt;
}

Traversal<std::optional<XId>> ExactExprs::geometric_sum_step(const Formula &s) {
  if (s.shape.size() != 1 || s.args.size() != 1 || free_bound(formulas_, s.shape[0]) != 0) {
    co_return std::nullopt;
  }
  const std::expected<PolyId, Error> extent = canonical(ctx_, formulas_, s.shape[0]);
  if (!extent.has_value() ||
      !(extreme_size(*extent, 1) >= Rational(1))) { // a size, else Range (n − 3) at n = 1 would close to −3/4
    co_return std::nullopt;
  }
  const XId m = size(*extent);
  const Formula body = math::node(formulas_, s.args[0]);
  const std::vector<ExprId> factors = body.op == FormulaOp::mul ? body.args : std::vector<ExprId>{s.args[0]};
  XId c = number(Rational(1));
  std::optional<std::pair<XId, XId>> geometric; // r and the lead r^b (or e^t)
  for (const ExprId a : factors) {
    if (free_bound(formulas_, a) == 0) {
      c = mul(c, co_await scalar_of(a));
      continue;
    }
    if (geometric) {
      co_return std::nullopt; // two factors read the variable
    }
    const Formula g = math::node(formulas_, a);
    if (g.op == FormulaOp::pow && free_bound(formulas_, g.args[0]) == 0) { // B^(a·k + b): r = B^a, lead B^b
      const auto e = co_await visit(&ExactExprs::linear_in_bound_step, this, g.args[1]);
      if (!e) {
        co_return std::nullopt;
      }
      const XId base = co_await scalar_of(g.args[0]);
      // B^b·(B^a)^k holds for a scalar power of a base not 0 (0^e is 1 at e = 0 and else 0, so a sum of 0^(2 − k) is 1
      // where the closed form gives 0); an index power, a natural's power, would hold too, but only the scalar is taken
      if (math::sort(formulas_, a) != Sort::scalar || is_zero(base) != Truth::no) {
        co_return std::nullopt;
      }
      geometric = std::pair(pow(base, e->first), pow(base, e->second));
    } else if (g.op == FormulaOp::exp) { // e^(s·k + t): r = e^s, lead e^t
      const auto e = co_await visit(&ExactExprs::linear_in_bound_step, this, g.args[0]);
      if (!e) {
        co_return std::nullopt;
      }
      geometric = std::pair(exp(e->first), exp(e->second));
    } else {
      co_return std::nullopt;
    }
  }
  if (!geometric) {
    co_return std::nullopt; // a body that does not read the variable: canonical forms close it (Faulhaber, a count)
  }
  const auto &[r, lead] = *geometric;
  const XId one = number(Rational(1));
  if (equals(r, one) == Truth::yes) {
    co_return mul(std::vector<XId>{c, lead, m});
  }
  if (is_zero(sub(r, one)) != Truth::no) {
    co_return std::nullopt; // r ≠ 1 not decided: no closed form chosen
  }
  co_return mul(std::vector<XId>{c, lead, quotient(sub(one, pow(r, m)), sub(one, r))});
}

} // namespace marble::math
