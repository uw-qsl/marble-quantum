// What an exact expression's form says about its value (ExactDecider.h): real, and at least 0. Each is a walk of its
// DAG, memoized by node, that answers yes only where every value of that form has the property, no only where the form
// rules it out (a root of unity is not real), and unknown otherwise.

#include "ExactAlgebraic.h"
#include "ExactDecider.h"
#include "ExactSignWalk.h"
#include "Metered.h"
#include "marble/math/Decide.h"

namespace marble::math {

Truth ExactExprs::Decider::real_by_form(XId c) {
  if (const auto found = reals.find(c.value); found != reals.end()) {
    return found->second;
  }
  using Frame = TraversalFrame<XId, Truth>;
  return Frame::run(c, [this](XId value) -> Frame {
    if (const auto found = reals.find(value.value); found != reals.end()) {
      co_return found->second;
    }
    const BudgetCuts cuts(exprs.context());
    const auto remember = [&](Truth result) {
      if (result != Truth::unknown || !cuts.seen()) {
        reals[value.value] = result;
      }
      return result;
    };
    const auto &n = exprs.node(value);
    switch (n.op) {
    case XOp::number:
    case XOp::pi:
    case XOp::found:
    case XOp::abs:
    case XOp::width:
    case XOp::tz:
    case XOp::popcount:
    case XOp::mod:
    case XOp::call:
    case XOp::tcount:
    case XOp::rcount:
    case XOp::positive:
    case XOp::arg:
    case XOp::size:
      co_return remember(Truth::yes);
    case XOp::root:
      co_return remember(Truth::no);
    case XOp::algebraic:
      co_return remember(exprs.algebraic().is_real(n.leaf) ? Truth::yes : Truth::no);
    case XOp::scalar:
      co_return remember(Truth::unknown);
    case XOp::add:
    case XOp::mul:
    case XOp::quotient:
    case XOp::max:
    case XOp::exp:
    case XOp::conj:
    case XOp::pow:
    case XOp::sqrt:
    case XOp::log:
    case XOp::cos:
    case XOp::sin:
    case XOp::atan:
    case XOp::acos:
      break;
    }
    for (const XId child : n.args) {
      if ((co_await child) != Truth::yes) {
        co_return remember(Truth::unknown);
      }
    }
    const auto atLeast = [&](XId a, std::int64_t v) { return exprs.less(a, exprs.number(Rational(v))) == Truth::no; };
    bool real = true;
    if (n.op == XOp::pow) { // a real base to an integer power, or a base at least 0 to a real power
      const auto exponent = exprs.rational(n.args[1]);
      const bool integral = exponent && exponent->denominator() == Integer(1);
      real = integral || nonnegative_by_form(n.args[0]) == Truth::yes;
    } else if (n.op == XOp::sqrt || n.op == XOp::log) {
      // of a value at least 0: by its form (a size by the domain's decision, n + 1 at n ≥ 0), or decided
      real = nonnegative_by_form(n.args[0]) == Truth::yes || atLeast(n.args[0], 0);
    } else if (n.op == XOp::acos) {
      real = atLeast(n.args[0], -1) && exprs.less(exprs.number(Rational(1)), n.args[0]) == Truth::no;
    }
    co_return remember(real ? Truth::yes : Truth::unknown);
  });
}

Truth ExactExprs::Decider::nonnegative_by_form(XId c) {
  // positive_form's walk (ExactSignWalk.h) with the decider's answers: a size by the domain's decision (2 − N is not
  // at least 0), an exponent by real_by_form, a modulus by an exact comparison with 0
  struct Decided {
    Decider &d;
    [[nodiscard]] bool size(PolyId p) const {
      const std::expected<Tri, Error> sign = math::nonneg(d.exprs.context(), p);
      return sign.has_value() && *sign == Tri::true_;
    }
    [[nodiscard]] bool real(XId e) const { return d.real_by_form(e) == Truth::yes; }
    [[nodiscard]] bool modulus(XId m) const { return d.exprs.less(d.exprs.number(Rational(0)), m) == Truth::yes; }
    [[nodiscard]] BudgetCuts cuts() const { return BudgetCuts(d.exprs.context()); }
  } oracles{*this};
  return detail::nonnegative_walk(exprs, c, nonnegatives, oracles) ? Truth::yes : Truth::unknown;
}

} // namespace marble::math
