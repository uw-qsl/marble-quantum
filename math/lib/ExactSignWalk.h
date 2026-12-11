#pragma once

// Whether an exact expression is at least 0 by its form (ExactExpr.h): the one walk that ExactExprs::positive_form and
// the decider's nonnegative_by_form share, so their rules cannot drift apart. Each brings its own answers to the three
// questions a form leaves open: a size node's sign, an exponent's realness and a modulus's positivity, by form only or
// by the decider's procedures. Each node is read once (`memo`: a DAG's sharing). Internal to math/lib.

#include <algorithm>
#include <cstdint>
#include <map>

#include "ExactAlgebraic.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math::detail {

// The cuts a walk by form alone meets: none, since it asks no procedure a budget can cut short.
struct NoBudgetCuts {
  [[nodiscard]] static bool seen() { return false; }
};

// `Oracles` has bool size(PolyId), real(XId) (an exponent's, and an even power's base) and modulus(XId) (the modulus at
// least 1, so a mod m lies in [0, m)), and
// cuts(), a watch whose seen() tells whether a budget cut one of their answers short since it began (BudgetCuts, or
// NoBudgetCuts): a false a cut made is not kept in `memo`, so the node is walked again when asked again.
template <class Oracles>
bool nonnegative_walk(const ExactExprs &x, XId c, std::map<std::uint32_t, bool> &memo, Oracles &oracles) {
  using Frame = TraversalFrame<XId, bool>;
  return Frame::run(c, [&](XId value) -> Frame {
    if (const auto found = memo.find(value.value); found != memo.end()) {
      co_return found->second;
    }
    const auto cuts = oracles.cuts();
    const ExactExprs::Node &n = x.node(value);
    bool yes = false;
    switch (n.op) {
    case XOp::number:
      yes = n.number.sign() >= 0;
      break;
    case XOp::size: // an index polynomial: any sign (−2^(2n + 1) is one), the oracle's
      yes = oracles.size(PolyId(n.leaf));
      break;
    case XOp::pi:
    case XOp::found: // a modulus
    case XOp::abs:
    case XOp::width:
    case XOp::tz:
    case XOp::popcount:
    case XOp::tcount:
    case XOp::rcount:
    case XOp::positive:
      yes = true;
      break;
    case XOp::algebraic: // exact: the sign of a real algebraic number
      yes = x.algebraic().nonnegative(n.leaf);
      break;
    case XOp::exp: // e to a real power
      yes = oracles.real(n.args[0]);
      break;
    case XOp::acos: // in [0, π] where it is real
      yes = oracles.real(value);
      break;
    case XOp::atan: // of a value at least 0 (odd, increasing)
      yes = (co_await n.args[0]);
      break;
    case XOp::mod: // the remainder by a modulus at least 1
      yes = oracles.modulus(n.args[1]);
      break;
    case XOp::sqrt: // the principal root of a value at least 0
    case XOp::add:
    case XOp::mul:
    case XOp::quotient: // of values at least 0 (s / 0 = 0)
    case XOp::max:
      yes = true;
      for (const XId child : n.args) {
        if (!(co_await child)) {
          yes = false;
          break;
        }
      }
      break;
    case XOp::pow: // a base at least 0 to a real power (0^−k = 0), or a real base to an even natural power
      if (const ExactExprs::Node &exponent = x.node(n.args[1]);
          exponent.op == XOp::number && exponent.number.is_integer() && exponent.number.sign() >= 0 &&
          (exponent.number.is_zero() || trailing_zeros(exponent.number.numerator()) > 0) && oracles.real(n.args[0])) {
        yes = true; // x^(2k) = (x^k)² for a real x: (2^n + i)², a complex base, is not read so
        break;
      }
      yes = (co_await n.args[0]) && oracles.real(n.args[1]);
      break;
    case XOp::call: // a host's integer or defined value: no sign by its form
    case XOp::cos:  // a sign that changes with its argument
    case XOp::sin:
    case XOp::root:
    case XOp::scalar:
    case XOp::log:
    case XOp::conj:
    case XOp::arg:
      break;
    }
    if (yes || !cuts.seen()) {
      memo.emplace(value.value, yes);
    }
    co_return yes;
  });
}

} // namespace marble::math::detail
