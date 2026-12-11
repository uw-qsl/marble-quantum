// An exact expression's growth class in the parameters (ExactExpr.h): bounded, polylog in N, superpolylog, or not
// certified, each node classified once. Every rule is sound for magnitudes: a class only bounds a value from above,
// except superpolylog, which also means eventually positive and above every polylog value.

#include <algorithm>
#include <set>

#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {
namespace {

Growth worst(Growth a, Growth b) { return std::max(a, b); }

} // namespace

std::optional<Growth> ExactExprs::growth_of_widths(XId e, GrowthMemo &memo) const {
  using Frame = TraversalFrame<XId, std::optional<Growth>>;
  return Frame::run(e, [&](XId value) -> Frame {
    // each node once, so a sum of widths shared as a DAG is not walked as a tree
    if (const auto found = memo.widths.find(value.value); found != memo.widths.end()) {
      co_return found->second;
    }
    const Node &n = nodes_[value.value];
    const auto keep = [&](std::optional<Growth> result) {
      memo.widths.emplace(value.value, result);
      return result;
    };
    if (n.op == XOp::number) {
      co_return keep(Growth::constant);
    }
    if (n.op == XOp::width) { // 2^w(m) < 2·m
      co_return keep(memo.of.at(n.args[0].value));
    }
    if (n.op == XOp::mul && n.args.size() == 2 && nodes_[n.args[0].value].op == XOp::number &&
        nodes_[n.args[0].value].number.sign() >= 0) { // k·w(m), k ≥ 0: m^k (2^(−w(N)) is about 1/N)
      co_return keep((co_await n.args[1]));
    }
    if (n.op != XOp::add) {
      co_return keep(std::nullopt);
    }
    Growth worstOf = Growth::constant;
    for (const XId a : n.args) {
      const std::optional<Growth> g = (co_await a);
      if (!g) {
        co_return keep(std::nullopt);
      }
      worstOf = worst(worstOf, *g);
    }
    co_return keep(worstOf);
  });
}

Growth ExactExprs::growth(XId c, const std::set<std::string, std::less<>> &logParams) const {
  GrowthMemo memo;
  return growth_at(c, logParams, memo);
}

Growth ExactExprs::negated_growth(XId c, GrowthMemo &memo) const {
  using Frame = TraversalFrame<XId, Growth>;
  return Frame::run(c, [&](XId value) -> Frame {
    if (const auto found = memo.negated.find(value.value); found != memo.negated.end()) {
      co_return found->second;
    }
    const Node &n = nodes_[value.value];
    const Growth of = memo.of.at(value.value);
    Growth out = of <= Growth::polylog ? of : Growth::uncertified; // a bound on a magnitude holds for −c
    if (n.op == XOp::add) {
      out = Growth::constant;
      for (const XId a : n.args) {
        out = worst(out, (co_await a));
      }
    } else if (n.op == XOp::size && superpolylog_size(PolyId(n.leaf), true)) {
      out = Growth::superpolylog;
    } else if (n.op == XOp::mul) { // the mul rule with the negative number's negation, which is bounded below
      const auto negative = [&](XId a) {
        const Node &f = nodes_[a.value];
        return f.op == XOp::number && f.number.sign() < 0;
      };
      const bool grows =
          std::ranges::any_of(n.args, [&](XId a) { return memo.of.at(a.value) == Growth::superpolylog; });
      if (grows && std::ranges::count_if(n.args, negative) == 1 && std::ranges::all_of(n.args, [&](XId a) {
            const Growth g = memo.of.at(a.value);
            return g != Growth::uncertified && (negative(a) || bounded_below(a) || g == Growth::superpolylog);
          })) {
        out = Growth::superpolylog;
      }
    }
    memo.negated.emplace(value.value, out);
    co_return out;
  });
}

Growth ExactExprs::growth_at(XId c, const std::set<std::string, std::less<>> &logParams, GrowthMemo &memo) const {
  using Frame = TraversalFrame<XId, Growth>;
  return Frame::run(c, [&](XId value) -> Frame {
    if (const auto found = memo.of.find(value.value); found != memo.of.end()) {
      co_return found->second;
    }
    const Node &n = nodes_[value.value];
    Growth args = Growth::constant;
    for (const XId a : n.args) {
      args = worst(args, (co_await a));
    }
    Growth out = Growth::uncertified;
    switch (n.op) {
    case XOp::number:
    case XOp::pi:
    case XOp::root:
    case XOp::algebraic:
    case XOp::tcount:
    case XOp::rcount:
    case XOp::positive: // 0 or 1
      out = Growth::constant;
      break;
    case XOp::size:
      out = size_bound(PolyId(n.leaf), logParams, memo).magnitude;
      break;
    case XOp::scalar: // a value, not a count: constant where it reads no parameter (a const, a table's entry)
      out = fixed_formula(ExprId(n.leaf)) ? Growth::constant : Growth::uncertified;
      break;
    case XOp::found: // no bound before lowering, so no growth class
      out = Growth::uncertified;
      break;
    case XOp::max: // at least each item
      out = std::ranges::any_of(n.args, [&](XId a) { return memo.of.at(a.value) == Growth::superpolylog; })
                ? Growth::superpolylog
                : args;
      break;
    // A superpolylog value is eventually positive and above every polylog one (each rule below keeps that), and every
    // other class bounds a magnitude from above only: (1/2)^w(N) is constant, and N·(1/2)^w(N) at most 1.
    case XOp::add: // a superpolylog part and parts at most polylog in magnitude (a difference of two growing ones has a
                   // product by −1 among them, which is not certified)
    case XOp::sqrt:
    case XOp::conj: // of a real value, the value
      out = args;
      break;
    case XOp::abs: // a value's class, or its negation's
      out = args == Growth::uncertified ? negated_growth(n.args[0], memo) : args;
      break;
    case XOp::mul: // a superpolylog factor, each other superpolylog or bounded below by a positive constant
      out = args == Growth::superpolylog &&
                    !std::ranges::all_of(
                        n.args, [&](XId a) { return bounded_below(a) || memo.of.at(a.value) == Growth::superpolylog; })
                ? Growth::uncertified
                : args;
      break;
    case XOp::quotient: { // the numerator's class over a denominator bounded below or fixed (a const's: a constant
                          // multiplier; 1/(1/2)^w(N) grows as N); a superpolylog numerator over a positive one
                          // at most polylog
      const Growth top = memo.of.at(n.args[0].value);
      const Growth bottom = memo.of.at(n.args[1].value);
      const bool away = bounded_away(n.args[1]) || parameter_free(n.args[1]);
      out = !away                                                   ? Growth::uncertified
            : top != Growth::superpolylog                           ? top
            : bounded_below(n.args[1]) && bottom <= Growth::polylog ? Growth::superpolylog
                                                                    : Growth::uncertified;
      break;
    }
    // A class bounds a magnitude from above, so a function bounded only on the reals needs a real argument (else
    // log(1/2^p) and arccos(2^p) would be called constant): cos and sin are e^|Im z| at a complex z, arctan has poles
    // at ±i, |arccos z| is at most π + log(1 + 2|z|), and |log x| is at most x's bound's log only where x is bounded
    // below by a positive constant.
    case XOp::arg: // in [−π, π]
      out = args == Growth::superpolylog ? Growth::constant : args;
      break;
    case XOp::cos: // bounded at a bounded argument, and on the reals
    case XOp::sin:
      out = args == Growth::constant || positive_form(n.args[0]) ? Growth::constant : Growth::uncertified;
      break;
    case XOp::atan:
      out = positive_form(n.args[0]) ? Growth::constant : Growth::uncertified;
      break;
    case XOp::acos:
      out = args == Growth::superpolylog ? Growth::uncertified : args;
      break;
    case XOp::log:
      out = args != Growth::superpolylog && bounded_away(n.args[0]) ? args : Growth::uncertified;
      break;
    case XOp::exp: // e to a growing exponent grows faster than any polynomial; to a superpolylog one, faster than it
      out = args == Growth::constant       ? Growth::constant
            : args == Growth::superpolylog ? Growth::superpolylog
                                           : Growth::uncertified;
      break;
    case XOp::pow: { // polylog to a constant power; c^(k·w(m) + …), as m^(k·log₂ c) at most, as the sizes m grow; any
                     // other growing exponent is not certified
      const Node &base = nodes_[n.args[0].value];
      const Node &exponent = nodes_[n.args[1].value];
      const Growth grows = memo.of.at(n.args[1].value);
      if (grows == Growth::constant) { // a positive number keeps the base's class; a negative one, or another bounded
                                       // exponent, needs a base bounded below or fixed (((1/2)^w(N))^(−1) is N)
        const Growth of = memo.of.at(n.args[0].value);
        const bool away = bounded_away(n.args[0]) || parameter_free(n.args[0]);
        if (exponent.op == XOp::number) {
          const int sign = exponent.number.sign();
          out = sign > 0 ? of : sign == 0 || away ? Growth::constant : Growth::uncertified;
        } else {
          out = of <= Growth::polylog && away ? of : Growth::uncertified;
        }
      } else if (const std::optional<Growth> widths = growth_of_widths(n.args[1], memo);
                 widths && memo.of.at(n.args[0].value) == Growth::constant &&
                 (!below_zero(n.args[1]) || bounded_away(n.args[0]) || parameter_free(n.args[0]))) {
        // c^(−5) of a c that goes to 0 grows ((1/p)^(w(n) − 5) is p^5 at n = 1)
        // m^(k·log₂ c): as m for c > 1, at most 1 for 0 ≤ c ≤ 1, so superpolylog only for a number c > 1; a base below
        // −1 grows in magnitude with a sign that alternates ((−3)^w(N)), and |c| ≤ 1 stays at most 1
        const bool above = base.op == XOp::number && Rational(1) < base.number;
        const bool below =
            base.op == XOp::number && !(Rational(1) < (base.number.sign() < 0 ? -base.number : base.number));
        out = *widths != Growth::superpolylog ? *widths
              : above                         ? Growth::superpolylog
              : below                         ? Growth::constant
                                              : Growth::uncertified;
      } else if (base.op == XOp::number && Rational(1) < base.number &&
                 (grows == Growth::superpolylog || grows_linearly(n.args[1]))) {
        out = Growth::superpolylog; // c > 1 to an exponent growing at least linearly in a parameter
      }
      break;
    }
    case XOp::width:
    case XOp::tz:
    case XOp::popcount: // at most the bits of the argument: log₂ of its class (w(2^(2^n)) is 2^n, no polylog)
      out = args <= Growth::polylog ? args : log_of(n.args[0], logParams, memo) ? Growth::polylog : Growth::uncertified;
      break;
    case XOp::call: // of constants a constant; else as the function declares, in its arguments (sizes: a count of a
                    // size is polylog in it), where log₂ of each is polylog
      out = args == Growth::constant                                                         ? Growth::constant
            : std::ranges::all_of(n.args, [&](XId a) { return log_of(a, logParams, memo); }) ? functions_[n.leaf].growth
                                                                                             : Growth::uncertified;
      break;
    case XOp::mod: { // below the modulus where it is at least 1 everywhere (a mod 0 = a): its class, not certified
                     // super
      const Growth bound = at_least_one(n.args[1]) ? memo.of.at(n.args[1].value) : args;
      out = bound == Growth::superpolylog ? Growth::uncertified : bound;
      break;
    }
    }
    // A maximum, sum or product no rule above certifies can still be bounded at every point by its form (range_by_form
    // gives both ends): max(0, −max(−3, 3 + tz(5·2^n·3^n) − (n + 5))) is in [0, 3] whatever n is, a constant magnitude.
    if (out == Growth::uncertified && (n.op == XOp::max || n.op == XOp::add || n.op == XOp::mul)) {
      if (const Range range = range_by_form(value); range.lo && range.hi) {
        out = Growth::constant;
      }
    }
    memo.of.emplace(value.value, out);
    co_return out;
  });
}

} // namespace marble::math
