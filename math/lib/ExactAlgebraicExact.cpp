// Exact algebraic values of expressions (ExactAlgebraic.h), including sines and cosines with algebraic phases: one
// qqbar built operation by operation in the decision's recipe, each charged before it runs by the degrees and heights
// of its operands (Cost.h); past its limit, nullopt: the safe branch.

#include <algorithm>
#include <limits>

#include "Cost.h"
#include "ExactAlgebraic.h"
#include "marble/math/BudgetCuts.h"

namespace marble::math {

std::optional<Qqbar> ExactExprs::Algebraic::exact(XId c) { return evaluate({.value = c}); }

std::optional<Qqbar> ExactExprs::Algebraic::evaluate(Request root) {
  return Frame::run(root, [this](Request request) {
    return request.operation == Evaluation::number ? exactFrame(request.value) : phaseFrame(request.value);
  });
}

ExactExprs::Algebraic::Frame ExactExprs::Algebraic::exactFrame(XId c) {
  if (values_.size() < x.size()) {
    values_.resize(x.size());
    valued_.resize(x.size(), false);
  }
  if (valued_[c.value]) {
    co_return values_[c.value];
  }
  const BudgetCuts cuts(x.context());
  const Node &n = x.node(c);
  std::vector<Qqbar> args;
  const std::optional<Rational> power = n.op == XOp::pow ? x.rational(n.args[1]) : std::nullopt;
  const auto exponent = power ? power->numerator().as_int64_safe_to_add() : std::nullopt;
  const auto divisor =
      power ? power->denominator().as_natural_at_most(std::numeric_limits<slong>::max()) : std::nullopt;
  const bool needsOperands = n.op == XOp::add || n.op == XOp::mul || n.op == XOp::quotient || n.op == XOp::max ||
                             n.op == XOp::sqrt || n.op == XOp::conj || n.op == XOp::abs ||
                             (n.op == XOp::pow && exponent && divisor);
  if (needsOperands) {
    for (const XId child : n.args) {
      auto answer = co_await Request{.value = child};
      if (!answer) {
        break;
      }
      args.push_back(*std::move(answer));
    }
  }
  const bool complete = args.size() == n.args.size();
  // the operation's cost, charged before it runs
  const auto binary = [&](const Qqbar &a, const Qqbar &b) {
    return afford(
        detail::algebraic_binary_ops(degree_of(a.get()), degree_of(b.get()), height_of(a.get()), height_of(b.get())));
  };
  std::optional<Qqbar> out;
  switch (n.op) {
  case XOp::number: {
    Qqbar v;
    qqbar_set_fmpq(v.get(), n.number.raw());
    out = std::move(v);
    break;
  }
  case XOp::algebraic:
    if (const Qqbar *v = value_of(n.leaf)) {
      out = *v;
    }
    break;
  case XOp::add:
  case XOp::mul: {
    if (!complete) {
      break;
    }
    Qqbar v;
    std::span<Qqbar> operands(args);
    if (x.shared_sum(c)) { // butterfly's binary sum: its first operand was already evaluated
      v = std::move(operands.front());
      operands = operands.subspan(1);
    } else {
      qqbar_set_si(v.get(), n.op == XOp::add ? 0 : 1);
    }
    bool done = true;
    for (const Qqbar &a : operands) {
      done = done && binary(v, a);
      if (!done) {
        break;
      }
      Qqbar next;
      (n.op == XOp::add ? qqbar_add : qqbar_mul)(next.get(), v.get(), a.get());
      v = std::move(next);
    }
    if (done) {
      out = std::move(v);
    }
    break;
  }
  case XOp::quotient: { // a / 0 = 0
    if (!complete) {
      break;
    }
    Qqbar v;
    if (qqbar_is_zero(args[1].get()) != 0) {
      qqbar_zero(v.get());
      out = std::move(v);
    } else if (binary(args[0], args[1])) {
      qqbar_div(v.get(), args[0].get(), args[1].get());
      out = std::move(v);
    }
    break;
  }
  case XOp::max: {
    if (!complete || args.empty() ||
        !std::ranges::all_of(args, [](const Qqbar &a) { return qqbar_is_real(a.get()) != 0; })) {
      break;
    }
    std::size_t largest = 0;
    for (std::size_t i = 1; i < args.size(); ++i) {
      if (!binary(args[largest], args[i])) {
        co_return std::nullopt;
      }
      if (qqbar_cmp_re(args[largest].get(), args[i].get()) < 0) {
        largest = i;
      }
    }
    out = args[largest];
    break;
  }
  case XOp::pow: { // the principal rational power; a negative power of 0 is 0
    if (!exponent || !divisor || !complete) {
      break;
    }
    Qqbar v;
    const auto magnitude = static_cast<std::uint64_t>(*exponent < 0 ? -*exponent : *exponent);
    if (qqbar_is_zero(args[0].get()) != 0) {
      qqbar_set_si(v.get(), *exponent == 0 ? 1 : 0);
      out = std::move(v);
    } else {
      Qqbar root = args[0];
      if (*divisor != 1) {
        if (!afford(*divisor * detail::algebraic_binary_ops(degree_of(root.get()), degree_of(root.get()),
                                                            height_of(root.get()), 1))) {
          break;
        }
        // The principal q-th root has argument arg(base)/q. Raising it to p gives exp((p/q)*Log(base)), including
        // for a negative base and a negative p; an odd root of a negative real is not taken on the real branch.
        qqbar_root_ui(root.get(), root.get(), static_cast<ulong>(*divisor));
      }
      if (!afford(magnitude * detail::algebraic_binary_ops(degree_of(root.get()), degree_of(root.get()),
                                                           height_of(root.get()), height_of(root.get())))) {
        break;
      }
      qqbar_pow_si(v.get(), root.get(), static_cast<slong>(*exponent));
      out = std::move(v);
    }
    break;
  }
  case XOp::sqrt: { // the principal root
    if (!complete) {
      break;
    }
    const Qqbar &a = args[0];
    if (afford(detail::algebraic_binary_ops(degree_of(a.get()), 2, height_of(a.get()), 1))) {
      Qqbar v;
      qqbar_root_ui(v.get(), a.get(), 2);
      out = std::move(v);
    }
    break;
  }
  case XOp::conj:
    if (complete) {
      Qqbar v;
      qqbar_conj(v.get(), args[0].get());
      out = std::move(v);
    }
    break;
  case XOp::abs:
    if (complete && afford(detail::algebraic_binary_ops(degree_of(args[0].get()), degree_of(args[0].get()),
                                                        height_of(args[0].get()), height_of(args[0].get())))) {
      Qqbar v;
      qqbar_abs(v.get(), args[0].get());
      out = std::move(v);
    }
    break;
  case XOp::root: { // exp(2πi·a/b), of degree φ(b): charged by b
    const std::optional<std::int64_t> a = n.number.numerator().as_int64_safe_to_add();
    const std::optional<std::int64_t> b = n.number.denominator().as_int64_safe_to_add();
    if (a && b &&
        afford(detail::algebraic_binary_ops(static_cast<std::uint64_t>(*b), static_cast<std::uint64_t>(*b), 1, 1))) {
      Qqbar v;
      qqbar_exp_pi_i(v.get(), 2 * *a, static_cast<ulong>(*b));
      out = std::move(v);
    }
    break;
  }
  case XOp::cos:
  case XOp::sin:
    if (const auto phase = co_await Request{.value = n.args[0], .operation = Evaluation::phase};
        phase && afford(detail::algebraic_binary_ops(degree_of(phase->get()), degree_of(phase->get()),
                                                     height_of(phase->get()), height_of(phase->get())))) {
      Qqbar value;
      (n.op == XOp::cos ? qqbar_re : qqbar_im)(value.get(), phase->get());
      out = std::move(value);
    }
    break;
  case XOp::size: // a value of another kind: π, a size, a function of a real, a count: no qqbar
  case XOp::scalar:
  case XOp::pi:
  case XOp::acos:
  case XOp::atan:
  case XOp::exp:
  case XOp::log:
  case XOp::arg:
  case XOp::width:
  case XOp::tz:
  case XOp::mod:
  case XOp::popcount:
  case XOp::tcount:
  case XOp::rcount:
  case XOp::positive:
  case XOp::call:
  case XOp::found:
    break;
  }
  if (!cuts.seen()) { // an interrupted boundary comparison may succeed when asked again with room
    valued_[c.value] = true;
    values_[c.value] = out;
  }
  co_return out;
}

} // namespace marble::math
