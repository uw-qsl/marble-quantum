// The atoms of a weight read as a polynomial in the signs of x's bits: a bit, [bit = 0 or 1], a window value
// (x div 2^a) mod 2^n, and a sum over a window of the bits weighted by 1 or by 2^b. Each atom is one window form.

#include "Construct/BitFactors.h"
#include "Construct/Registers.h"
#include "Construct/WalshSumReader.h"
#include "marble/Support/Check.h"
#include "marble/math/Canonical.h"
#include "marble/math/Rewrite.h"

namespace marble::construct {

using math::ExprId;
using math::FormulaOp;
using math::PolyId;
using math::XId;

// c0 + u·Σ_{b<n} r^b z_(pos + b) for the bits' value x = (1 − z)/2: a bit (n = 1), a popcount, or a bit-weighted sum.
Read Reader::ofForm(const Position &pos, PolyId n, bool doubling, bool zeroBit) {
  const XId half = x_.number(*math::Rational::fraction(math::Integer(1), math::Integer(2)));
  auto [c0, fresh] = halfOfWeights_.try_emplace(std::pair(n.value(), doubling));
  if (fresh) {
    const XId size = x_.size(n);
    const XId weights = doubling ? x_.sub(x_.pow(number(2), size), number(1)) : size; // Σ_b r^b
    c0->second = x_.mul(half, weights);
  }
  if (!zeroBit && !minusHalf_) {
    minusHalf_ = x_.neg(half);
  }
  const XId u = zeroBit ? half : *minusHalf_;
  return std::optional(Poly{Mono{.coef = number(1),
                                 .forms = {ReadForm{.c0 = c0->second,
                                                    .u = u,
                                                    .doubling = doubling,
                                                    .n = n,
                                                    .start = pos.start,
                                                    .step = pos.step,
                                                    .modulus = pos.modulus}},
                                 .extent = std::nullopt}});
}

// start + step·k, or that modulo a closed size M: the same position with start + M for a start below 0 that is
// decided at least −M, so that (k − 1) mod L is read as (k + L − 1) mod L.
auto Reader::position(ExprId p, const normalize::Env &env) -> mlir::FailureOr<std::optional<Position>> {
  using Out = std::optional<Position>;
  const math::Formula &node = math::node(formulas(), p);
  std::optional<PolyId> modulus;
  ExprId inner = p;
  if (node.op == FormulaOp::mod && node.args.size() == 2) {
    if (!closed(node.args[1])) {
      return Out();
    }
    modulus = cx_.queries.canonicalIn(comp_, env, node.args[1]);
    if (!modulus) {
      return mlir::failure();
    }
    inner = node.args[0];
  }
  std::optional<std::vector<math::Axis>> axes = cx_.queries.reads(comp_, env, inner);
  std::optional<PolyId> poly = cx_.queries.canonicalIn(comp_, env, inner);
  if (!axes || !poly) {
    return mlir::failure();
  }
  Position out{.start = *poly, .step = ctx_.constant(math::Rational(0)), .modulus = modulus};
  if (!axes->empty()) {
    if (!probe_ || axes->size() != 1 || axes->front().name != ctx_.data(*probe_).name || !axes->front().path.empty()) {
      return Out();
    }
    std::optional<std::optional<Linear>> line = cx_.queries.answered(linear(ctx_, *poly, *probe_));
    if (!line) {
      return mlir::failure();
    }
    if (!line->has_value()) {
      return Out();
    }
    out.start = (**line).b;
    out.step = (**line).a;
  }
  if (modulus) {
    std::optional<PolyId> lifted = cx_.queries.answered(ctx_.add(out.start, *modulus));
    if (!lifted) {
      return mlir::failure();
    }
    mlir::FailureOr<bool> low = cx_.queries.decidedNonnegative(comp_, env, out.start);
    mlir::FailureOr<bool> raised = cx_.queries.decidedNonnegative(comp_, env, *lifted);
    if (mlir::failed(low) || mlir::failed(raised)) {
      return mlir::failure();
    }
    if (!*low && *raised) {
      out.start = *lifted;
    }
  }
  return Out(out);
}

// bit p of x (as a value 0 or 1), or its complement
Read Reader::bitForm(ExprId p, const normalize::Env &env, bool one) {
  MARBLE_CHECK(pos, position(p, env));
  if (!pos->has_value()) {
    return decline();
  }
  return ofForm(**pos, ctx_.constant(math::Rational(1)), false, !one);
}

// (x div 2^a) mod 2^n, (x >> a) mod 2^n, or x mod 2^n (shiftOf): the value of n bits from a, whose bit b has weight 2^b
Read Reader::window(ExprId e, const normalize::Env &env) {
  const math::Formulas &fs = formulas();
  const math::Formula &top = math::node(fs, e);
  const auto power = [&](ExprId q) -> std::optional<ExprId> { // 2^t: t
    const math::Formula &f = math::node(fs, q);
    if (f.op != FormulaOp::pow || f.args.size() != 2) {
      return std::nullopt;
    }
    const math::Formula &base = math::node(fs, f.args[0]);
    return base.op == FormulaOp::integer && base.number == math::Rational(2) ? std::optional(f.args[1]) : std::nullopt;
  };
  const std::optional<ExprId> width = power(top.args[1]);
  if (!width || !closed(*width)) {
    return decline();
  }
  mlir::FailureOr<std::optional<ExprId>> start = shiftOf(cx_, top.args[0], variable_); // the bits' start
  MARBLE_CHECK_OK(start);
  if (!start->has_value()) {
    return decline();
  }
  std::optional<PolyId> n = cx_.queries.canonicalIn(comp_, env, *width);
  if (!n) {
    return mlir::failure();
  }
  MARBLE_CHECK(at, position(**start, env));
  if (!at->has_value() || (**at).modulus) {
    return decline();
  }
  return ofForm(**at, *n, true, false);
}

// Σ_{b<n} bit(x, p + b) or Σ_{b<n} 2^b·bit(x, p + b): a window, p free of the bound variable (the family index may
// be in it)
Read Reader::windowSum(const math::Formula &sum, const normalize::Env &env) {
  const math::Formulas &fs = formulas();
  const auto isBound = [&](ExprId e) {
    const math::Formula &f = math::node(fs, e);
    return f.op == FormulaOp::variable && f.bound == 1 && f.path.empty();
  };
  ExprId body = sum.args.front();
  bool doubling = false;
  const math::Formula &top = math::node(fs, body);
  if (top.op == FormulaOp::mul && top.args.size() == 2) {
    for (std::size_t k = 0; k < 2; ++k) {
      const math::Formula &weight = math::node(fs, top.args[k]);
      if (weight.op == FormulaOp::pow && weight.args.size() == 2 && isBound(weight.args[1]) &&
          math::node(fs, weight.args[0]).op == FormulaOp::integer &&
          math::node(fs, weight.args[0]).number == math::Rational(2)) {
        doubling = true;
        body = top.args[1 - k];
        break;
      }
    }
  }
  MARBLE_CHECK(found, bitOf(cx_, body, variable_));
  if (!found->has_value()) {
    return decline();
  }
  const ExprId at = **found;
  // the position is rest + the bound variable
  const math::Formula &p = math::node(fs, at);
  std::vector<ExprId> rest;
  std::size_t bounds = 0;
  for (const ExprId term : p.op == FormulaOp::add ? p.args : std::vector<ExprId>{at}) {
    if (isBound(term)) {
      ++bounds;
    } else {
      rest.push_back(term);
    }
  }
  if (bounds != 1) {
    return decline();
  }
  std::optional<ExprId> start = cx_.build.sum(rest);
  if (!start || math::free_bound(fs, *start) != 0) {
    return decline();
  }
  std::optional<PolyId> n = cx_.queries.canonicalIn(comp_, env, sum.shape.front());
  mlir::FailureOr<std::optional<Position>> pos = position(*start, env);
  if (!n || mlir::failed(pos)) {
    return mlir::failure();
  }
  if (!pos->has_value() || (**pos).modulus) {
    return decline();
  }
  return ofForm(**pos, *n, doubling, false);
}

} // namespace marble::construct
