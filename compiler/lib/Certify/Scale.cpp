// A value as a product of its parameter factor and the rest (Scale.h).

#include "Certify/Scale.h"

#include "marble/math/TraversalFrame.h"
#include <vector>

namespace marble::certify {

using math::XId;
using math::XOp;

namespace {

// scaled's step on the shared frames: absolute values nested at any depth.
Traversal<Scaled> scaledStep(math::ExactExprs &x, XId e) {
  const XId one = x.number(math::Rational(1));
  if (x.parameter_free(e)) {
    co_return {.scale = one, .rest = e};
  }
  const math::ExactExprs::Node node = x.node(e);
  if (node.op == XOp::mul) {
    std::vector<XId> varying;
    std::vector<XId> fixed;
    for (const XId a : node.args) {
      (x.parameter_free(a) ? fixed : varying).push_back(a);
    }
    co_return {.scale = x.mul(varying), .rest = fixed.empty() ? one : x.mul(fixed)};
  }
  if (node.op == XOp::abs) { // |s·r| = s·|r| for s positive by its form
    const Scaled inner = (co_await marble::visit(scaledStep, x, node.args.front()));
    if (x.positive_form(inner.scale)) {
      co_return {.scale = inner.scale, .rest = x.abs(inner.rest)};
    }
  }
  co_return {.scale = e, .rest = one};
}

} // namespace

Scaled scaled(math::ExactExprs &x, XId e) { return Traversal<Scaled>::run(marble::visit(scaledStep, x, e)); }

math::XId magnitude(math::ExactExprs &x, XId scale) { return x.positive_form(scale) ? scale : x.abs(scale); }

} // namespace marble::certify
