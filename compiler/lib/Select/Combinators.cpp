#include "Combinators.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <array>
#include <limits>

#include "Construct/Coupled.h"
#include "Construct/Prepare.h"
#include "Construct/Registers.h"
#include "Construct/StepList.h"
#include "Construct/Uniform.h"
#include "marble/math/Canonical.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace marble::select {

ShapeType concat(ShapeType a, ShapeType b) {
  std::vector<math::ExprId> sizes(a.getSizes().begin(), a.getSizes().end());
  sizes.insert(sizes.end(), b.getSizes().begin(), b.getSizes().end());
  return ShapeType::get(a.getContext(), sizes);
}
namespace {

// A node of `op` with no parts yet, its own gates none so far, and `own` what its own gates' counts will claim (a
// combinator's gates are counted as written unless it says otherwise; inherit joins its parts' claims to it).
std::shared_ptr<Realization> node(Combine &c, Op op, saturate::ClassId cls, MatrixType type, CountClaim own) {
  auto out = std::make_shared<Realization>(std::move(own));
  out->op = op;
  out->cls = cls;
  out->type = type;
  const math::XId zero = c.exact.number(math::Rational(0));
  out->own = Inventory{.width = zero, .ancillas = zero, .temporaries = zero};
  out->widthPlus = zero;
  out->register_ = zero;
  out->rightGiven = zero;
  out->leftGiven = zero;
  out->times = c.exact.number(math::Rational(1));
  return out;
}

// Passes the parts' properties up to their parent: it is efficient only if every part is, its counts claim what its
// own gates' and its parts' claim together (CountClaim::jointly: exact only where every one is), and it holds a
// fallback where a part does (the leaves are collected when reported, fallbacksOf). `work` counts the parts read.
void inherit(Realization &out, llvm::ArrayRef<RealizationRef> parts, std::uint64_t *work = nullptr) {
  // Ordinary binary joins fit their own claim and both operands inline.
  llvm::SmallVector<CountClaim, 3> claims{out.countClaim};
  for (const RealizationRef &p : parts) {
    if (work != nullptr) {
      ++*work;
    }
    out.efficient = out.efficient && p->efficient;
    out.holdsFallback = out.holdsFallback || p->holdsFallback;
    claims.push_back(p->countClaim);
    out.parts.push_back(p);
  }
  out.countClaim = CountClaim::jointly(std::span(claims));
}

// `base` extended by the node's own registers: ancillas side by side, the larger temporaries' peak, and the data
// register widened by `widthPlus` (its own gates come after base's: WholeInventory.cpp).
RegisterExpressions withOwn(math::ExactExprs &x, const Realization &p, const RegisterExpressions &base) {
  RegisterExpressions out = sequenced(x, base, registersOf(p.own));
  out.width = x.add(base.width, p.widthPlus);
  return out;
}

} // namespace

// No swaps where every part is square by form (row width equals column width), since each part's output then lies
// where the rows go. At numeric widths a ⊗'s swaps are counted exactly (kronSwaps); otherwise one swap per row qubit
// is counted, an upper bound.
void moved(Combine &c, Realization &out, llvm::ArrayRef<RealizationRef> parts) {
  math::ExactExprs &x = c.exact;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> widths;
  bool square = true;
  bool numbers = true;
  for (const RealizationRef &p : parts) {
    const std::optional<math::XId> wi = c.widthOf(p->type.getCols());
    const std::optional<math::XId> wo = c.widthOf(p->type.getRows());
    if (wi.has_value() && wo.has_value() && *wi == *wo) {
      continue;
    }
    square = false;
    const std::optional<math::Rational> ci = wi.has_value() ? x.rational(*wi) : std::nullopt;
    const std::optional<math::Rational> ro = wo.has_value() ? x.rational(*wo) : std::nullopt;
    numbers = numbers && ci.has_value() && ro.has_value();
  }
  if (square) {
    return;
  }
  if (numbers && out.op == Op::kron) {
    constexpr std::uint64_t kMostWidth = std::numeric_limits<unsigned>::max();
    std::uint64_t colsTotal = 0;
    std::uint64_t rowsTotal = 0;
    for (const RealizationRef &p : parts) {
      const std::optional<math::XId> wi = c.widthOf(p->type.getCols());
      const std::optional<math::XId> wo = c.widthOf(p->type.getRows());
      const std::optional<math::Rational> ci = wi.has_value() ? x.rational(*wi) : std::nullopt;
      const std::optional<math::Rational> ro = wo.has_value() ? x.rational(*wo) : std::nullopt;
      // a register's width as a circuit allocates it (unsigned), and the widths together too, so that kronSwaps'
      // lists and its count of swaps (at most their sum) stay within 64 bits
      const std::optional<std::uint64_t> colsWidth = ci ? ci->numerator().as_natural_at_most(kMostWidth) : std::nullopt;
      const std::optional<std::uint64_t> rowsWidth = ro ? ro->numerator().as_natural_at_most(kMostWidth) : std::nullopt;
      if (!colsWidth || !rowsWidth || *colsWidth > kMostWidth - colsTotal || *rowsWidth > kMostWidth - rowsTotal) {
        numbers = false;
        break;
      }
      colsTotal += *colsWidth;
      rowsTotal += *rowsWidth;
      widths.emplace_back(*colsWidth, *rowsWidth);
    }
  }
  if (numbers && out.op == Op::kron) {
    std::uint64_t work = 0;
    const std::uint64_t swaps = kronSwaps(widths, work);
    if (swaps > 0) {
      out.own.groups.push_back(
          GateGroup{.kind = GateKind::swap, .count = x.number(math::Rational(static_cast<std::int64_t>(swaps)))});
    }
    return;
  }
  const std::optional<math::XId> rows = c.widthOf(out.type.getRows());
  out.own.groups.push_back(
      GateGroup{.kind = GateKind::swap, .count = rows.has_value() ? *rows : x.number(math::Rational(0))});
  out.countClaim = CountBound{}; // one swap a row qubit: at most the circuit's
}

mlir::FailureOr<math::XId> widthOf(math::ExactExprs &x, normalize::Queries &queries, ShapeType shape) {
  const std::optional<std::vector<math::PolyId>> extents = queries.extents(shape);
  if (!extents) {
    return mlir::failure();
  }
  std::vector<math::XId> widths;
  for (const math::PolyId e : *extents) {
    widths.push_back(x.width(x.size(e)));
  }
  return x.add(widths);
}

mlir::FailureOr<math::XId> Combine::widthOf(ShapeType shape, llvm::ArrayRef<ShapeType> parts) {
  // a shape's width as kept, else as `made` makes it, kept unless the meter refused
  const auto kept = [this](ShapeType s, auto made) -> mlir::FailureOr<math::XId> {
    if (const auto found = widths.find(s); found != widths.end()) {
      return found->second;
    }
    MARBLE_CHECK(width, made());
    if (!queries.context().meter_refusal()) {
      widths.try_emplace(s, *width);
    }
    return *width;
  };
  const auto byAxes = [&](ShapeType s) { return kept(s, [&] { return select::widthOf(exact, queries, s); }); };
  if (parts.empty()) {
    return byAxes(shape);
  }
  return kept(shape, [&]() -> mlir::FailureOr<math::XId> {
    std::vector<math::XId> each;
    each.reserve(parts.size());
    for (const ShapeType part : parts) {
      MARBLE_CHECK(one, byAxes(part));
      each.push_back(*one);
    }
    return exact.add(each);
  });
}

mlir::FailureOr<math::XId> valuesOf(math::ExactExprs &x, normalize::Queries &queries, ShapeType shape) {
  const std::optional<std::vector<math::PolyId>> extents = queries.extents(shape);
  if (!extents) {
    return mlir::failure();
  }
  std::vector<math::XId> sizes;
  for (const math::PolyId e : *extents) {
    sizes.push_back(x.size(e));
  }
  return x.mul(sizes);
}

RealizationRef leaf(Combine &c, saturate::ClassId cls, normalize::TermId piece, MatrixType type,
                    construct::Leaf matched, LeafCosts costs) {
  // A fallback's rotations are counted R each (the safe branch), whatever its leaf's own claim.
  const bool bound = matched.fallback || matched.countClaim.boundAtEverySize();
  auto out = node(c, Op::leaf, cls, type, bound ? CountClaim(CountBound{}) : matched.countClaim);
  out->piece = piece;
  out->efficient = true;
  if (costs == LeafCosts::symbolic) {
    const select::GateCost cost = costOf(c.exact, matched.inventory, 0);
    const auto polylog = [&](math::XId e) { return c.exact.growth(e, c.logParams) <= math::Growth::polylog; };
    out->efficient = polylog(cost.t) && polylog(cost.r) && polylog(cost.qubits);
  }
  // A bound's angle-less rotations may be written as Cliffords or T gates, so where the model counts Cliffords they are
  // marked unclassified and counted at the most. Other models skip the mark: it would only keep the groups from merging
  // with equal ones.
  if (bound && c.model.countsCliffords()) {
    matched.inventory = unclassified(std::move(matched.inventory));
  }
  const bool fallback = matched.fallback;
  out->leaf = std::make_unique<const construct::Leaf>(std::move(matched));
  out->holdsFallback = fallback && !out->efficient;
  return out;
}

std::vector<const Realization *> fallbacksOf(const Realization &p, std::uint64_t *visits) {
  std::vector<const Realization *> out;
  llvm::SmallPtrSet<const Realization *, 8> seen;
  llvm::SmallVector<const Realization *> pending{&p};
  while (!pending.empty()) {
    const Realization *node = pending.pop_back_val();
    if (visits != nullptr) {
      ++*visits;
    }
    if (!node->holdsFallback || !seen.insert(node).second) {
      continue; // nothing built by a fallback below, or walked already from another parent
    }
    if (node->parts.empty()) {
      out.push_back(node);
      continue;
    }
    for (const RealizationRef &part : llvm::reverse(node->parts)) {
      pending.push_back(part.get());
    }
  }
  return out;
}

mlir::FailureOr<RealizationRef> matmul(Combine &c, saturate::ClassId cls, MatrixType type, const RealizationRef &left,
                                       const RealizationRef &right) {
  math::ExactExprs &x = c.exact;
  const auto out = node(c, Op::matmul, cls, type, ExactCount{}); // the narrow middle's swaps, as Lower.cpp writes
  const mlir::FailureOr<math::XId> in = c.widthOf(type.getCols());
  const mlir::FailureOr<math::XId> rows = c.widthOf(type.getRows());
  const mlir::FailureOr<math::XId> mid = c.widthOf(right->type.getRows());
  if (mlir::failed(in) || mlir::failed(rows) || mlir::failed(mid)) {
    return mlir::failure();
  }
  // max(0, min(w_in, w_out) − w_mid), min(a, b) = a + b − max(a, b)
  const math::XId narrow = x.max(x.number(math::Rational(0)), x.sub(x.sub(x.add(*in, *rows), x.max(*in, *rows)), *mid));
  if (x.is_zero(narrow) != math::Truth::yes) {
    out->own.groups.push_back(GateGroup{.kind = GateKind::swap, .count = narrow});
    out->own.ancillas = narrow;
  }
  out->rightGiven = x.max(*in, *mid);
  out->leftGiven = x.add(*mid, narrow);
  inherit(*out, {left, right}, &c.fallbackWork);
  return RealizationRef(out);
}

mlir::FailureOr<RealizationRef> kron(Combine &c, saturate::ClassId cls, MatrixType type,
                                     const std::vector<RealizationRef> &parts) {
  const auto out = node(c, Op::kron, cls, type, ExactCount{}); // its swaps, where any, are moved's
  std::vector<math::XId> sides; // each part's max(w(rows), w(cols)): Lower.cpp's kron writes an output past its input
  std::vector<ShapeType> rowShapes;
  std::vector<ShapeType> columnShapes;
  for (const RealizationRef &part : parts) {
    const mlir::FailureOr<math::XId> rows = c.widthOf(part->type.getRows());
    const mlir::FailureOr<math::XId> cols = c.widthOf(part->type.getCols());
    if (mlir::failed(rows) || mlir::failed(cols)) {
      return mlir::failure();
    }
    sides.push_back(c.exact.max(*rows, *cols));
    rowShapes.push_back(part->type.getRows());
    columnShapes.push_back(part->type.getCols());
  }
  // A ⊗'s shapes are its parts' side by side: their widths, its parts' summed (Combine::widthOf), made now for the ⊗ an
  // n-ary product makes next of this one and another factor (SelectionNodes.cpp), which so reads none of its axes.
  if (!c.queries.context().meter_refusal() &&
      (mlir::failed(c.widthOf(type.getRows(), rowShapes)) || mlir::failed(c.widthOf(type.getCols(), columnShapes)))) {
    return mlir::failure();
  }
  out->register_ = c.exact.add(sides);
  inherit(*out, parts, &c.fallbackWork);
  moved(c, *out, parts);
  return RealizationRef(out);
}

RealizationRef withOrdinaryOperands(const Realization &shape, llvm::ArrayRef<RealizationRef> operands) {
  auto made = std::make_shared<Realization>(shape.countClaim);
  made->op = shape.op;
  made->cls = shape.cls;
  made->type = shape.type;
  made->var = shape.var;
  made->shape = shape.shape;
  made->factor = shape.factor;
  made->scalePhaseFollowsBody = shape.scalePhaseFollowsBody;
  made->own = shape.own;
  made->widthPlus = shape.widthPlus;
  made->register_ = shape.register_;
  made->rightGiven = shape.rightGiven;
  made->leftGiven = shape.leftGiven;
  made->times = shape.times;
  inherit(*made, operands);
  return made;
}

math::XId branchAngle(math::ExactExprs &x, math::XId a, math::XId total) {
  return x.mul(x.number(math::Rational(2)), x.acos(x.sqrt(x.quotient(a, total))));
}

bool genericBranch(math::ExactExprs &x, math::XId a, math::XId b, math::XId total) {
  // The ratio α_a/S lies in [0, 1], so its ball stays finite however large the αs themselves are (an α of 8^n at
  // n = 1024 beside a constant one). A special ratio is near where its ball and the ratio's share a point: the ratio
  // may be it (were it, both balls would hold it).
  const std::optional<math::RealBall> q = x.ratio_ball(a, total);
  if (!q || math::Dyadic::lower_end(*q).sign() < 0) {
    return false;
  }
  constexpr long kBits = 128;
  const auto near = [&](const math::RealBall &s) { return q->overlaps(s); };
  const auto ratio = [&](std::int64_t p, std::int64_t d) {
    return math::RealBall::of(*math::Rational::fraction(math::Integer(p), math::Integer(d)), kBits);
  };
  const auto quarterRoot = [&](std::int64_t sign) { // (2 ± √2)/4 = 1/2 ± √2/4
    return math::RealBall::of(*math::Rational::fraction(math::Integer(1), math::Integer(2)),
                              *math::Rational::fraction(math::Integer(sign), math::Integer(4)), math::Integer(2),
                              kBits);
  };
  // Since S = α_a + α_b, the ratio is 0 only where α_a is 0 and 1 only where α_b is 0, so a part decided positive
  // rules out its end even where every enclosure touches it (θ then lies strictly in (0, π)). Positivity is decided
  // only for an end the enclosure touches.
  const auto positive = [&](math::XId v) { return x.less(x.number(math::Rational(0)), v) == math::Truth::yes; };
  // At the midpoint, compare the weights themselves. A shared large part can keep the ratio's
  // enclosure on 1/2 long after exact arithmetic can distinguish the two weights.
  return !(near(ratio(0, 1)) && !positive(a)) && !(near(ratio(1, 1)) && !positive(b)) && !near(quarterRoot(-1)) &&
         !near(quarterRoot(1)) && (!near(ratio(1, 2)) || x.equals(a, b) == math::Truth::no);
}

// An LCU prepares √(α/S)|0⟩ + √(α′/S)|1⟩ on its branch qubit by Ry(θ), θ = 2·arccos(√(α/S)), runs a under ¬b and b
// under b, then unprepares by Ry(−θ). With no θ each rotation counts as an R (Inventory.cpp's rotate).
std::vector<GateGroup> branchRotations(math::ExactExprs &x, std::optional<math::XId> theta, math::XId copies) {
  return {GateGroup{.kind = GateKind::ry, .angle = theta, .count = copies},
          GateGroup{
              .kind = GateKind::ry, .angle = theta.transform([&](math::XId t) { return x.neg(t); }), .count = copies}};
}

RealizationRef lcu(Combine &c, saturate::ClassId cls, MatrixType type, const RealizationRef &a,
                   const RealizationRef &b) {
  // A part whose α is 0 by form encodes the zero matrix (‖X‖ ≤ α), so the sum is just the other part and no branch is
  // paid for.
  if (c.exact.is_zero(alphaOf(c.exact, *b)) == math::Truth::yes) {
    return a;
  }
  if (c.exact.is_zero(alphaOf(c.exact, *a)) == math::Truth::yes) {
    return b;
  }
  return lcuWithBothOperands(c, cls, type, a, b);
}

RealizationRef lcuWithBothOperands(Combine &c, saturate::ClassId cls, MatrixType type, const RealizationRef &a,
                                   const RealizationRef &b) {
  auto out = node(c, Op::add, cls, type, ExactCount{}); // the branch qubit and its two rotations
  out->own.ancillas = c.exact.number(math::Rational(1));
  inherit(*out, {a, b}, &c.fallbackWork);
  return out;
}

mlir::FailureOr<RealizationRef> coupled(Combine &c, construct::MatchContext &match, saturate::ClassId cls,
                                        MatrixType type, std::shared_ptr<const construct::Coupling> plan,
                                        const RealizationRef &rest) {
  math::ExactExprs &x = c.exact;
  const auto out = node(c, Op::coupled, cls, type, ExactCount{}); // its steps count its frames and core
  out->coupling = std::move(plan);
  inherit(*out, {rest}, &c.fallbackWork);
  MARBLE_CHECK(made, construct::nodeSteps(match, type, *out->coupling, alphaOf(x, *rest)));
  if (x.is_zero(x.sub(made->alpha, alphaOf(x, *out))) != math::Truth::yes)
    return match.reportInternalError("coupled", "The header's subnormalization is not the node's");
  MARBLE_CHECK(priced, construct::steps::price(*made->steps, x, c.queries, construct::steps::PriceMode::node));
  out->steps = std::move(made->steps);
  out->own = std::move(priced->inventory); // its steps count its frames and core, each top-level step a stretch
  return RealizationRef(out);
}

mlir::FailureOr<RealizationRef> family(Combine &c, saturate::ClassId cls, MatrixType type, bool sum,
                                       const std::string &var, ShapeType shape, const RealizationRef &body,
                                       std::shared_ptr<const construct::StatePlan> plan) {
  math::ExactExprs &x = c.exact;
  // ⊕'s padding and a uniform Σ's prepare are counted as written; a weighted Σ's state as its plan counts it, each
  // rotation of a geometric one an R (Prepare.h's ratio): a bound
  const bool geometric = sum && plan && plan->ratio;
  const auto out = node(c, sum ? Op::sum : Op::dsum, cls, type, geometric ? CountClaim(CountBound{}) : ExactCount{});
  out->var = var;
  out->shape = shape;
  const std::optional<math::XId> width = c.widthOf(shape);
  const std::optional<math::XId> values = valuesOf(x, c.queries, shape);
  if (!width || !values) {
    return mlir::failure();
  }
  if (!sum) { // ⊕: the index is the first component of the data register, its padding flagged
    out->widthPlus = *width;
    MARBLE_CHECK_OK(construct::paddingLemma(x, c.queries, shape, out->own));
  } else if (plan) { // Σ with a weight: S = Σ|w| over the plan's state, a geometric one's rotations counted R each
    out->times = plan->total;
    out->own.groups = plan->own.groups;
    out->own.ancillas = plan->own.ancillas; // the family's register
    out->own.temporaries = plan->own.temporaries;
    out->prepare = std::move(plan);
  } else { // Σ: the uniform prepare over σ on the family's register, and its inverse (U_m)
    out->times = *values;
    const std::optional<std::vector<math::PolyId>> extents = c.queries.extents(shape);
    if (!extents) {
      return mlir::failure();
    }
    for (const math::PolyId e : *extents) { // U_m and its inverse on each component
      const std::vector<GateGroup> groups = construct::uniformGroups(x, x.size(e), x.number(math::Rational(2)));
      out->own.groups.insert(out->own.groups.end(), groups.begin(), groups.end());
    }
    out->own.ancillas = *width;
  }
  inherit(*out, {body}, &c.fallbackWork);
  if (!sum) {
    moved(c, *out, {body});
  }
  return RealizationRef(out);
}

mlir::FailureOr<RealizationRef> scale(Combine &c, saturate::ClassId cls, MatrixType type, math::ExprId factor,
                                      const RealizationRef &body, bool phaseFollowsBody) {
  math::ExactExprs &x = c.exact;
  const auto out = node(c, Op::scale, cls, type, ExactCount{}); // its phase, where counted, written exactly
  out->factor = factor;
  out->scalePhaseFollowsBody = phaseFollowsBody;
  const construct::ScaleFactor read = construct::readScaleFactor(x, factor);
  out->times = x.abs(read.value);
  // The factor's phase is a global phase: free alone, but a phase on the control under a branch. It is counted unless
  // it is 0 by form, and lowering writes it exactly where it is counted (Lower.cpp): both read readScaleFactor.
  if (read.phase) {
    out->own.groups.push_back(
        GateGroup{.kind = GateKind::gphase, .angle = read.phase, .count = x.number(math::Rational(1))});
  }
  inherit(*out, {body}, &c.fallbackWork);
  return RealizationRef(out);
}

namespace {

// alphaOf's step on the shared frames: a product's realization nests one level per factor.
Traversal<math::XId> alphaStep(math::ExactExprs &x, const Realization &p) {
  if (p.alpha.has_value()) {
    co_return *p.alpha;
  }
  std::vector<math::XId> parts;
  parts.reserve(p.parts.size());
  for (const RealizationRef &q : p.parts) {
    parts.push_back(q->alpha.has_value() ? *q->alpha : co_await visit(alphaStep, x, *q)); // made before: read
  }
  switch (p.op) {
  case Op::leaf:
    p.alpha = p.leaf->alpha;
    break;
  case Op::matmul:
  case Op::kron: // a binary join's two parts, one of them often of α 1
    p.alpha = parts.size() == 2 ? construct::multiplyUnlessOne(x, parts[0], parts[1]) : x.mul(parts);
    break;
  case Op::add:
    p.alpha = x.add(parts);
    break;
  case Op::sum:
    p.alpha = construct::multiplyUnlessOne(x, p.times, parts.front());
    break;
  case Op::scale:
    p.alpha = x.mul_open(p.times, parts.front());
    break;
  case Op::dsum:
    p.alpha = parts.front();
    break;
  case Op::blocks:
    p.alpha = p.blocks.alpha;
    break;
  case Op::coupled:
    p.alpha = x.max(p.coupling->core.alpha, parts.front());
    break;
  }
  const math::XId alpha = *p.alpha;
  if (alpha == math::XId{} || x.context().meter_refused()) {
    p.alpha.reset();
  }
  co_return alpha;
}

} // namespace

math::XId alphaOf(math::ExactExprs &x, const Realization &p) {
  return p.alpha.has_value() ? *p.alpha : Traversal<math::XId>::run(visit(alphaStep, x, p));
}

math::XId angleOf(math::ExactExprs &x, const Realization &p) {
  if (!p.angle.has_value()) {
    const math::XId a = alphaOf(x, *p.parts[0]);
    const math::XId angle = branchAngle(x, a, alphaOf(x, p));
    if (angle != math::XId{} && !x.context().meter_refused()) {
      p.angle = angle;
    }
    return angle;
  }
  return *p.angle;
}

// The controls a part runs under: one more under an LCU's branch, a blocks term, or a coupling's rest.
unsigned partControls(Op operation, unsigned extra) {
  return operation == Op::add || operation == Op::blocks || operation == Op::coupled ? extra + 1 : extra;
}

unsigned Realization::branchesOf(std::size_t part, unsigned branches) const {
  return partBranches(op, type, part, branches);
}

unsigned partBranches(Op operation, MatrixType type, std::size_t part, unsigned branches) {
  switch (operation) {
  case Op::add:
    return type.getRows() == type.getCols() ? branches + 1 : 0;
  case Op::matmul:
    return part == 1 ? branches : 0; // the right factor's circuit runs first, on the product's input
  case Op::blocks:
  case Op::coupled: // the part runs under the flag
    return 0;
  case Op::leaf:
  case Op::kron:
  case Op::scale:
  case Op::sum:
  case Op::dsum:
    return branches;
  }
  return 0;
}

math::XId sharedPast(math::ExactExprs &x, const Realization &p) {
  const math::XId zero = x.number(math::Rational(0));
  const auto width = [&](const QubitSpan &span) { return span.width == math::XId{} ? zero : span.width; };
  std::vector<math::XId> past{zero};
  for (const PartUse &use : partUses(p.blocks.steps)) { // a part is given the larger of its input and its output
    const CircuitStep &step = *use.step;
    const math::XId given = x.max(width(step.first), x.add(width(step.second), width(step.third)));
    past.push_back(x.max(zero, x.sub(registersOf(x, *p.parts[step.part]).width, given)));
  }
  return x.add(past);
}

namespace {

// registersOf's step on the shared frames: p's registers from its parts' (each asked as a child where not made yet)
// and its own, by the rules each combinator's circuit follows (Lower.cpp).
Traversal<const RegisterExpressions *> registersStep(math::ExactExprs &x, const Realization &p) {
  if (p.registers.has_value()) {
    co_return &*p.registers;
  }
  static const RegisterExpressions unavailable;
  if (x.context().meter_refused()) {
    co_return &unavailable;
  }
  const auto part = [&](std::size_t k) { return visit(registersStep, x, *p.parts[k]); }; // a child, read if made
  RegisterExpressions out;
  switch (p.op) {
  case Op::leaf:
    out = registersOf(p.leaf->inventory);
    break;
  case Op::matmul: { // the right factor's circuit first, on the product's input
    const RegisterExpressions left = *co_await part(0);
    const RegisterExpressions right = *co_await part(1);
    out = withOwn(x, p, sequenced(x, right, left));
    // R's registers beyond what it is given hold what it postselects while L runs, so they are ancillas; L's beyond
    // its middle and narrow rows are clean qubits, so they widen the data register past R's (Lower.cpp's matmul)
    const math::XId zero = x.number(math::Rational(0));
    out.ancillas = x.add(out.ancillas, x.max(zero, x.sub(right.width, p.rightGiven)));
    out.width = x.add(p.rightGiven, x.max(zero, x.sub(left.width, p.leftGiven)));
    break;
  }
  case Op::kron: {
    RegisterExpressions all = *co_await part(0);
    for (std::size_t k = 1; k < p.parts.size(); ++k) { // side by side
      const RegisterExpressions next = *co_await part(k);
      RegisterExpressions both = sequenced(x, all, next);
      both.width = x.add(all.width, next.width);
      all = both;
    }
    // the parts' registers side by side; any excess over the product's is fresh qubits ending in |0⟩: ancillas
    all.ancillas = x.add(all.ancillas, x.sub(all.width, p.register_));
    all.width = p.register_;
    out = withOwn(x, p, all);
    break;
  }
  case Op::add: {
    const RegisterExpressions first = *co_await part(0);
    out = withOwn(x, p, sequenced(x, first, *co_await part(1)));
    break;
  }
  case Op::sum:
  case Op::dsum:
  case Op::scale:
  case Op::coupled:
    out = withOwn(x, p, *co_await part(0));
    break;
  case Op::blocks: { // the controlLadder's temporaries beside the term's
    RegisterExpressions all = *co_await part(0);
    for (std::size_t k = 1; k < p.parts.size(); ++k) {
      all = sequenced(x, all, *co_await part(k));
    }
    const math::XId controlLadder = x.number(math::Rational(p.blocks.termWidth - 1));
    if (p.blocks.shared) { // the data register is the slots', beside which a part runs with the flag alone live
      // each part runs on its own slots with no shared pool (the parts are not exclusive: Lower/LowerSteps.cpp), so its
      // registers beyond them are fresh qubits it keeps: ancillas
      all.ancillas = x.add(all.ancillas, sharedPast(x, p));
      all.width = p.register_;
      all.temporaries = x.max(x.add(controlLadder, p.blocks.carries), all.temporaries);
    } else {
      all.temporaries = x.add(controlLadder, x.max(all.temporaries, p.blocks.carries));
    }
    out = withOwn(x, p, all);
    break;
  }
  }
  // A cut can leave registers with missing expressions. A later price must build them again with its own work.
  if (x.context().meter_refused()) {
    co_return &unavailable;
  }
  p.registers = out;
  co_return &*p.registers;
}

} // namespace

const RegisterExpressions &registersOf(math::ExactExprs &x, const Realization &p) {
  return p.registers.has_value() ? *p.registers
                                 : *Traversal<const RegisterExpressions *>::run(visit(registersStep, x, p));
}

namespace {

// The peak of p's live temporaries under `extra` more controls: a leaf's own; else the largest of its own gates' (an
// LCU's branch rotations among them) and its parts', each under the controls it adds (one more under an LCU's branch).
Traversal<math::XId> peakStep(math::ExactExprs &x, const Realization &p, unsigned extra, unsigned branches) {
  if (const auto found = p.peaks.find({extra, branches}); found != p.peaks.end()) {
    co_return found->second;
  }
  math::XId out = x.number(math::Rational(0));
  if (p.op == Op::leaf) {
    out = select::peakOf(x, p.leaf->inventory, extra, branches);
  } else {
    Inventory own = intolerant(p.own);
    if (p.op == Op::add) {
      const std::vector<GateGroup> rotations = branchRotations(x, angleOf(x, p), branchCopies(x, p, extra, branches));
      own.groups.insert(own.groups.end(), rotations.begin(), rotations.end());
    }
    std::vector<math::XId> parts;
    parts.reserve(p.parts.size() + 1);
    for (std::size_t i = 0; i < p.parts.size(); ++i) {
      const unsigned under = p.op == Op::add || p.op == Op::coupled ? extra + 1 : extra;
      const auto known = p.parts[i]->peaks.find({under, p.branchesOf(i, branches)}); // made before: read
      parts.push_back(known != p.parts[i]->peaks.end()
                          ? known->second
                          : co_await visit(peakStep, x, *p.parts[i], under, p.branchesOf(i, branches)));
    }
    parts.push_back(select::peakOf(x, own, extra));
    // For blocks, a term or a level adder runs under [T = k] with the term register's control ladder live beside it,
    // and each AND has its own ladder under the controls in force; the peak of the node's whole inventory bounds this.
    out = p.op == Op::blocks ? select::peakOf(x, inventoryOf(x, p), extra) : x.max(parts);
  }
  if (out != math::XId{} && !x.context().meter_refused() && p.peaks.emplace(std::pair(extra, branches), out).second &&
      p.storageCharged) {
    x.context().keep_storage(kCacheEntryWords<math::XId>);
  }
  co_return out;
}

math::XId peakOf(math::ExactExprs &x, const Realization &p, unsigned extra, unsigned branches) {
  if (const auto found = p.peaks.find({extra, branches}); found != p.peaks.end()) {
    return found->second; // made before: no walk
  }
  return Traversal<math::XId>::run(visit(peakStep, x, p, extra, branches));
}

} // namespace

namespace {

// p's gate costs under `extra` more controls, `branches` of them from square sums, composed exactly as
// Selector::tallyAt composes their values (same parts, controls and branches; peakOf does likewise for the peak).
// `of` costs one inventory (a leaf's, or the node's own gates with an LCU's branch rotations), `total` adds the parts'
// costs, and `memo` keeps each result on its realization.
// A scalar circuit with no gates leaves its fresh registers at zero and encodes 1. When both branches do
// that, the preparation and its inverse surround an identity and can be omitted.
math::XId nonemptyData(math::ExactExprs &x, const Realization &p) {
  const auto width = registersOf(x, p).width;
  return width == math::XId{} ? x.number(math::Rational(1)) : x.positive_on_domain(width);
}

math::XId needsBranchRotations(math::ExactExprs &x, math::XId data, math::XId left, math::XId right) {
  return x.max(data, x.positive(x.add(left, right)));
}

template <class Cost, class Memo, class Of, class Total>
Traversal<Cost> composedStep(math::ExactExprs &x, const Realization &p, unsigned extra, unsigned branches,
                             const Memo &memo, const Of &of, const Total &total) {
  if (const auto found = memo(p).find({extra, branches}); found != memo(p).end()) {
    co_return found->second;
  }
  Cost out;
  if (p.op == Op::leaf) {
    out = of(p.leaf->inventory, extra, branches);
  } else {
    std::vector<Cost> parts;
    parts.reserve(p.parts.size() + 1);
    const unsigned under = // one more control under a branch, a term, or a coupling's rest
        p.op == Op::add || p.op == Op::blocks || p.op == Op::coupled ? extra + 1 : extra;
    for (std::size_t i = 0; i < p.parts.size(); ++i) {
      const auto known = memo(*p.parts[i]).find({under, p.branchesOf(i, branches)}); // made before: read
      parts.push_back(known != memo(*p.parts[i]).end()
                          ? known->second
                          : co_await visit(composedStep<Cost, Memo, Of, Total>, x, *p.parts[i], under,
                                           p.branchesOf(i, branches), memo, of, total));
    }
    Inventory own = intolerant(p.own);
    if (p.op == Op::add) { // the branch qubit's Ry(θ) and Ry(−θ)
      const auto copies = [&] {
        if constexpr (std::same_as<Cost, GateCost>) {
          const auto data = nonemptyData(x, p);
          return data == x.number(math::Rational(1)) ? data
                                                     : needsBranchRotations(x, data, parts[0].gates, parts[1].gates);
        } else {
          return branchCopies(x, p, extra, branches);
        }
      }();
      const std::vector<GateGroup> rotations = branchRotations(x, angleOf(x, p), copies);
      own.groups.insert(own.groups.end(), rotations.begin(), rotations.end());
    }
    parts.push_back(of(own, extra, 0));
    out = total(parts);
  }
  if (!x.context().meter_refused() && memo(p).emplace(std::pair(extra, branches), out).second && p.storageCharged) {
    x.context().keep_storage(kCacheEntryWords<Cost>);
  }
  co_return out;
}

template <class Cost, class Memo, class Of, class Total>
Cost composed(math::ExactExprs &x, const Realization &p, unsigned extra, unsigned branches, const Memo &memo,
              const Of &of, const Total &total) {
  if (const auto found = memo(p).find({extra, branches}); found != memo(p).end()) {
    return found->second; // made before: no walk
  }
  return Traversal<Cost>::run(visit(composedStep<Cost, Memo, Of, Total>, x, p, extra, branches, memo, of, total));
}

GateCost gatesOf(math::ExactExprs &x, const Realization &p, unsigned extra, unsigned branches) {
  return composed<GateCost>(
      x, p, extra, branches, [](const Realization &q) -> auto & { return q.costs; },
      [&](const Inventory &inventory, unsigned extra, unsigned branches) {
        return select::gatesOf(x, inventory, extra, branches);
      },
      [&](const std::vector<GateCost> &parts) {
        const auto field = [&](math::XId GateCost::*of) {
          std::vector<math::XId> each;
          each.reserve(parts.size());
          for (const GateCost &g : parts) {
            each.push_back(g.*of);
          }
          return x.add(each);
        };
        llvm::SmallVector<math::XId, 0> conditional;
        for (const GateCost &part : parts) {
          if (part.conditionalAncillas) {
            conditional.push_back(*part.conditionalAncillas);
          }
        }
        return GateCost{.t = field(&GateCost::t),
                        .r = field(&GateCost::r),
                        .ands = field(&GateCost::ands),
                        .qubits = x.number(math::Rational(0)),
                        .gates = field(&GateCost::gates),
                        .conditionalAncillas = conditional.empty() ? std::nullopt : std::optional(x.add(conditional))};
      });
}

} // namespace

math::XId branchCopies(math::ExactExprs &x, const Realization &p, unsigned extra, unsigned branches) {
  const auto data = nonemptyData(x, p);
  if (data == x.number(math::Rational(1))) {
    return data;
  }
  const auto left = gatesOf(x, *p.parts[0], extra + 1, p.branchesOf(0, branches)).gates;
  const auto right = gatesOf(x, *p.parts[1], extra + 1, p.branchesOf(1, branches)).gates;
  return needsBranchRotations(x, data, left, right);
}

GateCost costOf(math::ExactExprs &x, const Realization &p) {
  auto out = gatesOf(x, p, 0, 0);
  const RegisterExpressions &held = registersOf(x, p);
  out.qubits = x.add(std::vector<math::XId>{held.width, held.ancillas, peakOf(x, p, 0, 0)});
  if (out.conditionalAncillas) {
    out.qubits = x.add(out.qubits, *out.conditionalAncillas);
  }
  return out;
}

math::XId cliffordsOf(math::ExactExprs &x, const Realization &p) {
  return composed<math::XId>(
      x, p, 0, 0, [](const Realization &q) -> auto & { return q.cliffords; },
      [&](const Inventory &inventory, unsigned extra, unsigned branches) {
        return select::cliffordsOf(x, inventory, extra, branches);
      },
      [&](const std::vector<math::XId> &parts) { return x.add(parts); });
}

} // namespace marble::select
