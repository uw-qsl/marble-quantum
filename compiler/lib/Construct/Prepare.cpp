// The state a weighted family prepares: its weight read as a loading class (uniform or geometric on an interval, or a
// small band of fixed values loaded as a table state), with its α, its lemma and its circuit.

#include "Construct/Prepare.h"
#include "marble/Support/Check.h"

#include "Construct/Arithmetic.h"
#include "Construct/Diagonal.h"
#include "Construct/Geometric.h"
#include "Construct/IntervalBounds.h"
#include "Construct/Registers.h"
#include "Construct/Uniform.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/math/ExactEval.h"

namespace marble::construct {
namespace {

using math::ExprId;
using math::XId;

// The plan's gates, ancillas and temporaries: the state tree twice (U_n, or G_n with Ry in place of the Hadamards),
// the adders of lo and of 2^w − lo, and the phase, with the register counted among the ancillas.
select::Inventory lemma(math::ExactExprs &x, std::vector<select::GateGroup> state, XId w, XId lo, XId n,
                        std::optional<XId> phase) {
  const XId zero = x.number(math::Rational(0));
  select::Inventory inventory{.width = zero, .ancillas = w, .temporaries = zero};
  inventory.groups = std::move(state);
  const XId back = x.mul(x.positive(lo), x.sub(x.pow(x.number(math::Rational(2)), w), lo));
  const XId some = x.positive(n); // an empty interval writes no adder
  const XId peak = x.max(adderLemma(x, w, lo, some, inventory), adderLemma(x, w, back, some, inventory));
  phaseLemma(x, phase, inventory);
  inventory.temporaries = peak;
  return inventory;
}

} // namespace

// A band of weights that is no loading class, loaded as a table state. Where the interval and its extent read only
// the consts, so the band has a fixed number of values (at most kMostBandValues), each weight |c|·f(d) is evaluated
// exactly and must be real with a decided sign, or exactly 0: a phase that varies with d is no state here. The state
// is their table state at α = Σ|w|, with an exact lemma: circuit::weightState of |w| both ways where every weight is
// at least 0, else the signed amplitudes' table state forward and the weights' back (StatePlan::amplitudes), which a
// signed band such as the Toeplitz (−1, 2, −1) needs. A band that grows with a parameter is left to the diagonal's
// loader.
mlir::FailureOr<std::optional<StatePlan>> bandPlan(MatchContext &cx, const std::vector<ExprId> &factors,
                                                   const std::string &var, XId lo, XId n, XId scale,
                                                   XId registerWidth) {
  using Out = std::optional<StatePlan>;
  math::ExactExprs &x = cx.exact;
  const std::expected<XId, math::Error> atLo = x.at(lo, cx.fixed);
  const std::expected<XId, math::Error> atN = x.at(n, cx.fixed);
  if (!atLo || !atN || !x.closed(*atLo) || !x.closed(*atN)) {
    return Out();
  }
  const std::optional<math::Rational> first = x.rational(*atLo);
  const std::optional<math::Rational> count = x.rational(*atN);
  const std::optional<std::uint64_t> band =
      count && count->is_integer() ? count->numerator().as_natural_at_most(kMostBandValues) : std::nullopt;
  if (!first || !count || !first->is_integer() || !count->is_integer() || count->sign() <= 0 ||
      !cx.permits(band.has_value(), "weighted band", select::UnfinishedReason::sizeLimit)) {
    return Out();
  }
  const std::uint64_t values = *band;
  math::Denoter denoter(x, cx.fixed);
  const XId zero = x.number(math::Rational(0));
  StatePlan plan;
  plan.lo = lo;
  plan.count = n;
  bool signed_ = false; // some weight below 0
  for (std::uint64_t j = 0; j < values; ++j) {
    math::Denoter::Variables at;
    at[var] = {first->numerator() + math::Integer(static_cast<std::int64_t>(j))};
    std::vector<XId> product{x.abs(scale)};
    for (const ExprId f : factors) {
      const std::expected<XId, math::Error> v = denoter.scalar(f, at);
      if (!v || !x.closed(*v)) {
        return Out();
      }
      product.push_back(*v);
    }
    const XId weight = x.mul(product);
    const bool nought = x.is_zero(weight) == math::Truth::yes;
    const bool above = !nought && x.is_real(weight) == math::Truth::yes && x.less(zero, weight) == math::Truth::yes;
    const bool below =
        !nought && !above && x.is_real(weight) == math::Truth::yes && x.less(weight, zero) == math::Truth::yes;
    if (!nought && !above && !below) {
      return Out(); // a weight with a phase, or no decision of its sign
    }
    const XId size = below ? x.neg(weight) : weight; // |w|
    plan.table.push_back(size);
    plan.amplitudes.push_back(nought ? zero : below ? x.neg(x.sqrt(size)) : x.sqrt(size));
    signed_ = signed_ || below;
  }
  plan.phase = phaseOf(x, x.arg(scale));
  plan.total = x.add(plan.table);
  const unsigned bits = static_cast<unsigned>(math::register_width(math::Integer(static_cast<std::int64_t>(values))));
  select::SearchOutcome::Attempt angles(cx.searchOutcome, x.context(), "weighted band");
  std::expected<circuit::TableAngles, std::string> back = circuit::weightStateAngles(x, bits, plan.table);
  if (!back) {
    angles.notFinished(select::UnfinishedReason::sizeLimit); // the helper only refuses an oversized table
    return Out();
  }
  std::vector<select::GateGroup> groups;
  if (!signed_) {
    plan.amplitudes.clear();
    groups = tableStateGroups(x, *back, x.number(math::Rational(2)));
  } else {
    std::expected<circuit::TableAngles, std::string> forward = circuit::tableStateAngles(x, bits, plan.amplitudes);
    if (!forward) {
      angles.notFinished(select::UnfinishedReason::unresolvedDecision); // bits already fits: a sign is undecided
      return Out();
    }
    groups = tableStateGroups(x, *forward, x.number(math::Rational(1)));
    std::vector<select::GateGroup> undo = tableStateGroups(x, *back, x.number(math::Rational(1)));
    groups.insert(groups.end(), undo.begin(), undo.end());
  }
  angles.finished();
  plan.own = lemma(x, std::move(groups), registerWidth, lo, n, plan.phase);
  return Out(std::move(plan));
}

mlir::FailureOr<std::optional<StatePlan>> loadingClass(MatchContext &cx, const normalize::Env &env, ExprId weight,
                                                       const std::string &var, ShapeType shape) {
  using Out = std::optional<StatePlan>;
  math::ExactExprs &x = cx.exact;
  std::optional<std::vector<math::PolyId>> extents = cx.queries.extents(shape);
  if (!extents) {
    return mlir::failure();
  }
  if (extents->size() != 1) {
    return Out();
  }
  // the weight as the diagonal ⟦w(x)·[x = y]⟧ on the family's shape, whose factors the classes read
  std::optional<normalize::TermId> id = cx.build.diagonal(shape, var, weight);
  if (!id) {
    return mlir::failure();
  }
  const normalize::Term &comp = cx.queries.terms().at(*id);
  std::optional<std::optional<DiagonalWeight>> factors = diagonalOf(cx, comp, env);
  if (!factors) {
    return mlir::failure();
  }
  if (!factors->has_value() || (*factors)->readsFamilies) {
    return Out();
  }
  Bounds bounds;
  const std::vector<ExprId> &constants = (*factors)->constants;
  std::optional<XId> ratio;
  XId carried = x.number(math::Rational(1)); // exp(c) of the geometric factor exp(κ·d + c)
  std::vector<ExprId> others;                // the factors that are no bracket and not the one geometric factor
  std::optional<ExprId> geometric;
  for (const ExprId f : (*factors)->reading) {
    std::optional<bool> bracket = intervalBracket(cx, comp, env, f, bounds);
    if (!bracket) {
      return mlir::failure();
    }
    if (*bracket) {
      continue;
    }
    std::optional<std::optional<Geometric>> r = geometricFactor(cx, comp, env, f, var);
    if (!r) {
      return mlir::failure();
    }
    if (!r->has_value() || ratio) {
      others.push_back(f); // another factor, or two geometric ones: the band's table, if it is one
      continue;
    }
    ratio = (**r).ratio;
    carried = (**r).scale;
    geometric = f;
  }
  if (!others.empty()) {
    if (geometric) {
      others.push_back(*geometric); // the table holds the whole weight
    }
    ratio.reset();
  }
  std::optional<ExprId> c = cx.build.product(constants);
  if (!c) {
    return mlir::failure();
  }
  const XId zero = x.number(math::Rational(0));
  const XId one = x.number(math::Rational(1));
  if (ratio && x.equals(*ratio, one) == math::Truth::yes) {
    ratio.reset(); // 1^d is 1
  }
  if (ratio && x.less(*ratio, one) != math::Truth::yes && x.less(one, *ratio) != math::Truth::yes) {
    return Out(); // r = 1 not decided: neither class
  }
  const XId m = x.size(extents->front());
  const auto [lo, hi] = intervalOf(x, bounds, m);
  const XId n = x.max(zero, x.sub(hi, lo));
  const XId value = x.scalar(*c);
  if (!others.empty()) {
    return bandPlan(cx, others, var, lo, n, value, x.width(m));
  }
  const XId magnitude = x.mul(x.abs(value), carried);
  StatePlan plan;
  plan.lo = lo;
  plan.count = n;
  plan.ratio = ratio;
  plan.phase = phaseOf(x, x.arg(value));
  // S = |c|·n, or |c|·r^lo·(1 − r^n)/(1 − r): closed in n and lo whatever their size
  plan.total = ratio ? x.mul(std::vector<XId>{magnitude, x.pow(*ratio, lo),
                                              x.quotient(x.sub(one, x.pow(*ratio, n)), x.sub(one, *ratio))})
                     : x.mul(magnitude, n);
  plan.own = lemma(x, stateGroups(x, ratio.has_value(), x.max(one, n), x.number(math::Rational(2))), x.width(m), lo, n,
                   plan.phase);
  return Out(std::move(plan));
}

mlir::LogicalResult prepareState(LowerContext &lx, const StatePlan &plan, llvm::ArrayRef<circuit::Qubit> reg,
                                 bool inverse) {
  mlir::FailureOr<math::Integer> n = countAt(lx, plan.count, "a weighted family's interval");
  mlir::FailureOr<math::Integer> lo = countAt(lx, plan.lo, "a weighted family's interval");
  if (mlir::failed(n) || mlir::failed(lo)) {
    return mlir::failure();
  }
  if (n->sign() <= 0) {
    return mlir::success(); // every weight is 0 here: S = 0 makes the family the zero matrix, whatever the circuit
  }
  std::optional<XId> ratio;
  if (plan.ratio) {
    MARBLE_CHECK(r, valueAt(lx, *plan.ratio, "a weighted family's ratio"));
    ratio = *r;
  }
  circuit::CircuitBuilder &b = lx.builder;
  unsigned tableWidth = 0;
  if (!plan.table.empty()) {
    MARBLE_CHECK(width, widthOf(b, *n));
    tableWidth = *width;
  }
  std::string refusal;
  const auto tree = [&](bool undo) {
    if (!plan.table.empty()) { // the band's table state on the low bits, the weights closed numbers
      const auto low = reg.take_front(tableWidth);
      // signed: the amplitudes forward, the weights' roots back (StatePlan::amplitudes)
      std::expected<void, std::string> done = !undo && !plan.amplitudes.empty()
                                                  ? circuit::tableState(b, low, plan.amplitudes)
                                                  : circuit::weightState(b, low, plan.table, undo);
      if (!done) {
        refusal = done.error(); // unreachable: the angles were already computed at the match
      }
    } else if (ratio) {
      circuit::geometric(b, reg, *n, *ratio, undo);
    } else {
      circuit::uniform(b, reg, *n, undo);
    }
  };
  if (!inverse) {
    tree(false);
    if (lo->sign() > 0) {
      circuit::addConstant(b, reg, *lo);
    }
  } else {
    if (lo->sign() > 0) {
      circuit::addConstant(b, reg, math::power2(reg.size()) - *lo);
    }
    tree(true);
  }
  if (!refusal.empty()) {
    return mlir::emitError(lx.queries.terms().here()) << "cannot prepare a weighted family's band: " << refusal;
  }
  return mlir::success();
}

} // namespace marble::construct
