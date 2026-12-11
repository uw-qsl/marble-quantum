// The diagonalization's reading (Diagonalization.h): each product of gates with the signs below them
// (ProductsOfGatesWithEarlierQubitSigns.h; physicists: a Majorana word) a hop γ0(A)·γ1(B) of one lane, an X at A and a
// Y at B, A the sites' tuple (lane, x, y) unshifted and B the same tuple with the sites' digits shifted by a constant
// or by a table at an inner index; the terms (dx, dy, h = −2i·c) enumerated over the inner indices (their extents
// constants), h real at the consts, and the stencil symmetric under d → −d with equal coefficients h (so h is a real
// symmetric matrix on the torus whatever its side).

#include "marble/Support/Check.h"
#include <map>
#include <set>

#include "Construct/Diagonalization.h"

namespace marble::construct {

using math::XId;

namespace {

class Reader {
public:
  explicit Reader(MatchContext &cx) : cx_(cx), x_(cx.exact) {}
  mlir::FailureOr<std::optional<FourierStencil>> read(const WeightedProductsOfGatesWithEarlierQubitSigns &term);

private:
  using Out = std::optional<FourierStencil>;
  // One product's terms over the combinations of its inner indices, appended to the plan with its weight; false where
  // it is no hop.
  [[nodiscard]] mlir::FailureOr<bool> appendTermsIfHop(const WeightedGateProduct &weighted, FourierStencil &plan,
                                                       std::vector<math::PolyId> &tuple);

  MatchContext &cx_;
  math::ExactExprs &x_;
};

mlir::FailureOr<bool> Reader::appendTermsIfHop(const WeightedGateProduct &weighted, FourierStencil &plan,
                                               std::vector<math::PolyId> &tuple) {
  const GateProduct &product = weighted.product;
  if (product.gates.size() != 2 || product.gates[0].gate != XOrY::x || product.gates[1].gate != XOrY::y) {
    return false; // γ0(A)·γ1(B): an X at A, then a Y at B
  }
  const ConsecutiveQubitPosition &xGatePosition = product.gates[0].at;
  const ConsecutiveQubitPosition &yGatePosition = product.gates[1].at;
  const std::size_t digits = xGatePosition.digits.size();
  if ((digits != 2 && digits != 3) || yGatePosition.digits.size() != digits ||
      asIntegerConstant(cx_.queries.context(), xGatePosition.base) != 0 ||
      !(xGatePosition.base == yGatePosition.base)) {
    return false;
  }
  // the tuple: (lane,) x, y as the first product reads it; every product's digits are the same slots in the same order
  std::vector<math::PolyId> extents;
  std::set<std::size_t> slots;
  for (std::size_t k = 0; k < digits; ++k) {
    const auto slot =
        std::ranges::find_if(product.slots, [&](const IndexSlot &s) { return s.id == xGatePosition.digits[k].slot; });
    if (slot == product.slots.end() || xGatePosition.digits[k].shift.kind != ShiftKind::none ||
        yGatePosition.digits[k].slot != xGatePosition.digits[k].slot ||
        !slots.insert(xGatePosition.digits[k].slot).second) {
      return false;
    }
    extents.push_back(slot->extent);
  }
  const std::size_t sites = digits - 2; // the sites' digits are the last two; a lane digit before them
  if (!(extents[sites] == extents[sites + 1])) {
    return false;
  }
  if (digits == 3 &&
      (yGatePosition.digits[0].shift.kind != ShiftKind::none ||
       asIntegerConstant(cx_.queries.context(), extents[0], cx_.searchOutcome, "diagonalization integer").value_or(0) <
           1)) {
    return false; // the lane is a constant number of lanes, never shifted
  }
  if (tuple.empty()) {
    tuple = extents;
    plan.side = extents[sites];
    plan.lanes = digits == 3 ? *asIntegerConstant(cx_.queries.context(), extents[0]) : 1;
  } else if (tuple != extents) {
    return false;
  }
  // the inner indices: constant extents, their combinations the product's terms, within the plan's most
  std::vector<IndexSlot> inner;
  std::ranges::copy_if(product.slots, std::back_inserter(inner),
                       [&](const IndexSlot &s) { return !slots.contains(s.id); });
  const std::optional<std::vector<IndexAssignment>> combinations =
      assignmentsOfIndicesIfWithinLimit(cx_.queries.context(), inner, kMostDiagonalizationTerms - plan.terms.size(),
                                        cx_.searchOutcome, "diagonalization terms");
  if (!combinations) {
    return false;
  }
  const XId h = x_.mul(std::vector<XId>{x_.number(math::Rational(-2)), x_.imag(), product.coef});
  const std::expected<XId, math::Error> at = x_.at(h, cx_.fixed);
  if (!at || !x_.closed(*at) || x_.is_real(*at) != math::Truth::yes) {
    return false; // h is a number only at the compilation's values, and real
  }
  const std::expected<XId, math::Error> real = x_.real_form(*at);
  std::optional<std::size_t> whichWeight;
  if (weighted.weight) {
    whichWeight = plan.weights.size();
    plan.weights.push_back(DiagonalizationWeight{.weight = *weighted.weight, .slots = product.slots});
  }
  for (const IndexAssignment &values : *combinations) {
    const std::optional<std::int64_t> dx = shiftIfKnownAt(cx_.queries.context(), yGatePosition.digits[sites].shift,
                                                          values, cx_.searchOutcome, "diagonalization integer");
    const std::optional<std::int64_t> dy = shiftIfKnownAt(cx_.queries.context(), yGatePosition.digits[sites + 1].shift,
                                                          values, cx_.searchOutcome, "diagonalization integer");
    if (!dx || !dy ||
        !cx_.permits(*dx != INT64_MIN && *dy != INT64_MIN, "diagonalization offset",
                     select::UnfinishedReason::numberLimit)) {
      return false; // the mirror of an offset is its negation: INT64_MIN has none
    }
    plan.terms.push_back(
        DiagonalizationTerm{.dx = *dx, .dy = *dy, .h = real ? *real : *at, .whichWeight = whichWeight});
  }
  return true;
}

mlir::FailureOr<std::optional<FourierStencil>> Reader::read(const WeightedProductsOfGatesWithEarlierQubitSigns &term) {
  FourierStencil plan;
  std::vector<math::PolyId> tuple;
  for (const WeightedGateProduct &weighted : term.products()) {
    MARBLE_CHECK(ok, appendTermsIfHop(weighted, plan, tuple));
    if (!*ok) {
      return Out();
    }
  }
  return Out(std::move(plan));
}

} // namespace

math::Truth stencilIsSymmetric(math::ExactExprs &x, const std::vector<DiagonalizationTerm> &terms) {
  std::vector<bool> used(terms.size(), false);
  for (std::size_t i = 0; i < terms.size(); ++i) {
    if (used[i]) {
      continue;
    }
    bool matched = false;
    bool undecided = false;
    for (std::size_t j = i; j < terms.size() && !matched; ++j) {
      if (used[j] || (j == i && (terms[i].dx != 0 || terms[i].dy != 0))) {
        continue; // a term is its own mirror only at d = 0
      }
      if (terms[j].dx != -terms[i].dx || terms[j].dy != -terms[i].dy)
        continue;
      const math::Truth equal = x.equals(terms[j].h, terms[i].h);
      undecided |= equal == math::Truth::unknown;
      matched = equal == math::Truth::yes;
      if (matched) {
        used[i] = used[j] = true;
      }
    }
    if (!matched)
      return undecided ? math::Truth::unknown : math::Truth::no;
  }
  return math::Truth::yes;
}

mlir::FailureOr<std::optional<FourierStencil>>
readTranslatedHops(MatchContext &cx, const WeightedProductsOfGatesWithEarlierQubitSigns &term) {
  return Reader(cx).read(term);
}

} // namespace marble::construct
