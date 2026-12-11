// The weighted blocks' members and weights (SelectionBlocks.cpp builds the candidates): a term's member by policy (the
// least α, or the least α·cost under the cost model, among the efficient), and the Schur test's weights at the terms'
// α, using each α's rational upper bound where it is not rational itself.

#include "Selection.h"
#include "marble/Support/InternalDiagnostic.h"

#include <algorithm>
#include <utility>

#include "Schur.h"

namespace marble::select {
namespace {

using math::Rational;
using math::XId;

// The significant bits a weight's upper bound keeps: a short rational at least the norm, so that the Schur test's
// arithmetic and the angles its weights give stay small (the bound need only be at least v).
constexpr long kWeightBoundBits = 53;

// A rational at least v > 0: v itself where it folded to one, else the upper end of its certified enclosure rounded up
// to kWeightBoundBits significant bits (a dyadic rational, exactly).
AttemptResult<Rational> upperBound(math::ExactExprs &x, XId v) {
  if (!x.closed(v)) {
    return AttemptResult<Rational>::notApplicable(); // fixed weights cannot read a parameter
  }
  if (std::optional<Rational> q = x.rational(v); q.has_value()) {
    return q->sign() > 0 ? AttemptResult<Rational>::finished(*q) : AttemptResult<Rational>::notApplicable();
  }
  const std::optional<Enclosure> bounds = enclosureOf(x, v);
  if (bounds && bounds->second.sign() <= 0)
    return AttemptResult<Rational>::notApplicable(); // proved outside the strictly positive premise
  const std::optional<Rational> upper =
      bounds && bounds->first.sign() >= 0 && bounds->second.sign() > 0
          ? bounds->second.rounded(kWeightBoundBits, math::Dyadic::Round::up).rational(x.context().budget().number_bits)
          : std::nullopt;
  if (!upper) {
    if (const auto &error = x.context().meter_refusal())
      return AttemptResult<Rational>::notFinished(NotFinished::fromRefusal("block weights", *error));
    return AttemptResult<Rational>::notFinished("block weights", UnfinishedReason::unresolvedNorm);
  }
  return AttemptResult<Rational>::finished(*upper);
}

} // namespace

mlir::FailureOr<RealizationRef> Selector::blockMember(const std::vector<RealizationRef> &set, int policy) {
  if (policy == 0) {
    return best(set, false);
  }
  math::ExactExprs &x = combine_.exact;
  const std::size_t least = targetOrder().front(); // the least size by value, whatever the request's order
  RealizationRef chosen;
  XId chosenCost;
  math::Integer chosenQubits(0);
  for (const RealizationRef &p : set) {
    if (!p->efficient && std::ranges::any_of(set, [](const RealizationRef &q) { return q->efficient; })) {
      continue;
    }
    const std::optional<const Values *> v = values(p);
    if (!v) {
      return mlir::failure();
    }
    if ((*v)->past[least]) {
      continue; // its values past a budget (a fixed block's are the same at every size)
    }
    const XId cost =
        x.mul((*v)->alpha[least],
              x.number(Rational(combine_.model.cost((*v)->t[least], (*v)->r[least], (*v)->cliffords[least]))));
    const bool better = chosen == nullptr || x.less(cost, chosenCost) == math::Truth::yes ||
                        (x.equals(cost, chosenCost) == math::Truth::yes && (*v)->qubits[least] < chosenQubits);
    if (better) {
      chosen = p;
      chosenCost = cost;
      chosenQubits = (*v)->qubits[least];
    }
  }
  return chosen;
}

mlir::FailureOr<std::optional<Weighted>> Selector::weigh(unsigned levels, const std::vector<unsigned> &rows,
                                                         const std::vector<unsigned> &cols,
                                                         const std::vector<XId> &alphas) {
  math::ExactExprs &x = combine_.exact;
  std::vector<Rational> bounds;
  bool bounded = false; // some α is not rational: its bound is above it
  for (const XId a : alphas) {
    std::optional<Rational> u = upperBound(x, a).take(&outcome_);
    if (!u) {
      return std::optional<Weighted>(); // the positive bound is absent; its outcome was retained
    }
    bounded = bounded || !x.rational(a).has_value();
    bounds.push_back(*std::move(u));
  }
  const std::expected<Schur, math::Error> schured =
      schur(match_.queries.context(), levels, rows, cols, bounds, bounded);
  if (!schured.has_value()) {
    outcome_.include(NotFinished::fromRefusal("block weights", schured.error()));
    if (schured.error().code == math::ErrorCode::budget_exceeded && !seeded_.queries->checkCut()) {
      return mlir::emitError(seeded_.terms->here()) << schured.error().message;
    }
    return std::optional<Weighted>();
  }
  if (!schurHolds(levels, rows, cols, bounds, *schured)) {
    return reportInternalError(seeded_.terms->here(), "weighting a block encoding",
                               math::internal_error("The Schur test must hold at its own weights").error(),
                               combine_.model.name(), targets_);
  }
  const XId a = x.number(schured->alpha);
  BlockWeights w{.alpha = a, .leftSquares = {}, .rightSquares = {}};
  for (std::size_t k = 0; k < alphas.size(); ++k) {
    const XId p = x.number(schured->p[rows[k]]);
    const XId q = x.number(schured->q[cols[k]]);
    w.leftSquares.push_back(x.quotient(x.mul(alphas[k], q), x.mul(a, p)));
    w.rightSquares.push_back(x.quotient(x.mul(alphas[k], p), x.mul(a, q)));
  }
  return std::optional(Weighted{.schur = *schured, .weights = std::move(w)});
}

} // namespace marble::select
