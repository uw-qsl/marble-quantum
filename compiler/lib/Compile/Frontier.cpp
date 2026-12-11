#include "Compile/Frontier.h"
#include "marble/Support/Check.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>

#include "Certify/Certifier.h"
#include "Certify/Verdicts.h"
#include "Construct/PerValueDiagonal.h"
#include "Construct/Prepare.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/BudgetStops.h"
#include "marble/math/ExactValueQueries.h"

namespace marble::compile {
namespace {

// An enclosure as the report prints it (an output): its exact ends rounded outward to doubles, none where either lies
// past the doubles' range.
std::optional<std::pair<double, double>> printedEnds(const select::Enclosure &enclosure) {
  const double lo = enclosure.first.to_double(math::Dyadic::Round::down);
  const double hi = enclosure.second.to_double(math::Dyadic::Round::up);
  return std::isfinite(lo) && std::isfinite(hi) ? std::optional(std::pair(lo, hi)) : std::nullopt;
}

using select::Realization;
using select::RealizationRef;

// A cost as its expression and its value at each target size; at a size past a budget the value is "unknown".

compiler::CostReport costOf(math::XId expression, const std::vector<math::Integer> &at,
                            const std::vector<std::optional<std::string>> &past, const math::ExactExprs &x) {
  compiler::CostReport out{.expression = math::readable_text(x, expression), .at = {}, .decimal = {}};
  for (std::size_t k = 0; k < at.size(); ++k) {
    out.at.push_back(past[k] ? std::string(compiler::kUnknown) : at[k].text());
  }
  return out;
}

// A result's costs under a cost model other than t+r (ModelCostReport): the model's cost, and what synthesizing its
// rotations at ε adds (m T and m + 1 Cliffords each), as expressions and values. `cliffords` is the result's Cliffords
// expression where the model counts them.
compiler::ModelCostReport modelCostOf(const select::CostModel &model, const select::GateCost &cost, math::XId priced,
                                      std::optional<math::XId> cliffords, const select::Values &v,
                                      math::ExactExprs &x) {
  const auto each = [&](const auto &value) {
    std::vector<math::Integer> out;
    out.reserve(v.t.size());
    for (std::size_t k = 0; k < v.t.size(); ++k) {
      out.push_back(value(k));
    }
    return out;
  };
  const math::Integer &m = *model.rotationT();
  compiler::ModelCostReport out{
      .cost =
          costOf(priced, each([&](std::size_t k) { return model.cost(v.t[k], v.r[k], v.cliffords[k]); }), v.past, x),
      .synthesisT = costOf(x.mul(x.number(math::Rational(m)), cost.r), each([&](std::size_t k) { return m * v.r[k]; }),
                           v.past, x),
      .cliffords = std::nullopt,
      .synthesisCliffords = std::nullopt};
  if (const std::optional<math::Integer> c = model.rotationCliffords(); c && cliffords) {
    out.cliffords = costOf(*cliffords, v.cliffords, v.past, x);
    out.synthesisCliffords = costOf(x.mul(x.number(math::Rational(*c)), cost.r),
                                    each([&](std::size_t k) { return *c * v.r[k]; }), v.past, x);
  }
  return out;
}

// The symbolic costs and the headline's selection score remain priced. At a target
// with a written circuit the resource counts are the ones of that circuit.
void publishWrittenCounts(compiler::ResultReport &result, const compiler::CircuitReport &circuit,
                          const select::CostModel &model) {
  const auto &counts = circuit.afterPasses;
  const auto k = circuit.target;
  bool differs = false;
  const auto set = [&](compiler::CostReport &resource, std::string value) {
    auto &at = resource.at[k];
    if (at != value) {
      differs = true;
      at = std::move(value);
    }
  };
  set(result.t, std::to_string(counts.t));
  set(result.r, std::to_string(counts.r));
  set(result.gates, std::to_string(counts.gates));
  set(result.qubits, std::to_string(counts.qubits));
  if (result.model && circuit.model) {
    auto &resources = *result.model;
    const auto &written = circuit.model->afterPasses;
    const auto rotations = math::Integer::from_natural(counts.r);
    set(resources.cost, written.cost);
    set(resources.synthesisT, (model.rotationT().value() * rotations).text());
    if (resources.cliffords && resources.synthesisCliffords && written.cliffords) {
      set(*resources.cliffords, std::to_string(*written.cliffords));
      set(*resources.synthesisCliffords, (model.rotationCliffords().value() * rotations).text());
    }
  }
  if (differs) {
    result.countsAre[k] = compiler::kCountsWritten;
  }
}

// A fallback leaf's T + R as its lemma counts it: an upper bound (each rotation an R).
math::XId tPlusROf(const Realization &leaf, math::ExactExprs &x) {
  const select::GateCost cost = select::costOf(x, select::inventoryOf(x, leaf), 0);
  return x.add(cost.t, cost.r);
}

// The blocker for a leaf that uses the per-value loader, directly or inside a construction (the entry loader's
// diagonal), its T + R at most `tPlusR`: the reason its result is not efficient.
compiler::Blocker blockerOf(const Realization &leaf, math::XId tPlusR, const math::ExactExprs &x,
                            const normalize::Terms &terms) {
  const std::string_view by = leaf.leaf->construction->name();
  const std::string fallback(marble::declaration::PerValueDiagonal::family);
  return compiler::Blocker{.piece = normalize::text(terms, leaf.piece),
                           .fallback = by == fallback ? fallback : fallback + " (in the " + std::string(by) + ")",
                           .tPlusRUpperBound = math::readable_text(x, tPlusR),
                           .route = leaf.leaf->route};
}

mlir::LogicalResult checkCertificate(const std::optional<certify::Certified::Violation> &bad,
                                     const certify::Failures &failures, mlir::Location where,
                                     const select::Selector &selector) {
  if (const std::optional<math::Error> &fault = failures.first()) {
    return reportInternalError(where, "checking the σ₁ certificate's algebra", *fault, selector.model().name(),
                               selector.targets());
  }
  if (bad) {
    const auto error =
        math::internal_error(std::format("a lower bound on σ₁ above α at {}: {} (lo by {}) against α = {}", bad->size,
                                         bad->decimal, bad->rule, bad->alpha));
    return reportInternalError(where, "checking the σ₁ certificate", error.error(), selector.model().name(),
                               selector.targets());
  }
  return mlir::success();
}

} // namespace

namespace {
#ifdef NDEBUG
constexpr bool kEveryResult = false;
#else
// with assertions, every result's prices are checked against its whole inventory, not only the headlines'
constexpr bool kEveryResult = true;
#endif

// The expression caches of the realizations under a result (alphaOf, angleOf, registersOf, inventoryOf, peakOf, costOf,
// cliffordsOf) as they stood before a check: what the check made only for itself is dropped after it.
class CachesBefore {
public:
  explicit CachesBefore(const Realization &root) {
    llvm::SmallVector<const Realization *> pending{&root};
    llvm::DenseSet<const Realization *> seen{&root};
    while (!pending.empty()) {
      const Realization *node = pending.pop_back_val();
      nodes_.push_back({.node = node,
                        .alpha = node->alpha.has_value(),
                        .angle = node->angle.has_value(),
                        .registers = node->registers.has_value(),
                        .inventory = node->inventory.has_value(),
                        .peaks = keys(node->peaks),
                        .costs = keys(node->costs),
                        .cliffords = keys(node->cliffords)});
      for (const RealizationRef &part : node->parts) {
        if (seen.insert(part.get()).second) {
          pending.push_back(part.get());
        }
      }
    }
  }
  void restore() const {
    for (const Cached &was : nodes_) {
      const Realization &node = *was.node;
      if (!was.alpha) {
        node.alpha.reset();
      }
      if (!was.angle) {
        node.angle.reset();
      }
      if (!was.registers) {
        node.registers.reset();
      }
      if (!was.inventory) {
        node.inventory.reset();
      }
      dropAdded(node.peaks, was.peaks);
      dropAdded(node.costs, was.costs);
      dropAdded(node.cliffords, was.cliffords);
    }
  }

private:
  using Key = std::pair<unsigned, unsigned>;
  struct Cached {
    const Realization *node;
    bool alpha, angle, registers, inventory;
    std::vector<Key> peaks, costs, cliffords;
  };
  template <class Map> static std::vector<Key> keys(const Map &map) {
    std::vector<Key> out;
    out.reserve(map.size());
    for (const auto &entry : map) {
      out.push_back(entry.first);
    }
    return out;
  }
  template <class Map> static void dropAdded(Map &map, const std::vector<Key> &before) {
    if (map.size() == before.size()) {
      return;
    }
    std::erase_if(map, [&](const auto &entry) { return !std::ranges::binary_search(before, entry.first); });
  }
  std::vector<Cached> nodes_;
};

// The prices of every result that is no headline against its whole inventory: a development check (kEveryResult),
// charged to no meter, run once nothing of the frontier's report is left to make; the expressions it cached on the
// realizations under a result are dropped after it, so that nothing after reads them where a build without the check
// would make them.
mlir::LogicalResult checkEveryResult(select::Selector &selector, const math::ExactExprs &x,
                                     const std::vector<RealizationRef> &results,
                                     llvm::function_ref<bool(const RealizationRef &)> headline) {
  for (const RealizationRef &p : results) {
    if (headline(p)) {
      continue;
    }
    const CachesBefore before(*p);
    {
      const math::MeterScope check(x.context(), math::ScopeKind::check, x.context().budget().compilation_steps);
      MARBLE_CHECK_OK(selector.checkPrices(p, true));
    }
    before.restore();
  }
  return mlir::success();
}
} // namespace

namespace {

// For each member, the member listed for it, where it is not listed itself: a report lists a member once. Under a
// cut selection can hold one realization twice, priced in one attempt and stopped at a budget in another (or without
// prices in both: a route that could not be decided at a size), and keeps both, since nothing then proves that one
// covers the other. Two that the report shows alike (shownAlike: what it writes of a member apart from its values at
// the sizes) say the same thing twice: a member with a size without prices is not listed where another shown alike
// has prices at every size it has and at more, or at the same sizes and comes first. Two whose priced sizes overlap
// without one holding the other's are both listed. A headline is always listed; a stop is in selectionNotFinished.
bool shownAlike(const compiler::ResultReport &a, const compiler::ResultReport &b) {
  const auto expression = [](const std::optional<compiler::CostReport> &cost) {
    return cost ? cost->expression : std::string();
  };
  const auto model = [&](const compiler::ResultReport &r) {
    return r.model ? std::vector<std::string>{r.model->cost.expression, r.model->synthesisT.expression,
                                              expression(r.model->cliffords), expression(r.model->synthesisCliffords)}
                   : std::vector<std::string>{};
  };
  return a.realization == b.realization && a.parts == b.parts && a.efficient == b.efficient &&
         a.alpha.expression == b.alpha.expression && a.t.expression == b.t.expression &&
         a.r.expression == b.r.expression && a.qubits.expression == b.qubits.expression &&
         a.gates.expression == b.gates.expression && a.alphaCost.expression == b.alphaCost.expression &&
         a.alphaPolylog == b.alphaPolylog && model(a) == model(b);
}

mlir::FailureOr<std::vector<std::optional<std::size_t>>>
listedInstead(select::Selector &selector, const std::vector<RealizationRef> &results,
              const std::vector<compiler::ResultReport> &reported, std::size_t headlines) {
  std::vector<const select::Values *> values;
  for (const RealizationRef &p : results) {
    MARBLE_CHECK(v, selector.values(p));
    values.push_back(*v);
  }
  const auto unpricedSomewhere = [&](std::size_t i) {
    return std::ranges::any_of(values[i]->past, [](const auto &why) { return why.has_value(); });
  };
  // whether j has prices wherever i has, and whether j has them at some size where i has none
  const auto pricedWherever = [&](std::size_t i, std::size_t j) {
    for (std::size_t k = 0; k < values[i]->past.size(); ++k) {
      if (values[j]->past[k] && !values[i]->past[k]) {
        return false;
      }
    }
    return true;
  };
  const auto pricedAtMore = [&](std::size_t i, std::size_t j) {
    for (std::size_t k = 0; k < values[i]->past.size(); ++k) {
      if (values[i]->past[k] && !values[j]->past[k]) {
        return true;
      }
    }
    return false;
  };
  std::vector<std::optional<std::size_t>> out(results.size()); // the member that is listed for each, where one is
  for (std::size_t i = headlines; i < results.size(); ++i) {
    if (results[i]->excludedAtEverySize() || !unpricedSomewhere(i)) {
      continue; // not in the list at all; or priced at every size
    }
    for (std::size_t j = 0; j < results.size() && !out[i]; ++j) {
      if (j != i && !out[j] && !results[j]->excludedAtEverySize() && shownAlike(reported[i], reported[j]) &&
          pricedWherever(i, j) && (pricedAtMore(i, j) || j < i)) {
        out[i] = j;
      }
    }
  }
  // the member listed for another is itself listed: where i's is not, i takes that one's (covering is transitive)
  for (std::optional<std::size_t> &listed : out) {
    while (listed && out[*listed]) {
      listed = out[*listed];
    }
  }
  return out;
}

} // namespace

mlir::FailureOr<bool> reportFrontier(select::Selector &selector, const select::Selector::Headlines &headlines,
                                     const std::set<std::string, std::less<>> &logParams, bool boxIsDomain,
                                     math::ExactExprs &x, const normalize::Terms &terms, bool strict,
                                     compiler::Report &report,
                                     llvm::ArrayRef<const select::Realization *> writtenResults,
                                     llvm::MutableArrayRef<std::optional<math::XId>> lowerBounds) {
  const math::MeterSite reporting(x.context(), {.stage = "reporting the frontier"});
  std::vector<RealizationRef> results{headlines.alpha};
  if (headlines.cost != headlines.alpha) {
    results.push_back(headlines.cost);
  }
  for (const RealizationRef &p : selector.result()) {
    if (p != headlines.alpha && p != headlines.cost) {
      results.push_back(p);
    }
  }
  const select::CostModel &model = selector.model();
  // The program's matrix (the value it returns): where a fault about a result as a whole, or its certificate, is
  // reported.
  const mlir::Location matrix =
      mlir::cast<ReturnOp>(selector.queries().program().getBody().front().getTerminator()).getValue().getLoc();
  const std::string costMark = model.headline(); // "least α·(T + R)" by default (compiler::kLeastCost)
  const auto mark = [&](const RealizationRef &p) -> std::string_view {
    const bool alpha = p == headlines.alpha;
    const bool cost = p == headlines.cost;
    return alpha && cost ? compiler::kBothHeadlines
           : alpha       ? compiler::kLeastAlpha
           : cost        ? std::string_view(costMark)
                         : std::string_view();
  };
  const TargetSet &sizes = selector.sizes();
  auto stoppedBy = sizes.valuesOf([](const math::Names &, std::size_t) { return math::BudgetStops::Causes{}; });
  auto claimStops = sizes.valuesOf([](const math::Names &, std::size_t) { return math::BudgetStops::Causes{}; });
  auto displayStops = sizes.valuesOf([](const math::Names &, std::size_t) { return math::BudgetStops::Causes{}; });
  certify::CertifierMemos memos(selector, x);
  certify::VerdictMemos verdictMemos(x.context());
  auto certifiers = sizes.valuesOf([&](const math::Names &names, std::size_t place) {
    return std::make_unique<certify::Certifier>(selector, x, x.context().budget().certificate_bounds_per_class, names,
                                                place, memos);
  });
  std::vector<std::vector<certify::CertificatePublication>> certificates;
  // Finish target prices and their displays before building any symbolic costs.
  std::vector<compiler::ResultReport> reported(results.size());
  for (const auto &[p, result] : llvm::zip_equal(results, reported)) {
    const math::MeterSite pricing(
        x.context(),
        {.stage = "pricing", .ruleOrConstruction = p->leaf ? p->leaf->construction->name() : "combined circuit"});
    const std::optional<const select::Values *> values = selector.values(p);
    if (!values) {
      return mlir::failure();
    }
    const select::Values &v = **values;
    const math::XId alpha = select::alphaOf(x, *p);
    result.alpha.expression = math::readable_text(x, alpha);
    result.alphaFound = v.found;
    certificates.emplace_back(sizes.size());
    result.alpha.at.resize(sizes.size());
    result.alpha.decimal.resize(sizes.size());
    result.countsAre.resize(sizes.size());
    result.alphaCost.at.resize(sizes.size());
    result.alphaCost.decimal.resize(sizes.size());
    // Spend the shared allowance in target-value order. The report keeps the request's slots.
    for (const TargetId target : sizes.byValue()) {
      MARBLE_CHECK(place, sizes.placeOf(target, matrix));
      const std::size_t k = *place;
      MARBLE_CHECK(certifier, certifiers.at(target, matrix));
      MARBLE_CHECK(displayCauses, displayStops.at(target, matrix));
      MARBLE_CHECK(claimCauses, claimStops.at(target, matrix));
      const bool open = v.open[k] != select::Values::Open::none;
      const auto pricedAlpha = v.pricedAlphaAt(k);
      result.alpha.at[k] = pricedAlpha ? x.text(*pricedAlpha) : std::string(compiler::kUnknown);
      std::optional<std::string> alphaDecimal;
      const auto &enclosure = v.alphaBounds.at(k);
      const std::optional<std::pair<double, double>> ball = enclosure ? printedEnds(*enclosure) : std::nullopt;
      auto &publication = certificates.back()[k];
      compiler::CertificateReport seed;
      if (pricedAlpha) {
        seed.hi.expression = result.alpha.expression;
        seed.hi.rule = "a result's α";
        seed.hi.at = result.alpha.at[k];
        for (const auto &minimum : x.context().domain().minima()) {
          if (minimum.value.sign() > 0) {
            seed.hi.validFrom.emplace_back(minimum.param, minimum.value.text());
          }
        }
        if (ball) {
          seed.hi.ball = certify::enclosureText(*ball);
        }
        bool positive = enclosure && enclosure->first.sign() > 0;
        std::optional<math::Error> cut;
        math::BudgetStops::Causes roundingStops;
        const math::BudgetStops stops(x.context(), roundingStops);
        if (mlir::failed(selector.atSize(
                k,
                [&] {
                  if (!positive) {
                    if (const auto rational = x.rational(*pricedAlpha)) {
                      positive = rational->sign() > 0;
                    }
                  }
                  if (ball) {
                    alphaDecimal = math::scaled_decimal_from_bounds(x.context(), *ball, math::Integer(1), kAlphaDigits);
                  }
                  if (!alphaDecimal) {
                    if (const auto rounded = x.rounded_decimal(*pricedAlpha, kAlphaDigits)) {
                      alphaDecimal = rounded->text();
                    }
                  }
                  return mlir::success();
                },
                &cut))) {
          return mlir::failure();
        }
        if (!alphaDecimal) {
          (**displayCauses).merge(roundingStops);
        }
        if (positive) {
          seed.ratioLow = certify::unitRatio(kAlphaDigits);
        }
        (**certifier)->values().seed(alpha, certify::BoundValue{.exact = *pricedAlpha, .positive = positive});
      } else {
        (**certifier)->values().seed(alpha, std::nullopt);
      }
      std::string costAt(compiler::kUnknown);
      std::optional<std::string> costDecimal;
      if (!v.past[k] && !open) {
        const math::Integer costAtSize = model.cost(v.t[k], v.r[k], v.cliffords[k]);
        costAt = std::format("({}) * {}", result.alpha.at[k], costAtSize.text());
        std::optional<math::Error> cut;
        math::BudgetStops::Causes roundingStops;
        const math::BudgetStops stops(x.context(), roundingStops);
        if (mlir::failed(selector.atSize(
                k,
                [&] {
                  if (ball) {
                    costDecimal = math::scaled_decimal_from_bounds(x.context(), *ball, costAtSize, kAlphaDigits);
                  }
                  if (!costDecimal) {
                    if (const auto rounded = x.rounded_decimal_scaled(v.alpha[k], costAtSize, kAlphaDigits)) {
                      costDecimal = rounded->text();
                    }
                  }
                  return mlir::success();
                },
                &cut))) {
          return mlir::failure();
        }
        if (!costDecimal) {
          (**displayCauses).merge(roundingStops);
        }
      }
      if (pricedAlpha) {
        std::optional<math::Error> cut;
        math::BudgetStops::Causes roundingStops;
        const math::BudgetStops stops(x.context(), roundingStops);
        if (mlir::failed(selector.atSize(
                k,
                [&] {
                  seed.hi.decimal = x.decimal(*pricedAlpha, kAlphaDigits, math::ExactExprs::Round::up);
                  return mlir::success();
                },
                &cut))) {
          return mlir::failure();
        }
        if (seed.hi.decimal == compiler::kUnknown) {
          (**displayCauses).merge(roundingStops);
        } else if (seed.hi.decimal != "0" && !seed.hi.decimal.starts_with('-')) {
          seed.ratioLow = certify::unitRatio(kAlphaDigits);
          (**certifier)->values().seed(alpha, certify::BoundValue{.exact = *pricedAlpha, .positive = true});
        }
      }
      publication.publish(std::move(seed));
      result.alpha.decimal[k] = alphaDecimal ? std::string_view(*alphaDecimal) : compiler::kUnknown;
      // The counts' claim at this size, read once with its prices (Values::countsAreExact): exact only where decided
      // so. Where reading a conditional claim stopped at a limit, what stopped it is this size's pricing warning.
      const bool countsAreExact = v.countsAreExactAt(k);
      if (const auto stops = v.claimStops.find(k); !countsAreExact && stops != v.claimStops.end()) {
        (**claimCauses).insert(stops->second.begin(), stops->second.end());
      }
      result.countsAre[k] = v.past[k]        ? compiler::kUnknown
                            : countsAreExact ? compiler::kCountsExact
                                             : compiler::kCountsUpperBounds;
      result.alphaCost.at[k] = std::move(costAt);
      result.alphaCost.decimal[k] = costDecimal ? std::string_view(*costDecimal) : compiler::kUnknown;
    }
  }
  for (const auto &[p, result] : llvm::zip_equal(results, reported)) {
    const math::MeterSite pricing(
        x.context(),
        {.stage = "pricing", .ruleOrConstruction = p->leaf ? p->leaf->construction->name() : "combined circuit"});
    const std::optional<const select::Values *> values = selector.values(p);
    if (!values) {
      return mlir::failure();
    }
    const select::Values &v = **values;
    const math::XId alpha = select::alphaOf(x, *p);
    const select::GateCost cost = select::costOf(x, *p);
    const std::optional<math::XId> cliffords =
        model.countsCliffords() ? std::optional(select::cliffordsOf(x, *p)) : std::nullopt;
    result.realization = describe(*p, x);
    result.parts = partsOf(*p);
    result.headline = mark(p);
    result.t = costOf(cost.t, v.t, v.past, x);
    result.r = costOf(cost.r, v.r, v.past, x);
    result.qubits = costOf(cost.qubits, v.qubits, v.past, x);
    result.gates = costOf(cost.gates, v.gates, v.past, x);
    result.efficient = p->efficient;
    const std::expected<math::XId, math::Error> priced = model.cost(x, cost.t, cost.r, cliffords);
    if (!priced) {
      return reportInternalError(matrix, "pricing a result's cost", priced.error(), model.name(), selector.targets());
    }
    result.alphaCost.expression = math::readable_text(x, x.mul(alpha, *priced));
    if (!model.isDefault()) {
      result.model = modelCostOf(model, cost, *priced, cliffords, v, x);
    }
    for (const Realization *f : select::fallbacksOf(*p)) {
      result.blockers.push_back(blockerOf(*f, tPlusROf(*f, x), x, terms));
    }
    // The α-polylog verdict, from α's growth class with consts at this compilation's values (as Verdicts.cpp does),
    // since a const is fixed for the whole compilation. A "no" is the problem's where σ₁ is certified to grow (then no
    // encoding is polylog), otherwise the realization's.
    const std::expected<math::Growth, math::Error> growth = x.growth_at_consts(alpha, &sizes.fixedNames(), logParams);
    if (!growth) {
      return reportInternalError(matrix, "reading α's growth", growth.error(), model.name(), selector.targets());
    }
    const math::Growth alphaGrowth = *growth;
    // a "no" only when the box of the minima is the domain; otherwise the growth has no witness in the domain
    const bool grown = alphaGrowth == math::Growth::superpolylog && boxIsDomain;
    result.alphaPolylog = alphaGrowth <= math::Growth::polylog ? "yes" : grown ? "no" : "undecided";
    if (grown) {
      result.alphaPolylogCause = "the realization";
    }
    if (p->excludedAtEverySize()) {
      for (const auto &asked : p->missingPrices) {
        const auto &hint = (**asked).exclusion()->sizeHint();
        if (boxIsDomain && !hint.empty() && !std::ranges::contains(report.sizeHints, hint))
          report.sizeHints.push_back(hint);
      }
      continue;
    }
    for (std::size_t k = 0; k < v.alpha.size(); ++k) {
      const auto &missing = selector.missingPriceAt(*p, k);
      if (missing && missing->exclusion()) {
        if (result.excludedAtSize.empty())
          result.excludedAtSize.resize(v.alpha.size());
        result.excludedAtSize[k] = missing->exclusion()->reason();
      }
    }
  }
  const std::vector<RealizationRef> everyResult = results; // those not listed too: their prices are checked
  {
    MARBLE_CHECK(standIn, listedInstead(selector, results, reported, headlines.cost != headlines.alpha ? 2 : 1));
    // A member's place in the report's list, as lowering numbered it before this report (lowerFrontier: the members
    // not excluded at every size, in this order) and as it is listed now; a circuit written for a member is marked
    // by the place of the member listed for it.
    std::vector<std::size_t> placeBefore(results.size(), 0);
    std::vector<std::size_t> placeNow(results.size(), 0);
    std::size_t before = 0;
    std::size_t now = 0;
    for (std::size_t i = 0; i < results.size(); ++i) {
      placeBefore[i] = before;
      placeNow[i] = now;
      const bool excluded = results[i]->excludedAtEverySize();
      before += excluded ? 0 : 1;
      now += excluded || (*standIn)[i] ? 0 : 1;
    }
    if (now != before) {
      for (compiler::CircuitReport &circuit : report.circuits) {
        if (!circuit.headline.starts_with(compiler::kFrontierMark)) {
          continue;
        }
        const std::string_view place = std::string_view(circuit.headline).substr(compiler::kFrontierMark.size());
        for (std::size_t i = 0; i < results.size(); ++i) {
          if (!results[i]->excludedAtEverySize() && place == std::to_string(placeBefore[i])) {
            circuit.headline = std::format("{}{}", compiler::kFrontierMark, placeNow[(*standIn)[i].value_or(i)]);
            break;
          }
        }
      }
    }
    std::size_t kept = 0;
    for (std::size_t i = 0; i < results.size(); ++i) {
      if (!(*standIn)[i]) {
        if (kept != i) {
          results[kept] = std::move(results[i]);
          reported[kept] = std::move(reported[i]);
          certificates[kept] = std::move(certificates[i]);
        }
        ++kept;
      }
    }
    results.resize(kept);
    reported.resize(kept);
    certificates.resize(kept);
  }
  for (std::size_t i = 0; i < results.size(); ++i) {
    if (!results[i]->excludedAtEverySize()) {
      report.frontier.push_back(std::move(reported[i]));
    }
  }
  // Validation follows completed prices and displays for every member sharing the target's account.
  for (const RealizationRef &p : everyResult) {
    if (mlir::failed(selector.checkPrices(p, !mark(p).empty()))) {
      return mlir::failure();
    }
  }
  if (sizes.size() > 1) {
    // A corner formula is shared by every target. Its first construction is work of the compilation.
    const math::MeterSite site(x.context(), {.stage = "certification"});
    math::BudgetStops::Causes shared;
    {
      const math::BudgetStops stops(x.context(), shared);
      const math::MeterScope scope(x.context(), math::ScopeKind::optional_read, x.context().work_left());
      memos.prepareCorners(selector, x);
    }
    for (const TargetId target : sizes.byValue()) {
      MARBLE_CHECK(causes, stoppedBy.at(target, matrix));
      (**causes).insert(shared.begin(), shared.end());
    }
    if (mlir::failed(checkCertificate(std::nullopt, memos.failures, matrix, selector))) {
      return mlir::failure();
    }
  }
  const auto certifyResult = [&](certify::Certifier &certifier, math::XId alpha, bool past,
                                 certify::CertificatePublication &publication) {
    const certify::Facts &facts = [&]() -> const certify::Facts & {
      const math::MeterScope scope(x.context(), math::ScopeKind::optional_read, x.context().work_left());
      return certifier.of(selector.root());
    }();
    certify::Certified out = certify::certified(certifier.values(), memos.failures, verdictMemos, facts, alpha, past,
                                                logParams, boxIsDomain, kAlphaDigits, publication);
    // the strongest bound noted, where it is not the one just shown: one the witness search found before its own
    // allowance ended gets its digits here, on the certificate's work (after a cut the meter refuses them)
    publication.publishNoted(certifier.values(), alpha, kAlphaDigits);
    return out;
  };
  const auto certifyAtSize = [&](TargetId k, auto &&body, std::optional<math::Error> &cut) -> mlir::LogicalResult {
    MARBLE_CHECK(causes, stoppedBy.at(k, matrix));
    const math::BudgetStops stops(x.context(), **causes);
    return selector.certifyAtSize(k, std::forward<decltype(body)>(body), cut);
  };
  for (std::size_t i = 0; i < results.size(); ++i) {
    const RealizationRef &p = results[i];
    const math::MeterSite certifying(
        x.context(),
        {.stage = "certification", .ruleOrConstruction = p->leaf ? p->leaf->construction->name() : "combined circuit"});
    const std::optional<const select::Values *> values = selector.values(p);
    if (!values) {
      return mlir::failure();
    }
    const select::Values &v = **values;
    const math::XId alpha = select::alphaOf(x, *p);
    for (const TargetId k : sizes.byValue()) {
      certify::Certified certified;
      MARBLE_CHECK(place, sizes.placeOf(k, matrix));
      MARBLE_CHECK(certifier, certifiers.at(k, matrix));
      const std::size_t slot = *place;
      const bool pastAtSize = v.past[slot].has_value() && !v.pricedAlphaAt(slot);
      std::optional<math::Error> cut;
      if (mlir::failed(certifyAtSize(
              k,
              [&] {
                certified = certifyResult(***certifier, alpha, pastAtSize, certificates[i][slot]);
                return mlir::success();
              },
              cut))) {
        return mlir::failure();
      }
      if (mlir::failed(checkCertificate(certified.violated, memos.failures, matrix, selector))) {
        return mlir::failure();
      }
      if (cut) { // the strongest bounds the facts established before the cut, without digits
        certificates[i][slot].publishNoted((**certifier)->values(), alpha, std::nullopt);
      }
    }
  }
  // Commit the entry, block and construction proofs before the optional witness search reads a new bound.
  const auto addWitnesses = [&](TargetId k) -> mlir::LogicalResult {
    MARBLE_CHECK(place, sizes.placeOf(k, matrix));
    MARBLE_CHECK(certifier, certifiers.at(k, matrix));
    const std::size_t slot = *place;
    if (std::ranges::any_of(certificates, [&](const auto &member) { return member[slot].hasExactNormOnDomain(); })) {
      return mlir::success();
    }
    bool added = false;
    std::optional<math::Error> cut;
    if (mlir::failed(certifyAtSize(
            k,
            [&] {
              added = (**certifier)->findWitnesses(selector.root());
              return mlir::success();
            },
            cut)) ||
        mlir::failed(checkCertificate(std::nullopt, memos.failures, matrix, selector))) {
      return mlir::failure();
    }
    // after a cut, each result's strongest bound as the search found it, without digits
    const auto offerNoted = [&](std::size_t i) {
      certificates[i][slot].publishNoted((**certifier)->values(), select::alphaOf(x, *results[i]), std::nullopt);
    };
    if (!added) {
      for (std::size_t i = 0; cut && i < results.size(); ++i) {
        offerNoted(i);
      }
      return mlir::success();
    }
    for (std::size_t i = 0; i < results.size(); ++i) {
      const std::optional<const select::Values *> values = selector.values(results[i]);
      if (!values) {
        return mlir::failure();
      }
      const auto &value = **values;
      const bool pastAtSize = value.past[slot].has_value() && !value.pricedAlphaAt(slot);
      certify::Certified next;
      std::optional<math::Error> resultCut;
      if (mlir::failed(certifyAtSize(
              k,
              [&] {
                next = certifyResult(***certifier, select::alphaOf(x, *results[i]), pastAtSize, certificates[i][slot]);
                return mlir::success();
              },
              resultCut)) ||
          mlir::failed(checkCertificate(next.violated, memos.failures, matrix, selector))) {
        return mlir::failure();
      }
      if (cut || resultCut) {
        offerNoted(i);
      }
    }
    return mlir::success();
  };
  for (const TargetId k : sizes.byValue()) {
    if (mlir::failed(addWitnesses(k))) {
      return mlir::failure();
    }
  }
  // Later sizes may have completed symbolic work a cold search could not finish.
  if (sizes.size() > 1) {
    for (const TargetId k : sizes.byValue()) {
      MARBLE_CHECK(certifier, certifiers.at(k, matrix));
      if ((**certifier)->witnessesWereCut() && mlir::failed(addWitnesses(k))) {
        return mlir::failure();
      }
    }
  }
  llvm::DenseMap<const Realization *, llvm::SmallVector<const compiler::CircuitReport *, 1>> written;
  for (const auto [index, realization] : llvm::enumerate(writtenResults)) {
    const auto &circuit = report.circuits[index];
    if (realization != nullptr && !circuit.refusal) {
      written[realization].push_back(&circuit);
    }
  }
  if (!lowerBounds.empty()) {
    const auto alpha = select::alphaOf(x, *headlines.alpha);
    for (const auto target : sizes.byValue()) {
      MARBLE_CHECK(place, sizes.placeOf(target, matrix));
      MARBLE_CHECK(certifier, certifiers.at(target, matrix));
      lowerBounds[*place] = (**certifier)->values().lowerAt(alpha);
    }
  }
  std::size_t shown = 0;
  for (std::size_t i = 0; i < results.size(); ++i) {
    if (results[i]->excludedAtEverySize()) {
      continue;
    }
    compiler::ResultReport &result = report.frontier[shown++];
    const std::optional<const select::Values *> values = selector.values(results[i]);
    if (!values) {
      return mlir::failure();
    }
    for (std::size_t k = 0; k < sizes.size(); ++k) {
      const std::expected<select::Values::RotationCounts, math::Error> rotationCounts = (*values)->rotationCountsAt(k);
      if (!rotationCounts) {
        return reportInternalError(matrix, "reading a result's count claim", rotationCounts.error(),
                                   selector.model().name(), selector.targets());
      }
      if (*rotationCounts == select::Values::RotationCounts::upperBound &&
          result.countsAre[k] == compiler::kCountsExact) {
        result.countsAre[k] = compiler::kCountsUpperBounds;
      }
    }
    if (const auto entry = written.find(results[i].get()); entry != written.end()) {
      for (const compiler::CircuitReport *circuit : entry->second) {
        publishWrittenCounts(result, *circuit, model);
      }
    }
    for (auto &publication : certificates[i]) {
      result.certificates.push_back(std::move(publication).finish());
    }
    // The first size by value proving norm growth supplies the warning, including a witness completed on retry.
    certify::discardRedundantTightClaims(result, report.leastRequestedSizes);
    for (const TargetId k : sizes.byValue()) {
      MARBLE_CHECK(place, sizes.placeOf(k, matrix));
      const compiler::VerdictReport &verdict = result.certificates[*place].verdicts;
      if (verdict.bounded != "no") {
        continue;
      }
      if (result.alphaPolylog == "no") {
        result.alphaPolylogCause = "not bounded";
      }
      if (std::ranges::none_of(report.warnings, [](const compiler::Warning &w) { return w.code == "norm-grows"; })) {
        report.warnings.push_back(
            compiler::Warning{.code = "norm-grows",
                              .message = std::format("norm grows: σ₁ is not polylog in N, so no block encoding's α "
                                                     "is (lo by {})",
                                                     verdict.witness)});
      }
      break;
    }
  }
  // a headline whose order against another result is not proved: both are kept and the choice is reported
  for (const auto &[name, unproved, chosen] :
       {std::tuple(compiler::kLeastAlpha, &headlines.alphaUnproved, headlines.alpha),
        std::tuple(std::string_view(costMark), &headlines.costUnproved, headlines.cost)}) {
    for (const RealizationRef &p : *unproved) {
      if (p->excludedAtEverySize())
        continue;
      report.warnings.push_back(compiler::Warning{
          .code = "order",
          .message = std::format("the {} headline, {}, is chosen over {}, whose order against it is not proved at the "
                                 "first target size; both are reported",
                                 name, describe(*chosen, x), describe(*p, x))});
    }
  }
  bool failed = false;
  std::set<std::pair<std::string, std::string>> warnedStops; // one diagnostic per requested size and resource
  std::set<std::pair<std::string, std::string>> warnedDisplays;
  std::set<std::pair<std::string, std::string>> warnedClaims;
  for (const TargetId k : sizes.ids()) {
    MARBLE_CHECK(place, sizes.placeOf(k, matrix));
    MARBLE_CHECK(causes, stoppedBy.at(k, matrix));
    MARBLE_CHECK(displayCauses, displayStops.at(k, matrix));
    MARBLE_CHECK(claimCauses, claimStops.at(k, matrix));
    std::string target;
    for (const auto &[name, value] : sizes.listed()[*place].params) {
      target += std::format("{}{} = {}", target.empty() ? "" : ", ", name, value.text());
    }
    for (const auto &[field, cause] : **displayCauses) {
      if (warnedDisplays.emplace(target, field).second) {
        const std::string message = std::format(
            "The priced result's decimal display at {} was cut short. {}", target.empty() ? "its one size" : target,
            cause.remedy.kind == math::BudgetRemedy::Kind::none ? math::BudgetRemedy::fixed(field).advice()
                                                                : cause.advice());
        report.warnings.push_back({.code = "pricing", .message = message});
        (strict ? mlir::emitError(terms.here()) : mlir::emitWarning(terms.here())) << "pricing: " << message;
        failed = failed || strict;
      }
    }
    for (const auto &[field, cause] : **claimCauses) {
      if (warnedClaims.emplace(target, field).second) {
        const std::string message = std::format(
            "The priced result's count claim at {} was cut short. {}", target.empty() ? "its one size" : target,
            cause.remedy.kind == math::BudgetRemedy::Kind::none ? math::BudgetRemedy::fixed(field).advice()
                                                                : cause.advice());
        report.warnings.push_back({.code = "pricing", .message = message});
        (strict ? mlir::emitError(terms.here()) : mlir::emitWarning(terms.here())) << "pricing: " << message;
        failed = failed || strict;
      }
    }
    if ((**causes).empty()) {
      continue;
    }
    for (compiler::ResultReport &member : report.frontier) {
      for (const auto &[field, cause] : **causes) {
        member.certificates[*place].stoppedBy.push_back(field);
      }
    }
    for (const auto &[field, cause] : **causes) {
      if (!warnedStops.emplace(target, field).second)
        continue;
      const std::string message =
          std::format("The σ₁ certificate at {} was cut short. Its lower bounds or verdicts "
                      "may be weaker. {}",
                      target.empty() ? "its one size" : target,
                      cause.remedy.kind == math::BudgetRemedy::Kind::none ? math::BudgetRemedy::fixed(field).advice()
                                                                          : cause.advice());
      report.warnings.push_back({.code = "certificate", .message = message});
      (strict ? mlir::emitError(terms.here()) : mlir::emitWarning(terms.here())) << "certificate: " << message;
    }
    failed = strict;
  }
  std::set<std::string> warnedFallbacks;
  for (const RealizationRef &headline : {headlines.alpha, headlines.cost}) {
    for (const Realization *f : select::fallbacksOf(*headline)) {
      const math::MeterSite pricing(
          x.context(),
          {.stage = "pricing", .ruleOrConstruction = f->leaf ? f->leaf->construction->name() : "combined circuit"});
      const math::XId tPlusR = tPlusROf(*f, x);
      const compiler::Blocker b = blockerOf(*f, tPlusR, x, terms);
      // "not polylog" only when that growth is decided on the domain; otherwise "not proved polylog" (a cost in a
      // parameter not proved log-scale, or read off a box wider than the domain)
      const bool grows = boxIsDomain && x.growth(tPlusR, logParams) == math::Growth::superpolylog;
      std::string message = std::format("the piece {} is built by the {}, with T + R at most {}, {}", b.piece,
                                        b.fallback, b.tPlusRUpperBound, grows ? "not polylog" : "not proved polylog");
      if (!b.route.empty()) {
        message += "; an efficient route: " + b.route;
      } else {
        // a fallback is a piece that no rewrite rule and no construction covers: said, with what a user can do
        message += ". No rewrite rule or construction covers this piece yet: the result is correct, another way to "
                   "write the piece may be covered, and one can be added (tutorials/EXTENDING.md)";
      }
      if (!warnedFallbacks.insert(message).second) {
        continue;
      }
      report.warnings.push_back(compiler::Warning{.code = "fallback", .message = message});
      if (strict) {
        mlir::emitError(terms.origin(f->piece)) << "fallback: " << message;
        failed = true;
      } else {
        mlir::emitWarning(terms.origin(f->piece)) << "fallback: " << message;
      }
    }
  }
  if (kEveryResult && mlir::failed(checkEveryResult(selector, x, everyResult,
                                                    [&](const RealizationRef &p) { return !mark(p).empty(); }))) {
    return mlir::failure();
  }
  return failed;
}

bool reportZero(const saturate::Seeded &seeded, const select::Selector::Headlines &headlines, math::ExactExprs &x,
                const normalize::Terms &terms, bool strict, compiler::Report &report) {
  bool failed = false;
  std::set<std::string> warned; // one warning per piece, however many times the headlines use it
  llvm::DenseSet<const Realization *> seenPieces;
  llvm::SmallVector<std::pair<const Realization *, bool>> pending;
  pending.emplace_back(headlines.cost.get(), true);
  pending.emplace_back(headlines.alpha.get(), true);
  while (!pending.empty()) {
    const auto [realization, root] = pending.pop_back_val();
    if (!root && !seenPieces.insert(realization).second) {
      continue;
    }
    const Realization &p = *realization;
    const saturate::ClassId c = seeded.graph->find(p.cls);
    if (seeded.zero.contains(c.value)) {
      // Zero as exploration decided it, on the domain cut to the least targets: hence "at the target sizes", since a
      // result zero from n = 5 on need not be zero at n = 1 or 2.
      const std::string message =
          root ? std::format(
                     "the program's result is the zero matrix at the target sizes; it is realized as written, {}",
                     describe(p, x))
               : std::format("the piece {} is the zero matrix at the target sizes; it is realized as written",
                             describe(p, x));
      if (warned.insert(message).second) {
        report.warnings.push_back(compiler::Warning{.code = "zero-matrix", .message = message});
        const mlir::Location where = terms.origin(seeded.graph->node(seeded.graph->nodes(c).front()).term);
        if (strict) {
          mlir::emitError(where) << "zero-matrix: " << message;
          failed = true;
        } else {
          mlir::emitWarning(where) << "zero-matrix: " << message;
        }
      }
      continue; // what is inside a zero piece is not reported again
    }
    for (const RealizationRef &part : llvm::reverse(p.parts)) {
      pending.emplace_back(part.get(), false);
    }
  }
  return failed;
}

bool reportSelectionStops(const saturate::Seeded &seeded, const select::Selector &selector,
                          const normalize::Terms &terms, bool strict, compiler::Report &report) {
  bool failed = false;
  const std::uint64_t budget = seeded.queries->context().budget().candidates_per_class;
  for (const std::uint32_t c : selector.thinned()) {
    const normalize::TermId term = seeded.graph->node(seeded.graph->nodes(saturate::ClassId{c}).front()).term;
    const std::string_view name = math::knobName(math::Knob::candidates_per_class);
    const std::string message = std::format(
        "the candidates of {} passed the limit {} ({}) and were thinned (the least α, "
        "the {}, the least T, R{} and "
        "qubits, a grid over the rest). {}",
        normalize::text(terms, term), name, budget, selector.model().headline(),
        selector.model().countsCliffords() ? ", Cliffords" : "", math::BudgetRemedy::forSetting(name, budget).advice());
    report.warnings.push_back(compiler::Warning{.code = "selection", .message = message});
    if (strict) {
      mlir::emitError(terms.origin(term)) << "selection: " << message;
      failed = true;
    } else {
      mlir::emitWarning(terms.origin(term)) << "selection: " << message;
    }
  }
  // The first refusal names the limiting resource and the setting that raises it.
  if (selector.cuts() > 0) {
    const std::string message =
        std::format("{} attempts stopped (the first: {})", selector.cuts(), selector.firstCut().value_or(""));
    report.warnings.push_back(compiler::Warning{.code = "selection", .message = message});
    (strict ? mlir::emitError(terms.here()) : mlir::emitWarning(terms.here())) << "selection: " << message;
    failed = failed || strict;
  }
  return failed;
}

bool reportUndecided(std::uint64_t count, std::string_view where, std::string_view code, std::string_view consequence,
                     const normalize::Terms &terms, bool strict, compiler::Report &report) {
  if (count == 0) {
    return false;
  }
  const std::string message =
      std::format("{} exact decisions passed their limit {} and were left undecided: {}", count, where, consequence);
  report.warnings.push_back(compiler::Warning{.code = std::string(code), .message = message});
  (strict ? mlir::emitError(terms.here()) : mlir::emitWarning(terms.here())) << code << ": " << message;
  return strict;
}

} // namespace marble::compile
