#include "marble/math/AdditiveProducts.h"

#include "Canonicalizer.h"
#include "Cost.h"
#include "Evaluator.h"
#include "Predicates.h"
#include "marble/math/Affine.h"
#include "marble/math/Decide.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <algorithm>
#include <bit>
#include <ranges>
#include <set>

namespace marble::math {
namespace {

struct IntervalSupport {
  PolyId lower;
  PolyId upper;
};

struct AxisCut {
  SymbolId axis;
  PolyId at;
  bool lower;
  bool point;
};

// Read B or 1 - B, for B = eq(d) or lt(d) with d = ±axis + offset in the integers.
std::optional<AxisCut> axis_cut(Context &context, detail::Comparison comparison, PolyId one) {
  const auto &symbol = context.data(comparison.predicate);
  const bool negated = comparison.is_complemented;
  if (negated && symbol.op == OpaqueOp::eq) {
    return std::nullopt;
  }
  const auto operation = symbol.op;
  const PolyId difference = symbol.args.front();
  if (!context.is_integral(difference)) {
    return std::nullopt;
  }
  std::optional<SymbolId> axis;
  Rational coefficient;
  Rational constant;
  bool literalOffset = true;
  for (const Term &term : context.terms(difference)) {
    const auto factors = context.factors(term.monomial);
    if (factors.empty()) {
      constant = term.coefficient;
    }
    for (const Factor &factor : factors) {
      const auto kind = context.data(factor.symbol).kind;
      if (kind == SymbolKind::var && !axis && factors.size() == 1 && factor.exponent == 1 &&
          (term.coefficient == Rational(1) || term.coefficient == Rational(-1))) {
        axis = factor.symbol;
        coefficient = term.coefficient;
      } else if (kind != SymbolKind::param) {
        // Powers are allowed below when reading extents. A scalar argument alone does not certify that a
        // Laurent power in a bracket difference has an integer value.
        return std::nullopt;
      } else {
        literalOffset = false;
      }
    }
  }
  if (!axis || context.sort(difference) != Sort::index) {
    return std::nullopt;
  }
  const bool positiveAxis = coefficient.sign() > 0;
  if (literalOffset && operation == OpaqueOp::eq) {
    return AxisCut{
        .axis = *axis, .at = context.constant(positiveAxis ? -constant : constant), .lower = true, .point = true};
  }
  const PolyId axisForm = context.symbol(*axis);
  auto endpoint = positiveAxis ? context.sub(axisForm, difference) : context.add(axisForm, difference);
  if (endpoint && !positiveAxis && operation == OpaqueOp::lt) {
    endpoint = context.add(*endpoint, one);
  }
  if (!endpoint) {
    return std::nullopt;
  }
  return AxisCut{.axis = *axis, .at = *endpoint, .lower = positiveAxis == negated, .point = operation == OpaqueOp::eq};
}

class OrderedEndpoints {
public:
  explicit OrderedEndpoints(Context &context)
      : context_(context), zero_(context.constant(Rational(0))), one_(context.constant(Rational(1))) {}

  void visited(SaturatingCount count) { operations_ = operations_ + count * detail::kIdInsertOps; }

  [[nodiscard]] bool charge() {
    return context_.spend_ops(std::exchange(operations_, SaturatingCount(0)), "a sum").has_value();
  }

  [[nodiscard]] PolyId zero() const { return zero_; }
  [[nodiscard]] PolyId one() const { return one_; }

  bool at_most(PolyId lower, PolyId upper, bool strict = false) {
    visited(SaturatingCount(1));
    if (lower == upper) {
      return !strict;
    }
    const auto lhs = context_.constant_value(lower);
    const auto rhs = context_.constant_value(upper);
    if (lhs && rhs) {
      return strict ? *lhs < *rhs : *lhs <= *rhs;
    }
    if (const auto affine = affine_difference_nonnegative(context_, upper, lower, strict ? -1 : 0); affine && *affine) {
      return **affine;
    }
    auto gap = context_.sub(upper, lower);
    if (gap && strict) {
      gap = context_.sub(*gap, one_);
    }
    return gap && nonneg(context_, *gap).value_or(Tri::unknown) == Tri::true_;
  }

  bool sort_by_lower(llvm::SmallVectorImpl<IntervalSupport> &intervals) {
    // Order at one witness first. Pairwise proofs below certify that this order holds on the whole domain.
    llvm::DenseMap<std::uint32_t, Rational> values;
    for (const auto &interval : intervals) {
      if (!values.contains(interval.lower.value())) {
        const auto atMinimum = value_at_minima(interval.lower);
        if (!atMinimum) {
          return false;
        }
        values.try_emplace(interval.lower.value(), *atMinimum);
      }
    }
    marble::sort(intervals, [&](const auto &left, const auto &right) {
      visited(SaturatingCount(1));
      return values.at(left.lower.value()) < values.at(right.lower.value());
    });
    return true;
  }

private:
  std::optional<Rational> value_at_minima(PolyId endpoint) {
    if (auto constant = context_.constant_value(endpoint)) {
      return constant;
    }
    if (!minima_) {
      minima_.emplace(&context_, &detail::meter_of(context_));
    }
    const auto value = detail::metered(context_, [&] { return minima_->poly(endpoint); });
    return value ? std::optional(*value) : std::nullopt;
  }

  Context &context_;
  PolyId zero_;
  PolyId one_;
  std::optional<detail::Evaluator> minima_;
  SaturatingCount operations_{0};
};

std::optional<PolyId> extent_of(const Context &context, const Scope &scope, SymbolId axis) {
  const auto &variable = context.data(axis);
  const Scope::Variable *found = scope.find(variable.name);
  if (found == nullptr || !path_names_component(variable.path, found->extents.size())) {
    return std::nullopt;
  }
  return found->extents[variable.path.empty() ? 0 : variable.path.front() - 1];
}

struct AxisIntervals {
  SymbolId axis;
  llvm::SmallVector<IntervalSupport> parts;
  bool within_scope = true;
  bool literal_pins = true;
  bool disjoint = true;
  bool covers_the_axis = false;
};

std::optional<AxisIntervals> read_intervals(Context &context, const Scope &scope, const SummandsOfCanonicalFactors &sum,
                                            OrderedEndpoints &endpoints) {
  std::optional<SymbolId> axis;
  AxisIntervals result;
  std::optional<PolyId> extent;
  result.parts.reserve(sum.size());
  for (const auto &summand : sum) {
    std::optional<PolyId> lower;
    std::optional<PolyId> upper;
    for (const PolyId factor : summand) {
      if (const auto constant = context.constant_value(factor)) {
        if (constant->is_zero()) {
          return std::nullopt;
        }
        continue;
      }
      const auto comparison = detail::comparison_of(context, factor);
      const auto cut = comparison ? axis_cut(context, *comparison, endpoints.one()) : std::nullopt;
      if (!cut || (axis && cut->axis != *axis)) {
        return std::nullopt;
      }
      if (!axis) {
        axis = cut->axis;
        extent = extent_of(context, scope, *axis);
        if (!extent) {
          return std::nullopt;
        }
      }
      result.literal_pins = result.literal_pins && cut->point && context.constant_value(cut->at).has_value() &&
                            endpoints.at_most(endpoints.zero(), cut->at);
      if (cut->point || cut->lower) {
        if (lower) {
          return std::nullopt;
        }
        lower = cut->at;
      }
      if (cut->point || !cut->lower) {
        if (upper) {
          return std::nullopt;
        }
        auto end = std::expected<PolyId, Error>(cut->at);
        if (cut->point) {
          const auto constant = context.constant_value(cut->at);
          end = constant ? std::expected<PolyId, Error>(context.constant(*constant + Rational(1)))
                         : context.add(cut->at, endpoints.one());
        }
        if (!end) {
          return std::nullopt;
        }
        upper = *end;
      }
    }
    if (!extent || (!lower && !upper)) {
      return std::nullopt; // A summand with full support needs the written check.
    }
    const auto start = lower.value_or(endpoints.zero());
    const auto end = upper.value_or(*extent);
    result.parts.push_back({.lower = start, .upper = end});
  }
  if (!axis || !extent || !endpoints.sort_by_lower(result.parts)) {
    return std::nullopt;
  }
  result.axis = *axis;
  result.covers_the_axis = result.parts.front().lower == endpoints.zero() && result.parts.back().upper == extent;
  for (std::size_t index = 1; index < result.parts.size(); ++index) {
    const auto &previous = result.parts[index - 1];
    const auto &next = result.parts[index];
    // Even intervals that can be empty remain disjoint after intersecting them with the axis extent.
    result.disjoint = result.disjoint && endpoints.at_most(previous.lower, next.lower) &&
                      endpoints.at_most(previous.upper, next.lower);
    result.covers_the_axis = result.covers_the_axis && previous.upper == next.lower;
  }
  if (result.literal_pins) {
    // On an unconstrained parameter extent, all nonnegative literal pins are present together at a sufficiently
    // large admissible extent. This suffices to disprove a bound that must hold throughout the domain.
    const auto terms = context.terms(*extent);
    const auto factors = terms.size() == 1 ? context.factors(terms.front().monomial) : std::span<const Factor>{};
    const bool canGrow = context.domain().constraints().empty() && factors.size() == 1 &&
                         terms.front().coefficient == Rational(1) && factors.front().exponent == 1 &&
                         context.data(factors.front().symbol).kind == SymbolKind::param;
    result.within_scope = !canGrow && endpoints.at_most(result.parts.back().upper, *extent);
    result.literal_pins = canGrow || result.within_scope;
  } else {
    result.within_scope = std::ranges::all_of(result.parts, [&](const auto &part) {
      return endpoints.at_most(endpoints.zero(), part.lower) && endpoints.at_most(part.lower, part.upper, true) &&
             endpoints.at_most(part.upper, *extent);
    });
  }
  return result;
}

// Count intersections of two overlapping lists as ranked endpoints. Each support is a containment or a crossing.
std::optional<bool> overlapping_sums_fit(const AxisIntervals &left, const AxisIntervals &right,
                                         OrderedEndpoints &endpoints) {
  llvm::SmallVector<IntervalSupport> cuts;
  for (const auto *sum : {&left, &right}) {
    for (const auto &part : sum->parts) {
      cuts.push_back({.lower = part.lower, .upper = part.lower});
      cuts.push_back({.lower = part.upper, .upper = part.upper});
    }
  }
  if (!endpoints.sort_by_lower(cuts)) {
    return std::nullopt;
  }
  llvm::DenseMap<std::uint32_t, std::size_t> ranks;
  PolyId previous;
  for (const auto &cut : cuts) {
    if (ranks.contains(cut.lower.value())) {
      continue;
    }
    if (!ranks.empty() && !endpoints.at_most(previous, cut.lower, true)) {
      return std::nullopt;
    }
    previous = cut.lower;
    const auto rank = ranks.size();
    ranks.try_emplace(cut.lower.value(), rank);
  }
  using RankedInterval = std::pair<std::size_t, std::size_t>;
  const auto ranked = [&](const AxisIntervals &sum) {
    llvm::SmallVector<RankedInterval> intervals;
    for (const auto &part : sum.parts) {
      intervals.emplace_back(ranks.at(part.lower.value()), ranks.at(part.upper.value()));
    }
    marble::sort(intervals, [&](const auto &a, const auto &b) {
      endpoints.visited(SaturatingCount(1));
      return a < b;
    });
    return intervals;
  };
  const auto leftRanks = ranked(left);
  const auto rightRanks = ranked(right);
  llvm::DenseSet<RankedInterval> supports;
  const auto limit = leftRanks.size() + rightRanks.size() - 1;
  const auto include = [&](RankedInterval interval) {
    endpoints.visited(SaturatingCount(1));
    supports.insert(interval);
    return supports.size() <= limit;
  };
  const auto includesContainments = [&](llvm::ArrayRef<RankedInterval> inside, llvm::ArrayRef<RankedInterval> outside) {
    std::size_t greatestUpper = 0;
    auto next = outside.begin();
    for (const auto &interval : inside) {
      endpoints.visited(SaturatingCount(1));
      while (next != outside.end() && next->first <= interval.first) {
        endpoints.visited(SaturatingCount(1));
        greatestUpper = std::max(greatestUpper, next->second);
        ++next;
      }
      if (greatestUpper >= interval.second && !include(interval)) {
        return false;
      }
    }
    return true;
  };
  const auto includesCrossings = [&](llvm::ArrayRef<RankedInterval> later, llvm::ArrayRef<RankedInterval> earlier) {
    // Ordered insertion and an upper-bound iterator are needed over a changing set of endpoints.
    std::set<std::size_t> earlierUppers;
    auto earlierPart = earlier.begin();
    auto laterPart = later.begin();
    while (laterPart != later.end()) {
      const auto lower = laterPart->first;
      std::size_t greatestUpper = laterPart->second;
      do {
        endpoints.visited(SaturatingCount(1));
        greatestUpper = laterPart->second; // within one lower rank the upper ranks are sorted
        ++laterPart;
      } while (laterPart != later.end() && laterPart->first == lower);
      while (earlierPart != earlier.end() && earlierPart->first < lower) {
        // Charge ordered lookup by the set's height, independent of the standard library's tree shape.
        endpoints.visited(SaturatingCount(std::bit_width(earlierUppers.size() + 1)));
        earlierUppers.insert(earlierPart->second);
        ++earlierPart;
      }
      endpoints.visited(SaturatingCount(std::bit_width(earlierUppers.size())));
      for (auto upper = earlierUppers.upper_bound(lower); upper != earlierUppers.end() && *upper < greatestUpper;
           ++upper) {
        if (!include({lower, *upper})) {
          return false;
        }
      }
    }
    return true;
  };
  return includesContainments(leftRanks, rightRanks) && includesContainments(rightRanks, leftRanks) &&
         includesCrossings(leftRanks, rightRanks) && includesCrossings(rightRanks, leftRanks);
}

std::optional<bool> two_sums_fit(const AxisIntervals &left, const AxisIntervals &right, OrderedEndpoints &endpoints) {
  const auto leftSize = left.parts.size();
  const auto rightSize = right.parts.size();
  if (left.axis != right.axis) {
    if (!left.disjoint || !right.disjoint ||
        (!(left.within_scope && right.within_scope) && !(left.literal_pins && right.literal_pins))) {
      return std::nullopt;
    }
    return !(SaturatingCount(leftSize) * rightSize).exceeds(leftSize + (rightSize - 1));
  }
  if (left.disjoint && right.disjoint) {
    // Each intersection ends with at least one input. The last ends with one list exhausted.
    return true;
  }
  if (!left.within_scope || !right.within_scope) {
    return std::nullopt;
  }
  return overlapping_sums_fit(left, right, endpoints);
}

} // namespace

std::expected<std::optional<IntervalPartitionProduct>, Error>
interval_partition_product(Context &context, Formulas &formulas, const Scope &scope, llvm::ArrayRef<ExprId> factors) {
  if (factors.empty() || !llvm::all_of(factors, [&](ExprId factor) {
        const auto operation = node(formulas, factor).op;
        return operation == FormulaOp::add || operation == FormulaOp::sub;
      })) {
    return std::nullopt;
  }
  detail::Canonicalizer canonicalizer(&context, &formulas, &scope, &detail::meter_of(context));
  const auto one = context.constant(Rational(1));
  std::optional<SymbolId> axis;
  IntervalPartitionProduct product;
  for (const auto factor : factors) {
    MARBLE_TRY(form, canonicalizer.of(factor));
    const auto comparison = detail::comparison_weights(context, form);
    if (!comparison) {
      return std::nullopt;
    }
    const auto &[predicate, weights] = *comparison;
    const auto cut = axis_cut(context, {.predicate = predicate, .is_complemented = false}, one);
    if (!cut || cut->point || (axis && *axis != cut->axis)) {
      return std::nullopt;
    }
    axis = cut->axis;
    product.partitions.push_back({
        .cut = cut->at,
        .below = cut->lower ? weights.when_false : weights.when_true,
        .at_or_above = cut->lower ? weights.when_true : weights.when_false,
    });
  }
  if (!axis) {
    return std::nullopt; // no factor: no partition, so no interval product
  }
  const auto &variable = context.data(*axis);
  product.axis = {.name = variable.name, .path = variable.path};
  return product;
}

void order_interval_partitions(Context &context, IntervalPartitionProduct &product) {
  llvm::DenseMap<std::uint32_t, llvm::SmallVector<IntervalPartition, 1>> at;
  struct Endpoint {
    PolyId value;
    Rational atMinima;
  };
  llvm::SmallVector<Endpoint> distinct;
  for (const auto &part : product.partitions) {
    auto &group = at[part.cut.value()];
    if (group.empty()) {
      const auto minimum = detail::affine_at_minima(context, part.cut, detail::meter_of(context));
      if (!minimum || !*minimum) {
        return;
      }
      distinct.push_back({.value = part.cut, .atMinima = (*minimum)->value});
    }
    group.push_back(part);
  }
  if (!context.spend_ops(detail::sort_ops(distinct.size(), 0), "ordering interval cuts")) {
    return;
  }
  marble::sort(distinct, {}, &Endpoint::atMinima);
  for (std::size_t i = 1; i < distinct.size(); ++i) {
    const auto proof = affine_difference_nonnegative(context, distinct[i].value, distinct[i - 1].value, 0);
    if (!proof || *proof != std::optional(true)) {
      return;
    }
  }
  product.partitions.clear();
  for (const auto &cut : distinct) {
    auto &group = at.at(cut.value.value());
    product.partitions.append(std::make_move_iterator(group.begin()), std::make_move_iterator(group.end()));
  }
}

std::optional<bool> interval_products_fit(Context &context, const Scope &scope,
                                          llvm::ArrayRef<SummandsOfCanonicalFactors> sums) {
  if (sums.size() <= 1) {
    return true;
  }
  OrderedEndpoints endpoints(context);
  llvm::SmallVector<AxisIntervals> intervalSums;
  for (const auto &sum : sums) {
    for (const auto &summand : sum) {
      if (!context.spend_ops(SaturatingCount(summand.size()) * detail::kIdInsertOps, "a sum")) {
        return std::nullopt;
      }
    }
    auto read = read_intervals(context, scope, sum, endpoints);
    if (!endpoints.charge() || !read) {
      return std::nullopt;
    }
    intervalSums.push_back(std::move(*read));
  }
  if (intervalSums.size() == 2) {
    const auto fits = two_sums_fit(intervalSums.front(), intervalSums.back(), endpoints);
    return endpoints.charge() ? fits : std::nullopt;
  }
  const auto axis = intervalSums.front().axis;
  if (std::ranges::all_of(intervalSums, [axis](const auto &sum) {
        return sum.axis == axis && sum.covers_the_axis && sum.disjoint && sum.within_scope;
      })) {
    // Partitions of one axis share the union of their cuts, k + 1 pieces for k of them, but only where every cut is
    // ordered against every other: multiplied out one sum at a time, the pieces written are the sign patterns not
    // proved empty, up to 2^k where the cuts' order is undecided (k parameters A0, ..., A(k-1)).
    llvm::SmallVector<IntervalSupport> cuts;
    for (const auto &sum : intervalSums) {
      for (const auto &part : sum.parts) {
        cuts.push_back({.lower = part.lower, .upper = part.lower});
      }
    }
    if (!endpoints.sort_by_lower(cuts)) {
      return endpoints.charge() ? std::optional(false) : std::nullopt;
    }
    for (std::size_t i = 1; i < cuts.size(); ++i) {
      if (!endpoints.at_most(cuts[i - 1].lower, cuts[i].lower)) {
        return endpoints.charge() ? std::optional(false) : std::nullopt;
      }
    }
    return endpoints.charge() ? std::optional(true) : std::nullopt;
  }
  return std::nullopt;
}

} // namespace marble::math
