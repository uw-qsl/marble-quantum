// The canonical form of a sum (Canonical.h), by linearity: Σx:σ. c·f = c·Σx:σ. f where c does not read x, and
// Σx:σ. (f + g) = Σx:σ. f + Σx:σ. g. What remains is closed where it can be: each power of x by Faulhaber
// (CanonicalFaulhaber.cpp), and each prime's power linear in x as a geometric sum (CanonicalGeometric.cpp).

#include "BoundIndices.h"
#include "Canonicalizer.h"
#include "Cost.h"
#include "Predicates.h"

namespace marble::math::detail {
namespace {

bool closed_any(const std::vector<std::optional<std::vector<std::uint32_t>>> &exponents) {
  return std::ranges::any_of(exponents, [](const auto &e) { return e.has_value(); });
}

} // namespace

// Each term of the body splits into the factors that read the sum's variable (bound index 1) and the rest, which leave
// the sum with their other indices lowered; the sum keeps one isum per distinct monomial of the first kind that is not
// a power of the variable (else Faulhaber's polynomial in the sizes; a term reading nothing is |shape| times itself
// where the extents are decided sizes, else an isum of 1, since Range of a size below 1 is no type). One reader
// and one re-indexer serve every term, so shared factors are walked once.
std::expected<PolyId, Error> Canonicalizer::linear_sum(std::span<const PolyId> shape, PolyId body) {
  struct Group {
    MonomialId inside; // the factors reading the variable, a monomial
    std::vector<Term> outside;
  };
  std::vector<Group> groups;
  ankerl::unordered_dense::map<std::uint32_t, std::size_t> group_of; // by the monomial inside
  const Sort sort = ctx_.sort(body);                                 // each piece's: a sum takes its body's sort
  IndexReader reader(&ctx_);
  Reindexer lower = Reindexer::lowering(&ctx_, &meter_);
  for (const Term &term : ctx_.terms(body)) {
    MARBLE_RETURN_IF_ERROR(meter_.spend_ops(ctx_.factors(term.monomial).size(), "a sum's term"));
    std::vector<Factor> inside;
    std::vector<Factor> outside;
    for (const Factor &factor : ctx_.factors(term.monomial)) {
      (reader.symbol(factor.symbol, 1) ? inside : outside).push_back(factor);
    }
    const MonomialId key = intern_monomial(ctx_, std::move(inside)); // a subsequence of canonical factors: canonical
    MARBLE_TRY(rest, lower.poly(monomial_poly(ctx_, std::move(outside), sort)));
    const auto [slot, added] = group_of.try_emplace(key.value(), groups.size());
    if (added) {
      groups.push_back(Group{.inside = key});
    }
    Group &group = groups[slot->second];
    for (const Term &moved : ctx_.terms(rest)) {
      group.outside.push_back(Term{.coefficient = term.coefficient * moved.coefficient, .monomial = moved.monomial});
    }
  }
  // The groups that are a polynomial in the variable close (CanonicalFaulhaber.cpp); the others stay as an isum of
  // their monomial. An index body's split is index only where each factor of a group that stays is an integer by
  // itself: n (x^2 + x) / 2 is, though n / 2 is not; else the sum stays whole, isum[shape](body).
  std::vector<PolyId> factors;
  std::vector<std::optional<std::vector<std::uint32_t>>> exponents;
  std::vector<std::optional<PolyId>> geometric; // a group's geometric sum in closed form (CanonicalGeometric.cpp)
  factors.reserve(groups.size());
  const bool sizes = std::ranges::all_of(shape, [&](PolyId e) { return ranges_.is_size(e); });
  std::uint32_t top = 0;
  for (Group &group : groups) {
    MARBLE_TRY(factor, sum_terms(ctx_, std::move(group.outside), sort, &meter_));
    factors.push_back(factor);
    std::optional<std::vector<std::uint32_t>> powers = sizes ? closable(shape, group.inside, factor) : std::nullopt;
    if (powers.has_value()) {
      top = std::max(top, *std::ranges::max_element(*powers));
    }
    std::optional<PolyId> closedGeometric;
    if (!powers.has_value() && sizes) {
      MARBLE_ASSIGN_OR_RETURN(closedGeometric, geometric_count(shape, group.inside));
    }
    const bool stays = !powers.has_value() && !closedGeometric.has_value();
    exponents.push_back(std::move(powers));
    geometric.push_back(closedGeometric);
    if (stays && sort == Sort::index && !ctx_.is_integral(factor)) {
      MARBLE_TRY(integer, integer_everywhere(ctx_, ctx_.terms(factor), meter_));
      if (!integer) {
        return bound(OpaqueOp::isum, shape, body);
      }
    }
  }
  // The Bernoulli numbers up to the top exponent are the closing's first cost: where they alone would pass the
  // compilation's work budget, the sum stays an isum, as it does past Budget::closed_sum_degree or Budget::value_size,
  // rather than being refused. The budget, never the work left (nor a recipe's limit, which is at most what the meter
  // around it has left): a form is memoized, so it must not depend on what was asked before it; a closing the work left
  // cannot hold refuses. A count of steps that saturated is past every budget.
  if (closed_any(exponents) && bernoulli_steps(std::uint64_t{top} + 1).exceeds(ctx_.budget().compilation_steps)) {
    std::ranges::fill(exponents, std::nullopt);
  }
  const bool closed =
      closed_any(exponents) || std::ranges::any_of(geometric, [](const auto &g) { return g.has_value(); });
  PowerSums sums;
  if (closed_any(exponents)) {
    MARBLE_ASSIGN_OR_RETURN(sums, power_sums_to(top, shape.size()));
  }
  std::vector<PolyId> parts;
  parts.reserve(groups.size());
  for (std::size_t g = 0; g < groups.size(); ++g) {
    PolyId count;
    if (const auto &powers = exponents[g]; powers.has_value()) {
      MARBLE_ASSIGN_OR_RETURN(count, power_count(shape, *powers, sums));
    } else if (const std::optional<PolyId> &sum = geometric[g]; sum.has_value()) {
      count = *sum;
    } else {
      const std::span<const Factor> inside = ctx_.factors(groups[g].inside);
      MARBLE_ASSIGN_OR_RETURN(count,
                              bound(OpaqueOp::isum, shape, monomial_poly(ctx_, {inside.begin(), inside.end()}, sort)));
    }
    MARBLE_TRY(part, product(factors[g], count));
    parts.push_back(part);
  }
  MARBLE_TRY(total, sum_within(ctx_, parts, &meter_));
  // The closed forms are integers where the body is (a sum of integers) but may be written with fractions
  // (N (N - 1) / 2), a scalar polynomial: as_index decides that it is an integer at every integer value of its atoms,
  // and the sum stays if it were not.
  if (closed && sort == Sort::index && ctx_.sort(total) == Sort::scalar) {
    std::expected<PolyId, Error> index = as_index(ctx_, total, meter_);
    if (!index.has_value()) {
      if (index.error().code != ErrorCode::misuse && index.error().code != ErrorCode::domain) {
        return std::unexpected(index.error());
      }
      return bound(OpaqueOp::isum, shape, body);
    }
    return *index;
  }
  return total;
}

std::expected<PolyId, Error> Canonicalizer::bound(OpaqueOp op, std::span<const PolyId> shape, PolyId body) {
  std::vector<PolyId> args(shape.begin(), shape.end());
  args.push_back(body);
  MARBLE_RETURN_IF_ERROR(within_depth(ctx_, args));
  return opaque_symbol(ctx_, op, std::move(args), {});
}

} // namespace marble::math::detail
