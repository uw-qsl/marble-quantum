// Exact branch and bound for an n-ary sum (Selection.h's sumBounds, boundedOut): a partial sum of
// the parts lo to hi is pruned where a complete candidate of the class (compression or dense of its matrix, the fused
// sum, the blocks) dominates every sum that contains it. The costs are monotone: with no part dropped
// (no member of α 0 by its form), the sum is the balanced tree of binary LCUs over all the parts, so at each target
// a completion's α is at least P's plus each other part's least, its T, R and Cliffords at least P's under its depth
// (the LCU controls above it) plus each other part's least under its own (each gate's Cliffords grow with its controls
// as its T and R do: Count.h's rows), and its qubits at least the register, P's ancillas, the other parts' least and a
// branch qubit for each LCU outside P's subtree. A candidate at most these, and efficient where a completion can be,
// is at least as good as every completion: pruning P loses nothing the frontier keeps.

#include "marble/Support/Check.h"

#include "Selection.h"
#include "Skyline.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::select {

namespace {

// Each part's depth in the balanced tree over [lo, hi) at depth d, split as SelectionNodes.cpp splits it:
// mid = lo + (hi − lo)/2.
void depths(std::size_t lo, std::size_t hi, unsigned d, std::vector<unsigned> &out) {
  struct Range {
    std::size_t lo;
    std::size_t hi;
    unsigned depth;
  };
  llvm::SmallVector<Range, 64> waiting{{.lo = lo, .hi = hi, .depth = d}}; // the ranges not yet split
  while (!waiting.empty()) {
    const Range r = waiting.pop_back_val();
    if (r.hi - r.lo == 1) {
      out[r.lo] = r.depth;
      continue;
    }
    const std::size_t mid = r.lo + (r.hi - r.lo) / 2;
    waiting.push_back({.lo = mid, .hi = r.hi, .depth = r.depth + 1});
    waiting.push_back({.lo = r.lo, .hi = mid, .depth = r.depth + 1});
  }
}

// a + b rounded down to 128 bits: a sum of lower ends stays a lower end (an exact sum of ends whose exponents lie far
// apart, a count's 2^(2^100) beside 1, would take as many bits as their distance).
math::Dyadic addDown(const math::Dyadic &a, const math::Dyadic &b) {
  return math::Dyadic::sum(a, b, 128, math::Dyadic::Round::down);
}

} // namespace

// Prove the same rejection as keep() for this class, including its permanent-ancilla
// comparison for coupling summands. Strict improvement rules out its controlled-price tie exception.
mlir::FailureOr<bool> Selector::strictlyDominatesLowerBound(const Frontier &incumbents, math::XId alpha,
                                                            const Inventory &lower) {
  math::ExactExprs &x = combine_.exact;
  const bool cliffords = combine_.model.countsCliffords();
  for (const RealizationRef &incumbent : incumbents) {
    if (!incumbent->efficient) {
      continue;
    }
    MARBLE_CHECK(prices, values(incumbent));
    const Values &v = **prices;
    bool dominated = !targets_.empty();
    bool strict = false;
    for (const std::size_t k : targetOrder()) {
      if (!dominated) {
        break;
      }
      if (v.open[k] != Values::Open::none || !v.ordered(k)) {
        dominated = false;
        break;
      }
      CountMemo memo;
      const auto tally = select::tallyAt(x, lower, 0, 0, targets_[k], memo, cliffords);
      const auto registers = select::registersAt(x, lower, targets_[k], memo);
      if (!tally || !registers) {
        return false;
      }
      math::OpenIntegers arithmetic(x);
      const GateCounts counts = countsOf(arithmetic, withPeak(arithmetic, *tally, *registers), *registers);
      if (arithmetic.failure().has_value()) {
        return false;
      }
      // a < b proved, and a ≤ b proved: a count kept open that no enclosure places proves neither
      const auto below = [&](const math::OpenInteger &a, const math::OpenInteger &b) {
        return arithmetic.less(a, b) == math::Truth::yes;
      };
      const auto atMost = [&](const math::OpenInteger &a, const math::OpenInteger &b) {
        return arithmetic.less(b, a) == math::Truth::no;
      };
      if (couplingSummands_.contains(canonical(incumbent->cls))) {
        const auto held = registersAt(*incumbent, k);
        if (!held || !atMost(held->ancillas, registers->ancillas)) {
          dominated = false;
          break;
        }
      }
      const Values::Counts its = v.countsAt(k);
      dominated = atMost(its.t, counts.t) && atMost(its.r, counts.r) && atMost(its.qubits, counts.qubits) &&
                  (!cliffords || atMost(its.cliffords, counts.cliffords));
      if (dominated) {
        const bool sameAlpha = x.closed(alpha) && alphaOf(x, *incumbent) == alpha;
        const bool alphaLess = !sameAlpha && x.less(v.alpha[k], alpha) == math::Truth::yes;
        dominated = sameAlpha || alphaLess || x.equals(v.alpha[k], alpha) == math::Truth::yes;
        strict = strict || alphaLess || below(its.t, counts.t) || below(its.r, counts.r) ||
                 below(its.qubits, counts.qubits) || (cliffords && below(its.cliffords, counts.cliffords));
      }
    }
    if (dominated && strict) {
      return true;
    }
  }
  return false;
}

mlir::FailureOr<bool> Selector::boundable(llvm::ArrayRef<RealizationRef> parts) {
  if (targets_.empty()) {
    return false; // a bound at no target would hold vacuously
  }
  for (const RealizationRef &p : parts) {
    MARBLE_CHECK(v, values(p));
    for (const std::size_t k : targetOrder()) {
      if (!(*v)->ordered(k) || (*v)->open[k] != Values::Open::none || !(*v)->alphaBounds[k]) {
        return false;
      }
    }
  }
  return true;
}

mlir::FailureOr<std::optional<Selector::SumBounds>>
Selector::sumBounds(const std::vector<const std::vector<RealizationRef> *> &kids, bool square,
                    std::vector<unsigned> depth) {
  using Out = std::optional<SumBounds>;
  math::ExactExprs &x = combine_.exact;
  SumBounds out;
  out.square = square;
  out.depth = std::move(depth);
  if (out.depth.empty()) {
    out.depth.assign(kids.size(), 0);
    depths(0, kids.size(), 0, out.depth);
  }
  out.least.assign(targets_.size(), std::vector<SumBounds::Least>(kids.size()));
  out.efficient.assign(kids.size(), false);
  for (std::size_t i = 0; i < kids.size(); ++i) {
    MARBLE_CHECK(readable, boundable(*kids[i]));
    if (kids[i]->empty() || !*readable) {
      return Out(); // past a budget, open or without an enclosure somewhere: no bound
    }
    const unsigned d = out.depth[i];
    for (std::size_t m = 0; m < kids[i]->size(); ++m) {
      const RealizationRef &q = (*kids[i])[m];
      if (x.is_zero(alphaOf(x, *q)) == math::Truth::yes) {
        return Out(); // the LCU drops it: another tree
      }
      MARBLE_CHECK(v, values(q));
      out.efficient[i] = out.efficient[i] || q->efficient;
      for (const std::size_t k : targetOrder()) {
        std::expected<Tally, math::Error> tally = tallyAt(*q, k, d, square ? d : 0);
        std::expected<Registers, math::Error> registers = registersAt(*q, k);
        if (!tally || !registers) {
          return Out(); // past a budget there: no bound
        }
        math::OpenIntegers arithmetic(x);
        const GateCounts counts = countsOf(arithmetic, *tally, *registers);
        SumBounds::Least &l = out.least[k][i];
        const math::Dyadic &alpha = (*v)->alphaBounds[k]->first;
        if (m == 0 || alpha < l.alpha) {
          l.alpha = alpha;
        }
        // the least of the members' exact α, while each is a number
        std::optional<math::Rational> exact = x.rational((*v)->alpha[k]);
        if (m == 0) {
          l.exactAlpha = std::move(exact);
        } else if (l.exactAlpha && exact) {
          l.exactAlpha = std::min(*l.exactAlpha, *exact);
        } else {
          l.exactAlpha.reset();
        }
        // the least so far and this member's: the smaller, or no bound where neither is proved it
        bool ordered = true;
        const auto least = [&](math::OpenInteger &soFar, const math::OpenInteger &its) {
          const math::Truth less = m == 0 ? math::Truth::yes : arithmetic.less(its, soFar);
          if (less == math::Truth::yes) {
            soFar = its;
          }
          ordered = ordered && less != math::Truth::unknown;
        };
        least(l.t, counts.t);
        least(l.r, counts.r);
        least(l.cliffords, counts.cliffords);
        least(l.ancillas, registers->ancillas);
        if (!ordered || arithmetic.failure().has_value()) {
          return Out();
        }
      }
    }
  }
  out.exactAlphaBefore.assign(targets_.size(), std::nullopt);
  for (const std::size_t k : targetOrder()) {
    std::vector<math::Rational> before{math::Rational(0)};
    before.reserve(kids.size() + 1);
    for (std::size_t i = 0; i < kids.size() && before.size() == i + 1; ++i) {
      if (const std::optional<math::Rational> &exact = out.least[k][i].exactAlpha) {
        before.push_back(before.back() + *exact);
      }
    }
    if (before.size() == kids.size() + 1) {
      out.exactAlphaBefore[k] = std::move(before);
    }
  }
  return Out(std::move(out));
}

mlir::FailureOr<bool> Selector::boundedOut(const RealizationRef &partial, std::size_t lo, std::size_t hi,
                                           unsigned depth, const SumBounds &bounds,
                                           const std::vector<RealizationRef> &complete) {
  if (complete.empty()) {
    return false;
  }
  MARBLE_CHECK(readable, boundable({partial}));
  if (!*readable) {
    return false;
  }
  MARBLE_CHECK(pv, values(partial));
  // a completion is efficient only where P and a member of every other part are
  bool efficient = partial->efficient;
  for (std::size_t i = 0; i < bounds.depth.size() && efficient; ++i) {
    efficient = (i >= lo && i < hi) || bounds.efficient[i];
  }
  const std::size_t parts = bounds.depth.size();
  // the LCUs outside P's subtree
  const math::OpenInteger outside(math::Integer(static_cast<std::int64_t>((parts - 1) - (hi - lo - 1))));
  struct Lower {
    math::Dyadic alpha;
    std::optional<math::Rational> exactAlpha; // P's α and the other parts' least, exactly, where each is a number
    math::OpenInteger t, r, cliffords, qubits;
  };
  std::vector<Lower> lower(targets_.size());
  math::OpenIntegers arithmetic(combine_.exact);
  for (const std::size_t k : targetOrder()) {
    std::expected<Tally, math::Error> tally = tallyAt(*partial, k, depth, bounds.square ? depth : 0);
    std::expected<Registers, math::Error> registers = registersAt(*partial, k);
    if (!tally || !registers) {
      return false;
    }
    const GateCounts counts = countsOf(arithmetic, *tally, *registers);
    Lower l{.alpha = (*pv)->alphaBounds[k]->first,
            .exactAlpha = std::nullopt,
            .t = counts.t,
            .r = counts.r,
            .cliffords = counts.cliffords,
            .qubits = arithmetic.sum(arithmetic.sum(registers->width, registers->ancillas), outside)};
    for (std::size_t i = 0; i < parts; ++i) {
      if (i >= lo && i < hi) {
        continue;
      }
      const SumBounds::Least &least = bounds.least[k][i];
      l.alpha = addDown(l.alpha, least.alpha);
      l.t = arithmetic.sum(l.t, least.t);
      l.r = arithmetic.sum(l.r, least.r);
      l.cliffords = arithmetic.sum(l.cliffords, least.cliffords);
      l.qubits = arithmetic.sum(l.qubits, least.ancillas);
    }
    if (const auto &before = bounds.exactAlphaBefore[k]) {
      if (std::optional<math::Rational> own = combine_.exact.rational((*pv)->alpha[k])) {
        l.exactAlpha = *own + (*before)[lo] + ((*before)[parts] - (*before)[hi]);
      }
    }
    lower[k] = std::move(l);
  }
  if (arithmetic.failure().has_value()) {
    return false;
  }
  // a member's count proved at most the bound's, and proved less than it
  const auto atMost = [&](const math::OpenInteger &its, const math::OpenInteger &bound) {
    return arithmetic.less(bound, its) == math::Truth::no;
  };
  const auto below = [&](const math::OpenInteger &its, const math::OpenInteger &bound) {
    return arithmetic.less(its, bound) == math::Truth::yes;
  };
  const bool cliffords = combine_.model.countsCliffords();
  for (const RealizationRef &d : complete) {
    if (efficient && !d->efficient) {
      continue;
    }
    MARBLE_CHECK(dv, values(d));
    bool dominates = !(*dv)->anyOpen();
    // at most a completion in every cost and less in one: a completion that ties it in every cost may still be the one
    // the frontier keeps (a tie is settled by the price under a control, preferControlledPrice), so a tie prunes
    // nothing
    bool strict = false;
    for (const std::size_t k : targetOrder()) {
      if (!dominates) {
        break;
      }
      const std::optional<Enclosure> &a = (*dv)->alphaBounds[k];
      // its α at most the completions': by its enclosure's upper end, or exactly where both are numbers (an equal
      // α of more digits than an enclosure holds is at most itself, which no enclosure shows)
      bool alphaAtMost = a && a->second <= lower[k].alpha;
      bool alphaLess = a && a->second < lower[k].alpha;
      if (a && !alphaLess && lower[k].exactAlpha) {
        if (const std::optional<math::Rational> its = combine_.exact.rational((*dv)->alpha[k])) {
          alphaAtMost = alphaAtMost || *its <= *lower[k].exactAlpha;
          alphaLess = *its < *lower[k].exactAlpha;
        }
      }
      dominates = (*dv)->ordered(k) && alphaAtMost;
      if (dominates) {
        const Values::Counts its = (*dv)->countsAt(k);
        dominates = atMost(its.t, lower[k].t) && atMost(its.r, lower[k].r) && atMost(its.qubits, lower[k].qubits) &&
                    (!cliffords || atMost(its.cliffords, lower[k].cliffords));
        strict = strict || alphaLess || below(its.t, lower[k].t) || below(its.r, lower[k].r) ||
                 below(its.qubits, lower[k].qubits) || (cliffords && below(its.cliffords, lower[k].cliffords));
      }
    }
    if (dominates && strict) {
      return true;
    }
  }
  return false;
}

// Branch and bound for one LCU candidate a + b of two priced parts (othersOf's partial sums, withOthers' completions):
// lower bounds on what it prices at, from its parts' values alone, and a member of the set being built that dominates
// them leaves it unpriced, as the frontier filter would leave it out. Per metric, at each target:
// - α: exactly α_a + α_b (alphaAt of an LCU), at least the sum of their enclosures' lower ends, rounded down;
// - T, R, Cliffords: the LCU's tally (tallyAt) is its two parts' under the one control it adds, plus its own gates
//   and its two branch rotations, every count added (Inventory.cpp's add) and each at least 0, and countsOf linear in
//   each: at least the two parts' tallies under that control, which tallyAt has kept on each part for every sum it
//   is in (a part's tally once, whatever it is summed with);
// - qubits: the register and its ancillas (registersAt, exact, kept on the candidate for its pricing) and a peak at
//   least each part's (add takes the larger, withPeak only raises it).
// The members are found by the frontier filter's index (Skyline.h) with the bound at the first target as the point,
// so that only those that can be at most it in every coordinate there are looked at, not the whole set. A member
// prunes only where it dominates strictly in α (its enclosure's upper end below the candidate's lower end, so no tie
// is decided by an enclosure), at most the bound in each count, efficient where the candidate is, and with values at
// every target. Every value it compares is exact or a certified enclosure, so the candidate it prunes is dominated
// exactly; it would not have entered the frontier, and no member it could have removed is not already dominated by the
// one that prunes it. The work per candidate is two memo reads per part and target, plus the index's search. Turned off
// by Request::boundSums.
mlir::FailureOr<bool> Selector::dominatedByBounds(const Frontier &set, const RealizationRef &candidate) {
  if (!combine_.boundSums || set.empty() || candidate->op != Op::add || candidate->parts.size() != 2) {
    return false;
  }
  MARBLE_CHECK(readable, boundable(candidate->parts));
  if (!*readable) {
    return false;
  }
  struct Lower {
    math::Dyadic alpha; // from 0
    GateCounts counts;
  };
  std::vector<Lower> lower(targets_.size());
  math::OpenIntegers arithmetic(combine_.exact);
  for (const std::size_t k : targetOrder()) {
    Tally parts;
    std::vector<Tally> tallies; // the parts', added once
    for (std::size_t i = 0; i < candidate->parts.size(); ++i) {
      const Realization &part = *candidate->parts[i];
      MARBLE_CHECK(v, values(candidate->parts[i]));
      lower[k].alpha = addDown(lower[k].alpha, (*v)->alphaBounds[k]->first);
      std::expected<Tally, math::Error> tally = tallyAt(part, k, 1, candidate->branchesOf(i, 0));
      if (!tally) {
        return false; // past a budget: priced, as it is
      }
      tallies.push_back(std::move(*tally));
    }
    add(arithmetic, parts, tallies);
    std::expected<Registers, math::Error> registers = registersAt(*candidate, k);
    if (!registers) {
      return false;
    }
    lower[k].counts = countsOf(arithmetic, parts, *registers);
  }
  const bool cliffords = combine_.model.countsCliffords();
  const Lower &least = lower[targetOrder().front()];
  const GateCounts &first = least.counts;
  // the bound's place in the index: a count kept open and not proved past every placed count has none (countKey)
  math::ExactExprs &x = combine_.exact;
  const std::optional<CountKey> t = countKey(x, first.t);
  const std::optional<CountKey> r = countKey(x, first.r);
  const std::optional<CountKey> qubits = countKey(x, first.qubits);
  const std::optional<CountKey> counted = cliffords ? countKey(x, first.cliffords) : std::optional(CountKey());
  if (arithmetic.failure().has_value() || !t || !r || !qubits || !counted) {
    return false; // priced, as it is
  }
  const SkylineMember point{.keyed = true,
                            .lo = least.alpha,
                            .hi = least.alpha,
                            .t = *t,
                            .r = *r,
                            .qubits = *qubits,
                            .cliffords = *counted,
                            .efficient = candidate->efficient};
  // a member's count proved at most the bound's
  const auto atMost = [&](const math::OpenInteger &its, const math::OpenInteger &bound) {
    return arithmetic.less(bound, its) == math::Truth::no;
  };
  SkylineWork work; // the filter's own count is the insertions'
  bool failed = false;
  const math::Context &account = combine_.exact.context();
  constexpr std::string_view stage = "bounding a sum in selection";
  const math::MeterSite site(account, {.stage = stage});
  const auto pruned = set.index_.dominators(point, account, work, [&](const SkylineMember &m) {
    const mlir::FailureOr<const Values *> vm = values(set.members_[m.slot]);
    if (mlir::failed(vm)) {
      failed = true;
      return true;
    }
    const Values &v = **vm;
    for (const std::size_t k : targetOrder()) {
      const Lower &l = lower[k];
      if (!v.ordered(k) || v.open[k] != Values::Open::none || !v.alphaBounds[k] ||
          !(v.alphaBounds[k]->second < l.alpha)) {
        return false;
      }
      const Values::Counts its = v.countsAt(k);
      if (!atMost(its.t, l.counts.t) || !atMost(its.r, l.counts.r) || !atMost(its.qubits, l.counts.qubits) ||
          (cliffords && !atMost(its.cliffords, l.counts.cliffords))) {
        return false;
      }
    }
    return true;
  });
  if (failed) {
    return mlir::failure();
  }
  if (!pruned) {
    return reportInternalError(seeded_.terms->here(), stage, pruned.error(), combine_.model.name(), targets_);
  }
  return *pruned;
}

} // namespace marble::select
