// The frontier filter (Selection.h's keep): a candidate enters a set unless a member dominates it, and the members it
// dominates leave. The members are indexed (Skyline.h) by the lower end of α's enclosure at the first target, with the
// least and greatest T, R, qubits and Cliffords (where the cost model counts them) below each node, so a candidate is
// compared only with the members that can lie on the other side of it in every coordinate, not with all of them. The
// exact comparison (dominates) runs only where the counts and the enclosures allow it (mayDominate). The set's vector
// is unordered: a member leaves by a swap with the last. Of two candidates equal in every cost, the one whose counts
// claim more stays (exact before upper bounds, the ladder: Selector::covers). A candidate that ties an
// incumbent exactly, in its claim too, is kept only if its price under one control is better and a parent can use it
// under a control; else the first found stays: they are not interchangeable (a combinator prices a part's gates and
// registers in context), so no canonical choice is made by gates or text.

#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include <algorithm>
#include <format>

#include "Order.h"
#include "Selection.h"
#include "SelectionContent.h"
#include "Skyline.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::select {

namespace {

// Whether a can dominate b by what dominates() reads first: the efficient mark, the counts (the Cliffords where the
// model counts them) and the enclosures of α at each size where both have values. False is final; true defers to the
// exact dominates(), so this cheap test spares most of its calls.
bool mayDominate(const Realization &a, const Values &va, const Realization &b, const Values &vb, bool cliffords) {
  if (b.efficient && !a.efficient) {
    return false;
  }
  bool compared = false;
  for (std::size_t k = 0; k < va.past.size(); ++k) {
    if (!va.ordered(k) && vb.ordered(k)) {
      return false;
    }
    if (!vb.ordered(k)) {
      continue;
    }
    compared = true;
    if (va.past[k] || vb.past[k]) {
      continue; // counts past the bits budget: dominates() compares them exactly
    }
    if (vb.t[k] < va.t[k] || vb.r[k] < va.r[k] || vb.qubits[k] < va.qubits[k] ||
        (cliffords && vb.cliffords[k] < va.cliffords[k])) {
      return false;
    }
    const std::optional<Enclosure> &ba = va.alphaBounds[k];
    const std::optional<Enclosure> &bb = vb.alphaBounds[k];
    if (va.open[k] == Values::Open::none && vb.open[k] == Values::Open::none && ba && bb && ba->first > bb->second) {
      return false;
    }
  }
  return compared;
}

} // namespace

mlir::FailureOr<bool> Selector::preferControlledPrice(const Realization &candidate, const Values &candidateValues,
                                                      const Realization &incumbent, const Values &incumbentValues) {
  const bool cliffords = combine_.model.countsCliffords();
  if (candidate.efficient != incumbent.efficient || targets_.empty() || candidate.countClaim.boundAtEverySize() ||
      incumbent.countClaim.boundAtEverySize()) {
    return false;
  }
  for (const std::size_t k : targetOrder()) {
    // Exact priced alphas are interned by value. A missing price or a bound on an open alpha cannot prove a tie.
    if (candidateValues.past[k] || incumbentValues.past[k] || candidateValues.open[k] != Values::Open::none ||
        incumbentValues.open[k] != Values::Open::none || candidateValues.alpha[k] != incumbentValues.alpha[k] ||
        candidateValues.t[k] != incumbentValues.t[k] || candidateValues.r[k] != incumbentValues.r[k] ||
        candidateValues.qubits[k] != incumbentValues.qubits[k] ||
        (cliffords && candidateValues.cliffords[k] != incumbentValues.cliffords[k])) {
      return false;
    }
  }

  // A parent can factor out a leading scalar as it builds a sum. A control on the whole scaled plan does not
  // describe that use, so keep the incumbent if this tie changes where the scalar is applied.
  const auto hasLeadingScale = [](const Realization &p) { return p.op == Op::scale && !p.scalePhaseFollowsBody; };
  if (hasLeadingScale(candidate) != hasLeadingScale(incumbent)) {
    return false;
  }

  bool better = false;
  bool tensorWithFewerGates = candidate.op == Op::kron;
  for (const std::size_t k : targetOrder()) {
    bool atMost = false;
    // A tensor can omit every gate on an identity factor. Require the saving at each target and with either
    // form of control. Gate counts alone cannot order other encodings: fewer gates can still add control work.
    if (tensorWithFewerGates) {
      tensorWithFewerGates = candidateValues.gates[k] < incumbentValues.gates[k] &&
                             llvm::any_of(
                                 candidate.parts,
                                 [k](const RealizationRef &part) {
                                   if (k >= part->tallies.size()) {
                                     return false;
                                   }
                                   const auto standalone = part->tallies[k].find({0, 0});
                                   return standalone != part->tallies[k].end() && standalone->second.gates.is_zero();
                                 });
    }
    std::optional<math::Error> cut;
    MARBLE_CHECK_OK(atSize(
        k,
        [&] {
          const auto candidateRegisters = registersAt(candidate, k);
          const auto incumbentRegisters = registersAt(incumbent, k);
          if (!candidateRegisters || !incumbentRegisters ||
              (couplingSummands_.contains(canonical(incumbent.cls)) &&
               candidateRegisters->ancillas != incumbentRegisters->ancillas)) {
            return mlir::success();
          }
          // A square sum can omit its branch control on gates that act before the input changes.
          // A block or a coupling's control must reach those same gates.
          const auto contexts = candidate.type.getRows() == candidate.type.getCols() ? 2U : 1U;
          for (unsigned branches = 0; branches < contexts; ++branches) {
            const auto candidateTally = tallyAt(candidate, k, 1, branches);
            const auto incumbentTally = tallyAt(incumbent, k, 1, branches);
            for (const auto *error : {candidateTally ? nullptr : &candidateTally.error(),
                                      incumbentTally ? nullptr : &incumbentTally.error()}) {
              if (error && math::implementation_fault(error->code)) {
                return reportInternalError(seeded_.terms->here(), "pricing a tied realization under a control", *error,
                                           combine_.model.name(), targets_);
              }
            }
            if (!candidateTally || !incumbentTally) {
              return mlir::success();
            }
            math::OpenIntegers arithmetic(combine_.exact);
            const GateCounts p = countsOf(arithmetic, *candidateTally, *candidateRegisters);
            const GateCounts q = countsOf(arithmetic, *incumbentTally, *incumbentRegisters);
            // a < b proved; and a not proved at most b
            const auto below = [&](const math::OpenInteger &a, const math::OpenInteger &b) {
              return arithmetic.less(a, b) == math::Truth::yes;
            };
            const auto maybeAbove = [&](const math::OpenInteger &a, const math::OpenInteger &b) {
              return arithmetic.less(b, a) != math::Truth::no;
            };
            if (arithmetic.failure().has_value() || maybeAbove(p.t, q.t) || maybeAbove(p.r, q.r) ||
                maybeAbove(p.qubits, q.qubits) || maybeAbove(p.gates, q.gates) ||
                (cliffords && maybeAbove(p.cliffords, q.cliffords))) {
              return mlir::success();
            }
            tensorWithFewerGates = tensorWithFewerGates && below(p.gates, q.gates);
            better = better || below(p.t, q.t) || below(p.r, q.r) || below(p.qubits, q.qubits) ||
                     (cliffords && below(p.cliffords, q.cliffords));
          }
          atMost = true;
          return mlir::success();
        },
        &cut));
    if (cut || !atMost) {
      return false;
    }
  }
  return better || tensorWithFewerGates;
}

mlir::FailureOr<bool> Selector::offered(bool first, llvm::function_ref<mlir::LogicalResult()> offer) {
  if (first) {
    // A set's first member is what keeps selection total, and is kept as it was made: it is compared with nothing, so
    // keeping it costs nothing a budget must stop. A refusal recorded before it (a cut that spent the budget, its
    // result kept) is that cut's, reported where it fell, never this member's: where nothing could be priced, the
    // headlines say so.
    MARBLE_CHECK_OK(offer());
    return true;
  }
  math::MeterAllowance candidate(math::ScopeKind::pricing);
  std::optional<math::Error> cut;
  MARBLE_CHECK_OK(scoped(candidate, offer, &cut));
  if (cut) {
    // A candidate's own cut ends the candidate. Where the work it is priced in has itself refused (the compilation's
    // budget is spent, or the attempt's around this set), no later candidate can be priced either: that refusal ends
    // the set here. Offering each remaining one in turn would be work nothing counts (a join's every pair made, its
    // operands' α rebuilt each time, since nothing made after a refusal is kept).
    if (const std::optional<math::Error> &enclosing = queries().context().meter_refusal()) {
      return reportInternalError(seeded_.terms->here(), "pricing a candidate", *enclosing, combine_.model.name(),
                                 targets_);
    }
    dropped(*cut);
    return false;
  }
  return true;
}

mlir::FailureOr<std::vector<RealizationRef>>
Selector::handOn(JoinSet &&made, saturate::ClassId c,
                 llvm::function_ref<mlir::LogicalResult(std::vector<RealizationRef> &)> narrow) {
  Frontier &working = made;
  std::vector<RealizationRef> set = std::move(working.members_);
  working.index_ = Skyline();
  MARBLE_CHECK_OK(thin(set, c));
  if (narrow) {
    MARBLE_CHECK_OK(narrow(set));
  }
  const math::Context &account = combine_.exact.context();
  constexpr std::string_view stage = "keeping what a join hands on";
  const math::MeterSite site(account, {.stage = stage});
  std::vector<RealizationRef> out;
  for (RealizationRef &p : set) {
    const auto pay = [&]() -> mlir::LogicalResult {
      if (auto paid = payForKeeping(*p, kKeptWords<RealizationRef>, account); !paid) {
        return reportInternalError(seeded_.terms->here(), stage, paid.error(), combine_.model.name(), targets_);
      }
      return mlir::success();
    };
    MARBLE_CHECK(kept, offered(out.empty(), pay));
    if (*kept) {
      out.push_back(std::move(p));
    }
  }
  return out;
}

mlir::FailureOr<Frontier> Selector::adopt(std::vector<RealizationRef> members) {
  Frontier out;
  out.pricedOnlyStandalone_ = true; // the reported frontier is priced without a parent
  SkylineWork &work = combine_.skylines.work;
  const bool cliffords = combine_.model.countsCliffords();
  const math::Context &account = combine_.exact.context();
  const math::MeterSite site(account, {.stage = "indexing the frontier"});
  for (RealizationRef &p : members) {
    std::optional<SkylineMember> mine;
    std::optional<Skyline::Paid> paid;
    MARBLE_CHECK(kept, offered(out.members_.empty(), [&]() -> mlir::LogicalResult {
                   MARBLE_CHECK(v, values(p));
                   mine = memberOf(combine_.exact, *p, **v, out.members_.size(), targetOrder().front(), cliffords);
                   auto charged = out.index_.pay(*mine, account);
                   if (!charged) {
                     return reportInternalError(seeded_.terms->here(), "indexing the frontier", charged.error(),
                                                combine_.model.name(), targets_);
                   }
                   paid.emplace(*std::move(charged));
                   return mlir::success();
                 }));
    if (!*kept) {
      continue;
    }
    auto tied = out.index_.add(*mine, *std::move(paid));
    if (!tied) {
      return reportInternalError(seeded_.terms->here(), "indexing the frontier", tied.error(), combine_.model.name(),
                                 targets_);
    }
    work.ties += *tied ? 1 : 0;
    out.members_.push_back(std::move(p));
  }
  work.adopted += members.size();
  return out;
}

mlir::LogicalResult Selector::keep(Frontier &frontier, mlir::FailureOr<RealizationRef> made) {
  MARBLE_CHECK_OK(made);
  RealizationRef p = *std::move(made);
  if (frontier.index_.contains(p.get())) {
    return mlir::success(); // a candidate offered twice is a member once
  }
  std::vector<RealizationRef> &set = frontier.members_;
  Skyline *index = &frontier.index_;
  SkylineWork &work = combine_.skylines.work;
  const bool cliffords = combine_.model.countsCliffords();
  const math::Context &account = combine_.exact.context();
  constexpr std::string_view stage = "filtering the frontier";
  const math::MeterSite site(account, {.stage = stage});
  const auto refusal = [&](const math::Error &error) {
    return reportInternalError(seeded_.terms->here(), stage, error, combine_.model.name(), targets_);
  };
  // What the offer decides before the frontier changes: p covered by a member, else the slots p dominates and p's
  // keeping paid for.
  bool covered = false;
  std::vector<std::size_t> out;
  std::optional<SkylineMember> mine;
  std::optional<Skyline::Paid> paid;
  const auto offer = [&]() -> mlir::LogicalResult {
    MARBLE_CHECK(vp, values(p));
    mine = memberOf(combine_.exact, *p, **vp, set.size(), targetOrder().front(), cliffords);
    ++work.insertions;
    work.allPairs += 2 * set.size();
    const auto valuesOf = [&](const SkylineMember &m) { return values(set[m.slot]); };
    const auto coversAtRoot = [&](const RealizationRef &left, const Values &lv, const RealizationRef &right,
                                  const Values &rv, bool leftArrivedFirst) -> mlir::FailureOr<bool> {
      MARBLE_CHECK(over, covers(left, right));
      if (!*over || !frontier.pricedOnlyStandalone_ || left->efficient != right->efficient || lv.alpha != rv.alpha ||
          lv.t != rv.t || lv.r != rv.r || lv.qubits != rv.qubits || lv.gates != rv.gates || lv.open != rv.open ||
          (cliffords && lv.cliffords != rv.cliffords) ||
          std::ranges::any_of(lv.past, [](const auto &past) { return past.has_value(); }) ||
          std::ranges::any_of(rv.past, [](const auto &past) { return past.has_value(); }) ||
          countsClaimMore(*left, *right)) {
        return *over;
      }
      // With the priced coordinates and marks tied, either candidate represents the same frontier point.
      SelectionContent content(combine_.exact, *seeded_.terms);
      const auto order = content.compare(*left, *right);
      return order == 0 ? leftArrivedFirst : order < 0;
    };
    // a member that covers p (equal candidates: the one claiming exact counts stays; of two equal in that too, p only
    // where its price under one control is better and a parent can use it so, else the first found)
    const auto coveredBy = [&](const RealizationRef &incumbent, const Values &v) -> mlir::FailureOr<bool> {
      MARBLE_CHECK(over, coversAtRoot(incumbent, v, p, **vp, true));
      if (!*over || frontier.pricedOnlyStandalone_) {
        return *over;
      }
      MARBLE_CHECK(preferred, preferControlledPrice(*p, **vp, *incumbent, v));
      return !*preferred;
    };
    mlir::LogicalResult failed = mlir::success();
    const auto dominators = index->dominators(*mine, account, work, [&](const SkylineMember &m) {
      const mlir::FailureOr<const Values *> vq = valuesOf(m);
      if (mlir::failed(vq)) {
        failed = mlir::failure();
        return true;
      }
      if (!mayDominate(*m.realization, **vq, *p, **vp, cliffords)) {
        return false;
      }
      const mlir::FailureOr<bool> d = coveredBy(set[m.slot], **vq);
      if (mlir::failed(d)) {
        failed = mlir::failure();
        return true;
      }
      if (!*d) {
        return false;
      }
      covered = true;
      return true;
    });
    MARBLE_CHECK_OK(failed);
    if (!dominators) {
      return refusal(dominators.error());
    }
    if (!covered) {
      const auto dominated = index->dominated(*mine, account, work, [&](const SkylineMember &m) {
        const mlir::FailureOr<const Values *> vq = valuesOf(m);
        if (mlir::failed(vq)) {
          failed = mlir::failure();
          return true;
        }
        if (!mayDominate(*p, **vp, *m.realization, **vq, cliffords)) {
          return false;
        }
        const mlir::FailureOr<bool> d = coversAtRoot(p, **vp, set[m.slot], **vq, false);
        if (mlir::failed(d)) {
          failed = mlir::failure();
          return true;
        }
        if (*d) {
          out.push_back(m.slot);
        }
        return false;
      });
      MARBLE_CHECK_OK(failed);
      if (!dominated) {
        return refusal(dominated.error());
      }
    }
    if (work.audit) { // the all-pairs decision of the same insertion: a difference is the index's bug
      bool all = false;
      std::vector<std::size_t> allOut;
      for (std::size_t i = 0; i < set.size() && !all; ++i) {
        const mlir::FailureOr<const Values *> vq = values(set[i]);
        if (mlir::succeeded(vq) && mayDominate(*set[i], **vq, *p, **vp, cliffords)) {
          const mlir::FailureOr<bool> d = coveredBy(set[i], **vq);
          all = mlir::succeeded(d) && *d;
        }
      }
      for (std::size_t i = 0; i < set.size() && !all; ++i) {
        const mlir::FailureOr<const Values *> vq = values(set[i]);
        if (mlir::succeeded(vq) && mayDominate(*p, **vp, *set[i], **vq, cliffords)) {
          const mlir::FailureOr<bool> d = coversAtRoot(p, **vp, set[i], **vq, false);
          if (mlir::succeeded(d) && *d) {
            allOut.push_back(i);
          }
        }
      }
      std::vector<std::size_t> sorted = out;
      marble::sort(sorted);
      if (all != covered || (!covered && sorted != allOut)) {
        return reportInternalError(
            seeded_.terms->here(), "checking the frontier index",
            math::internal_error(std::format("the frontier index and all-pairs comparison disagree: index covered {}, "
                                             "all pairs covered {}, dominated {} versus {}, set size {}, keyed {}",
                                             covered, all, sorted.size(), allOut.size(), set.size(), mine->keyed))
                .error(),
            combine_.model.name(), targets_);
      }
    }
    if (covered) {
      return mlir::success();
    }
    if (frontier.join_) { // held while the join runs; what it hands on is paid for then (handOn)
      paid.emplace(index->hold(*mine));
      return mlir::success();
    }
    auto charged = index->pay(*mine, account);
    if (!charged) {
      return refusal(charged.error());
    }
    paid.emplace(*std::move(charged));
    return mlir::success();
  };
  MARBLE_CHECK(kept, offered(set.empty(), offer));
  if (!*kept || covered) {
    return mlir::success();
  }
  marble::sort(out, std::greater<>());
  for (const std::size_t slot : out) { // the highest slot first: a swap with the last moves none still to go
    if (auto removed = index->removeSlot(slot); !removed) {
      return reportInternalError(seeded_.terms->here(), "updating the frontier", removed.error(), combine_.model.name(),
                                 targets_);
    }
    if (slot + 1 != set.size()) {
      set[slot] = std::move(set.back());
    }
    set.pop_back();
  }
  auto tied = index->add(*mine, *std::move(paid));
  if (!tied) {
    return reportInternalError(seeded_.terms->here(), "indexing the frontier", tied.error(), combine_.model.name(),
                               targets_);
  }
  set.push_back(std::move(p));
  work.ties += *tied ? 1 : 0;
  return mlir::success();
}

} // namespace marble::select
