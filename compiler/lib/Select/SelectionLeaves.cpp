// Each construction can offer a leaf for a piece. A bounded per-value loader is an offer too: beside other offers a
// candidate like them (stopped past its share of the work, the stop reported), and where nothing else builds the piece
// the route that keeps selection total, never stopped. The entry loader and loaders that must find a bound by lowering
// are used where no other offer builds.

#include "Select/Selection.h"
#include "marble/Support/Check.h"

#include "Certify/Facts.h"
#include "Construct/ChildCircuit.h"
#include "Construct/EntryValue.h"
#include "Construct/Registers.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::select {

void Selector::giveOffer(saturate::ClassId cls, const RealizationRef &realization) {
  if (offersRequested_) {
    directOffers_[canonical(cls)].push_back(realization);
  }
}

mlir::LogicalResult Selector::offer(saturate::ClassId cls, Frontier &frontier,
                                    mlir::FailureOr<RealizationRef> realization) {
  MARBLE_CHECK_OK(realization);
  giveOffer(cls, *realization);
  return keep(frontier, std::move(realization));
}

mlir::LogicalResult Selector::leaves(saturate::ClassId c, normalize::TermId piece, Frontier &out) {
  const std::pair key{piece.value, seeded_.graph->find(c).value};
  auto found = leaves_.find(key);
  if (found == leaves_.end()) {
    Frontier made;
    MARBLE_CHECK_OK(buildLeaves(c, piece, made));
    found = leaves_.emplace(key, std::move(made).release()).first;
  }
  for (const RealizationRef &p : found->second) {
    MARBLE_CHECK_OK(keep(out, p));
  }
  return mlir::success();
}

mlir::LogicalResult Selector::buildLeaves(saturate::ClassId c, normalize::TermId piece, Frontier &out) {
  normalize::Term comp = seeded_.terms->at(piece);
  comp.formula = construct::entryValue(match_.queries.formulas(), comp.formula);
  std::size_t built = 0;
  std::optional<math::Error> cut; // the first refusal, reported only where no construction builds the piece
  // a fallback's leaf for a piece whose guarded support an equivalent piece of the class has: the same leaf
  const auto support = seeded_.graph->guardedSupport(comp.formula);
  const auto denseBound = [&](math::XId alpha, const Inventory &lower) {
    return strictlyDominatesLowerBound(out, alpha, lower);
  };
  const auto offer = [&](const construct::Construction &construction, bool fallback) -> mlir::LogicalResult {
    const bool besideOthers = built > 0;
    const GuardedLeafKey guardedKey{seeded_.graph->find(c).value, support.value_or(0), &construction};
    if (fallback && support) {
      if (const auto found = guardedFallbacks_.find(guardedKey); found != guardedFallbacks_.end()) {
        ++built;
        giveOffer(c, found->second);
        return keep(out, found->second);
      }
    }
    // an offer is a candidate, stopped past its limit (reported, as every candidate stopped); a fallback where nothing
    // else builds the piece is the route that keeps selection total, never stopped, its completed values kept where
    // optional work used the compilation's remaining steps (Construction::MatchUse::required)
    const bool canStop = !fallback || besideOthers;
    std::optional<std::vector<construct::Leaf>> matched;
    const auto use =
        canStop ? construct::Construction::MatchUse::candidate : construct::Construction::MatchUse::required;
    const auto match = [&] {
      const auto firstWitness =
          [&](construct::MatchContext::CertificatePredicate hasCertificate) -> const construct::Leaf * {
        for (const RealizationRef &member : out) {
          if (member->op == Op::leaf && hasCertificate(*member->leaf))
            return &*member->leaf;
        }
        return nullptr;
      };
      const llvm::SaveAndRestore witness(match_.firstClassWitness, decltype(match_.firstClassWitness)(firstWitness));
      const llvm::SaveAndRestore dominance(match_.dominatedInClass,
                                           out.empty() ? nullptr : decltype(match_.dominatedInClass)(denseBound));
      const llvm::SaveAndRestore requested(match_.classIsRequested, canonical(c) == canonical(root()));
      matched = construction.match(match_, comp, seeded_.graph->env(c), use);
      return mlir::success(matched.has_value());
    };
    std::optional<math::Error> stopped;
    if (!canStop) {
      if (mlir::failed(match())) {
        const auto &reason = match_.queries.context().meter_refusal();
        if (reason && math::implementation_fault(reason->code)) {
          return reportInternalError(seeded_.terms->origin(piece), "matching a required construction", *reason);
        }
        if (reason && reason->code == math::ErrorCode::budget_exceeded) {
          stopped = *reason;
        } else {
          return mlir::failure();
        }
      }
    } else if (mlir::failed(optional(match, &stopped))) {
      return mlir::failure();
    }
    if (stopped) {
      dropped(*stopped);
      cut = cut.value_or(*stopped);
    }
    if (!matched) {
      return mlir::success(); // past its share of the work: the others build the piece
    }
    const bool shared = fallback && support && matched->size() == 1;
    for (construct::Leaf &l : *matched) {
      if (fallback && besideOthers && combine_.exact.reads_found(l.alpha)) {
        continue; // a bound found by lowering: only where no other offer builds the piece
      }
      ++built;
      MARBLE_CHECK_OK(certify::certifyMatchedPiece(match_, seeded_.graph->env(c), l));
      const auto factor = std::exchange(l.outsideScale, std::nullopt);
      const auto body = l.representedPiece.value_or(piece);
      auto realization = leaf(combine_, c, body, comp.type, std::move(l));
      if (factor) {
        MARBLE_CHECK(scaled, scale(combine_, c, comp.type, *factor, realization, true));
        realization = *std::move(scaled);
      }
      if (shared) {
        guardedFallbacks_.try_emplace(guardedKey, realization);
      }
      giveOffer(c, realization);
      MARBLE_CHECK_OK(keep(out, realization));
    }
    return mlir::success();
  };
  for (const auto *construction : catalogue_) {
    MARBLE_CHECK_OK(offer(*construction, false));
  }
  for (const auto *construction : fallbacks_) {
    MARBLE_CHECK_OK(offer(*construction, true));
  }
  for (const auto *construction : construct::dependentFallbacks()) {
    if (built > 0) {
      break;
    }
    MARBLE_CHECK_OK(offer(*construction, true));
  }
  if (built == 0 && cut.has_value()) {
    return mlir::emitError(seeded_.terms->origin(piece))
           << "no construction builds the piece " << normalize::text(*seeded_.terms, piece)
           << " within the budget: " << cut->message;
  }
  if (built == 0) { // never in selection: the entry loader builds any comprehension, a found bound any value
    return reportInternalError(
        seeded_.terms->origin(piece), "matching a required construction",
        math::internal_error("the entry loader must build " + normalize::text(*seeded_.terms, piece)).error());
  }
  return mlir::success();
}

mlir::FailureOr<std::vector<construct::ChildCircuit>>
Selector::loads(const normalize::Term &d, const normalize::Env &env, construct::LoaderOffers offers) {
  const llvm::SaveAndRestore reading(match_.firstClassWitness, construct::MatchContext::ClassWitness{});
  const llvm::SaveAndRestore bound(match_.dominatedInClass, construct::MatchContext::ClassDominance{});
  const llvm::SaveAndRestore requested(match_.classIsRequested, false);
  const llvm::SaveAndRestore loaderChild(match_.matchingLoaderChild, true);
  // The enclosing candidate pays for reading the register or entry and using the completed offers.
  // Each loader pays for matching its own offer, even where matching stops.
  const auto offer = [&](const construct::Construction &construction, std::vector<construct::Leaf> &out,
                         std::optional<math::Error> *cut = nullptr) -> mlir::LogicalResult {
    std::optional<std::vector<construct::Leaf>> matched;
    math::MeterAllowance attempt(math::ScopeKind::independent_attempt, match_.queries.context().budget().attempt_steps);
    MARBLE_CHECK_OK(scoped(
        attempt,
        [&] {
          matched = construction.match(match_, d, env);
          return mlir::success(matched.has_value());
        },
        cut));
    if (matched) {
      for (auto &leaf : *matched) {
        if (leaf.outsideScale) {
          const auto alpha = combine_.exact.scalar(*leaf.outsideScale);
          leaf.alpha = combine_.exact.mul(combine_.exact.abs(alpha), leaf.alpha);
          construct::phaseLemma(combine_.exact, construct::readScaleFactor(combine_.exact, *leaf.outsideScale).phase,
                                leaf.inventory);
        }
      }
      std::ranges::move(*matched, std::back_inserter(out));
    }
    return mlir::success();
  };
  std::vector<construct::Leaf> fallback;
  std::vector<const construct::Construction *> stoppedFallbacks;
  if (offers == construct::LoaderOffers::withFallbacks) {
    for (const auto *construction : fallbacks_) {
      std::optional<math::Error> cut;
      MARBLE_CHECK_OK(offer(*construction, fallback, &cut));
      if (cut) {
        dropped(*cut);
        stoppedFallbacks.push_back(construction);
      }
    }
  }
  std::vector<construct::Leaf> out;
  for (const auto *construction : catalogue_) {
    MARBLE_CHECK_OK(offer(*construction, out));
  }
  if (out.empty()) {
    // With no other offer, a stopped fallback is required for a caller that needs the diagonal itself.
    for (const auto *construction : stoppedFallbacks) {
      MARBLE_CHECK(required, construction->match(match_, d, env, construct::Construction::MatchUse::required));
      std::ranges::move(*required, std::back_inserter(fallback));
    }
    out = std::move(fallback);
  } else {
    for (auto &candidate : fallback) {
      if (!combine_.exact.reads_found(candidate.alpha))
        out.push_back(std::move(candidate));
    }
  }
  std::vector<construct::ChildCircuit> circuits;
  circuits.reserve(out.size());
  for (auto &leaf : out)
    circuits.emplace_back(std::move(leaf));
  return circuits;
}

} // namespace marble::select
