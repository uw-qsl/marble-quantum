#pragma once

// Selection: for each e-class, the realizations not dominated in (α, T, R, qubits, and the Cliffords where the cost
// model counts them: CostModel.h) at every target size and in the efficient mark, found by dynamic programming over
// the class graph's strongly connected components, children first. A class's candidates are the leaves of the
// constructions that match a member comprehension, and the combinators of its other members over their children's
// candidates. A candidate is pruned only by one at least as good in every coordinate at every target size, and is
// certified efficient whenever it is. The baseline realization, the normal form with each piece its own leaf, is
// costed directly and kept among the root's candidates.

#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "Assembly.h"
#include "ClassMatrix.h"
#include "Combinators.h"
#include "Compile/TargetValues.h"
#include "Construct/FusedSum.h"
#include "Frontier.h"
#include "Saturate/Seed.h"
#include "Saturate/Summands.h"
#include "Scalars.h"
#include "Schur.h"
#include "SearchOutcome.h"
#include "SizeGuards.h"
#include "ValueOrder.h"
#include "marble/compiler/Report.h"
#include "marble/math/TraversalFrame.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"

namespace marble::construct {
struct PhaseField; // Phases.h
} // namespace marble::construct
namespace marble::math {
struct ZeroSummand; // ZeroSummand.h
} // namespace marble::math

namespace marble::select {

// A summand [c ·] e·E(r, s) ⊗ X (or X ⊗ e·E(r, s) when `low`: the selector is the last factor, its level register the
// lowest component) read for the weighted blocks (SelectionBlocksRead.cpp): the selector's levels, its entry e there
// (a parameter-free selector of several entries gives a term each), the scales, X's factors' classes, and E's type.
struct BlockTerm {
  unsigned row = 0;
  unsigned col = 0;
  math::Rational entry{1};
  bool low = false;
  std::vector<math::ExprId> scales;
  std::vector<saturate::ClassId> operands;
  MatrixType selector;
};

// A summand of a sum read as block terms (SelectionBlocksRead.cpp): its class, copies and term, and its terms.
struct BlockSummand {
  saturate::Summand summand;
  std::vector<BlockTerm> terms;
};
// Places the summands read as block terms. One orientation (the selector's side and type) is chosen for the whole
// sum: the one most copies read, the left at a tie, since a left pair and a low one act on different components and
// terms of both form no block matrix. Then, summands with fewer entries first, each becomes block terms where its
// orientation is the chosen one and its pairs are still free, its copies past the first summed beside the blocks
// (`rest`); otherwise it is summed beside whole.
void placeBlockTerms(std::vector<BlockSummand> read, std::vector<BlockTerm> &found,
                     std::vector<saturate::Summand> &rest);

// The headlines' rule between two results that share no target size with values (Selector's best, `order` the targets
// by their values): the one priced further first (Values::HowPriced: values somewhere, then α alone, then nowhere), so
// that a result priced nowhere never heads one priced somewhere; of two priced α alone, `a` where its α is the less at
// a target where both were (the α headline only: with their costs past a budget, the cost headline compares nothing).
// Yes where `a` is first, unknown where its order is not proved (`b` first, or neither).
math::Truth beforeWithoutSharedSize(const Values &a, const Values &b, bool cost, llvm::ArrayRef<std::size_t> order,
                                    math::ExactExprs &x);

// The Schur weights of block terms (SelectionBlocks.cpp): the test's A, p and q, and per term the squares a_k², b_k².
struct Weighted {
  Schur schur;
  BlockWeights weights;
};

struct SumReading;

struct BranchAlphas {
  math::XId left;
  math::XId right;
  math::XId total;
};

// Readings shared by the joins priced at one target. A join's shape owns
// its gate inventory and registers. A sum's branch angles read only its alphas.
struct JoinPriceMemo {
  llvm::DenseMap<std::tuple<std::uint64_t, std::uint32_t, std::uint32_t>, math::XId> alphas;
  llvm::DenseMap<std::uint64_t, Registers> ownRegisters;
  llvm::DenseMap<std::pair<std::uint64_t, unsigned>, Tally> ownTallies;
  llvm::DenseMap<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>, std::optional<math::XId>> branchAngles;
  llvm::DenseMap<std::pair<std::uint32_t, unsigned>, Tally> branchTallies;
};

// A walk can ask for just one part of a price. A join of priced operands supplies all three readings.
struct OperandPrices {
  std::optional<llvm::ArrayRef<math::XId>> alphas;
  std::optional<llvm::ArrayRef<Tally>> tallies;
  std::optional<llvm::ArrayRef<Registers>> registers;
  // A tally-only walk reads the branch alphas after it counts the sum's other gates.
  llvm::function_ref<std::expected<BranchAlphas, math::Error>()> readBranchAlphas;
  JoinPriceMemo *joinMemo = nullptr;
};

struct ComposedPrice {
  math::XId alpha{};
  // Readings requested by the caller, held by the priced realization.
  const Tally *tally = nullptr;
  const Registers *registers = nullptr;
};

struct PriceReadings {
  Tally tally;
  Registers registers;
};

// A shadow run's tally memo for one target and one found-bound valuation.
struct TallyValuation {
  const math::Names &names;
  std::uint64_t compositions = 0;
  llvm::DenseMap<std::tuple<const Realization *, unsigned, unsigned>, Tally> tallies{};
  llvm::DenseMap<const Realization *, RealizationRef> roots{};

  math::XId resolve(math::ExactExprs &exact, math::XId alpha) const;
};

class Selector {
  // The block families' reading of a sum (SumReading.h) reads the classes and the pass's members.
  friend struct SumReading;

public:
  // Sets match.loads to this selector's (the entry loader's diagonal) while it lives.
  Selector(saturate::Seeded &seeded, Combine &combine, construct::MatchContext &match, compile::TargetSet sizes);
  ~Selector() {
    match_.loads = nullptr;
    match_.searchOutcome = nullptr;
  }
  Selector(const Selector &) = delete;
  Selector &operator=(const Selector &) = delete;
  Selector(Selector &&) = delete;
  Selector &operator=(Selector &&) = delete;

  // Every class's frontier; failure() after a diagnostic (a refused query, a refused cost).
  mlir::LogicalResult run();
  void requestOffers() { offersRequested_ = true; }
  // A planted construction tried after the catalogue's, as a header added to the catalogue is: at every piece, and at
  // every diagonal the entry loader writes. Before run(). For the class test that a header beside the catalogue only
  // adds candidates or declines (HeaderAttemptTest.cpp), as exploreBesideRegisteredRulesForTesting plants a rule.
  void addBesideCatalogueForTesting(const construct::Construction &planted) { catalogue_.push_back(&planted); }
  [[nodiscard]] llvm::ArrayRef<RealizationRef> offers(saturate::ClassId c) const;
  [[nodiscard]] const auto &writtenDerivations() const { return baselines_; }
  mlir::LogicalResult runExact(compiler::ExactSelection mode, llvm::ArrayRef<math::Names> resolved,
                               std::vector<compiler::ExactSelectionTarget> &out,
                               llvm::ArrayRef<std::optional<math::XId>> certifiedLowerBounds = {});
  [[nodiscard]] const std::vector<RealizationRef> &frontier(saturate::ClassId c) const;
  // The members c's class keeps, whichever way it was priced (a sum's private part, priced with its sum, keeps those
  // its sum's joins read): the report's labels.
  [[nodiscard]] std::size_t membersKept(saturate::ClassId c) const;
  // Whether p is a member its class keeps: of the class's frontier, or of a sum's private part's set for its joins.
  // It prices nothing (frontier() would price a private part whole): for a reader after selection, as the certifier.
  [[nodiscard]] bool keeps(const Realization &p) const;
  // The members of c's frontier that size k keeps on its own (place k of the request): those no other member dominates
  // at k, and of members equal there the first made, as a compile of that size alone keeps the first found. The σ₁
  // certificate of size k reads this (each size certified on its own); a request of one size: the frontier itself.
  // Example: a frontier {A, B} kept for sizes 4 and 8, A cheaper at 4 and B at 8: at 4 only A, at 8 only B.
  mlir::FailureOr<std::vector<RealizationRef>> frontierAtSize(saturate::ClassId c, std::size_t k);
  // A class's canonical id: one for every id of a class merged.
  [[nodiscard]] std::uint32_t canonical(saturate::ClassId c) const { return seeded_.graph->find(c).value; }
  // The target sizes, each a point of the parameters and the consts.
  [[nodiscard]] const std::vector<math::Names> &targets() const { return targets_; }
  // The compile's target set (Compile/TargetValues.h), which the σ₁ certificate reads by TargetId.
  [[nodiscard]] const compile::TargetSet &sizes() const { return sizes_; }
  // The targets' slots ordered by their parameters' values rather than as requested. Everything that reads the
  // targets in turn or reads the first one uses this order (the canonical order, Order.h; the headlines' rule and
  // tie-break, SelectionHeadlines.cpp, which the parts chosen inside also read; thinning's first target,
  // SelectionThin.cpp), so the order a compilation lists the targets in decides nothing. A report lists them as
  // requested.
  [[nodiscard]] const std::vector<std::size_t> &targetOrder() const { return targetOrder_; }
  [[nodiscard]] const saturate::EGraph &graph() const { return *seeded_.graph; }
  [[nodiscard]] const CostModel &model() const { return combine_.model; }
  [[nodiscard]] normalize::Queries &queries() const { return *seeded_.queries; }
  // SelectionBlocksRead.cpp: reads the sum e of class c as block terms plus the summands that are not (`rest`). All
  // terms share one orientation (the selector's side and type) and no pair appears twice; a summand of another
  // orientation or of an already-taken pair goes to `rest`. False where a cycle stops it; nullopt after a diagnostic.
  // The σ₁ certificate reads them too (the compression to one pair, where `rest` is empty).
  std::optional<bool> blockTerms(saturate::ClassId c, const saturate::ENode &e, std::vector<BlockTerm> &found,
                                 std::vector<saturate::Summand> &rest);
  // The root's frontier, the baseline realization among its candidates.
  [[nodiscard]] const std::vector<RealizationRef> &result() const { return frontier(seeded_.root); }
  [[nodiscard]] saturate::ClassId root() const { return seeded_.root; }
  // The two headline results, each among the results certified efficient, or among all when none is: the least α,
  // ties broken by the cost model's cost, and the least α·cost, ties broken by α (CostModel.h: α·(T + R) by default);
  // at the first target size. The same result where one is both. nullptr when the root has no candidate. A headline
  // reports numbers, so where no result is priced at any target size there is none: failure() after a refusal that
  // gives why (a budget's, naming the setting to raise; else the first route's own reason).
  struct Headlines {
    RealizationRef alpha;
    RealizationRef cost;
    // per headline, the results whose order against it is not proved; kept, and the headline chosen says so
    std::vector<RealizationRef> alphaUnproved;
    std::vector<RealizationRef> costUnproved;
  };
  mlir::FailureOr<Headlines> headlines();
  // The next result on a headline's ladder where lowering refused every result in `refused` at a size (headlines
  // are chosen among results whose circuit can be written there): the headline rule (`cost`: the least
  // α·cost's, else the least α's) over the root's results less those; nullptr where none is left.
  mlir::FailureOr<RealizationRef> nextOnLadder(llvm::ArrayRef<const Realization *> refused, bool cost);
  [[nodiscard]] const auto &fault() const { return outcome_.fault(); }
  [[nodiscard]] const auto &unfinished() const { return outcome_.unfinished(); }
  // The passes over cyclic components past each one's first (run's fixpoint), in all.
  [[nodiscard]] std::uint64_t passes() const { return passes_; }
  // The classes whose candidates were thinned past Budget::candidates_per_class (thin), canonical, in the order
  // thinned.
  [[nodiscard]] const std::vector<std::uint32_t> &thinned() const { return thinned_; }
  // The most entries of one class matrix made (ClassMatrix.h), within Budget::value_size.
  [[nodiscard]] std::uint64_t matrixEntries() const { return matrices_.peak(); }
  // The join term: for each binary join of a node's children's frontiers (a product, a Kronecker product,
  // a step of a sum's balanced tree), the product of its two inputs' sizes, summed over every join made.
  [[nodiscard]] std::uint64_t joinPairs() const {
    constexpr std::uint64_t most = std::numeric_limits<std::uint64_t>::max(); // a report's largest count
    return joinPairs_.atMost(most).value_or(most);
  }
  mlir::FailureOr<const Values *> values(const RealizationRef &p);
  // Pricing.cpp: a realization's α, tally under `extra` more controls, and registers at target k, from its parts';
  // and, in every build, its values against its costs as expressions (`cost`: costOf's, which the report writes), and
  // with `whole` (a headline) those against its whole inventory's.
  std::expected<math::XId, math::Error> alphaAt(const Realization &p, std::size_t k);
  std::expected<Tally, math::Error> tallyAt(const Realization &p, std::size_t k, unsigned extra, unsigned branches = 0,
                                            TallyValuation *valuation = nullptr);
  std::expected<Registers, math::Error> registersAt(const Realization &p, std::size_t k);
  // Compose the requested readings from the operands. Keep them on p for later requests in this setting.
  std::expected<ComposedPrice, math::Error> composePrice(const Realization &p, std::size_t k, unsigned extra,
                                                         unsigned branches, OperandPrices operands,
                                                         PriceReadings *transient = nullptr);
  // Why p's route does not apply at target k (Construction::missingPrice, of a leaf of it), or none; kept on p.
  const std::optional<construct::MissingPrice> &missingPriceAt(const Realization &p, std::size_t k);
  mlir::LogicalResult checkPrices(const RealizationRef &p, bool whole);
  // α's value at target k as the first equal value's expression, and its enclosure (Pricing.cpp).
  std::pair<math::XId, std::optional<Enclosure>> interned(std::size_t k, math::XId alpha);
  // What selection keeps (a realization's values and caches, a memo's entries, the frontier's index) is paid for as
  // storage the compilation keeps, where it is kept: `words` charged to the work in force
  // (math::Context::keep_storage).
  void keep(std::uint64_t words) const { combine_.exact.context().keep_storage(words); }
  // `p`'s per-target cache, one entry a target, made the first time it is asked; its words kept where `p`'s are (a
  // realization a frontier keeps: Skyline::pay).
  template <class Entry> void sized(const Realization &p, std::vector<Entry> &cache) const {
    if (cache.size() < targets_.size()) {
      if (p.storageCharged) {
        keep(kKeptWords<Entry> * (targets_.size() - cache.size()));
      }
      cache.resize(targets_.size());
    }
  }

  // A candidate's work (a construction's match at a piece, the fused sum, the zero summand at a product, the
  // compression, a class created in exploration): `body` runs as a recipe (math::ScopeKind::attempt) within its limits
  // (Budget::attempt_steps, recipeHeld), the same wherever it runs, its steps charged to the meter in force as it ends.
  // A refusal there ends the candidate, not the compilation, which keeps the candidates made before it (`cut`, where
  // given, receives the error); an error diagnosed after the refusal is its consequence and is dropped too.
  template <class Body> mlir::LogicalResult optional(Body &&body, std::optional<math::Error> *cut = nullptr) {
    math::MeterAllowance attempt(math::ScopeKind::attempt, seeded_.queries->context().budget().attempt_steps);
    return scoped(attempt, std::forward<Body>(body), cut);
  }
  // Price at the requested target within the shared work allowance. A cut leaves any completed values available.
  template <class Body>
  mlir::LogicalResult atSize(std::size_t k, Body &&body, std::optional<math::Error> *cut = nullptr) {
    const math::MeterSite site(queries().context(), {.stage = "pricing", .target = &targets_[k]});
    math::MeterAllowance pricing(math::ScopeKind::pricing);
    return scoped(pricing, std::forward<Body>(body), cut);
  }
  // At requested size k the σ₁ certificate has its own certificate_steps_per_size allowance.
  // The certificate records a cut in stoppedBy and retains completed proofs.
  template <class Body>
  mlir::LogicalResult certifyAtSize(compile::TargetId k, Body &&body, std::optional<math::Error> &cut) {
    const auto place = sizes_.placeOf(k, seeded_.terms->here());
    if (mlir::failed(place)) {
      return mlir::failure();
    }
    const math::MeterSite site(queries().context(), {.stage = "certification", .target = &targets_[*place]});
    return queries().optionalWork(sizeGuards_.certificate(*place), std::forward<Body>(body), cut);
  }
  // Records the budget refusal for a candidate or a comparison. The selection warning gives the count and
  // the first refusal.
  void dropped(const math::Error &refusal) { outcome_.budgetStopped(refusal); }
  [[nodiscard]] std::uint64_t cuts() const { return outcome_.budgetCuts(); }
  [[nodiscard]] const std::optional<std::string> &firstCut() const { return outcome_.firstBudgetCut(); }

private:
  void giveOffer(saturate::ClassId cls, const RealizationRef &realization);
  mlir::LogicalResult offer(saturate::ClassId cls, Frontier &frontier, mlir::FailureOr<RealizationRef> realization);
  bool offersRequested_ = false;
  llvm::DenseMap<std::uint32_t, std::vector<RealizationRef>> directOffers_;

  // Pricing.cpp: the steps of alphaAt, tallyAt, registersAt and missingPriceAt on the shared frames, a part's value
  // asked as a child: a product's realization nests one level per factor.
  Traversal<std::expected<math::XId, math::Error>> alphaAtStep(const Realization &p, std::size_t k);
  Traversal<std::expected<Tally, math::Error>> tallyAtStep(const Realization &p, std::size_t k, unsigned extra,
                                                           unsigned branches, TallyValuation *valuation);
  Traversal<std::expected<Registers, math::Error>> registersAtStep(const Realization &p, std::size_t k);
  std::expected<Registers, math::Error> ownRegistersAt(const Realization &p, std::size_t k, JoinPriceMemo *memo);
  // Compose a register reading once. The result lives on p, or in the caller's transient price.
  std::expected<const Registers *, math::Error> composeRegisters(const Realization &p, std::size_t k,
                                                                 llvm::ArrayRef<Registers> parts,
                                                                 JoinPriceMemo *memo = nullptr,
                                                                 Registers *transient = nullptr);
  Traversal<const std::optional<construct::MissingPrice> *> missingPriceAtStep(const Realization &p, std::size_t k);
  std::expected<Tally, math::Error> branchTallyAt(const BranchAlphas &alphas, std::size_t target, unsigned extra,
                                                  JoinPriceMemo *memo);
  std::expected<Tally, math::Error> tallyOfParts(const Realization &p, std::size_t k, unsigned extra, unsigned branches,
                                                 llvm::ArrayRef<Tally> parts, TallyValuation *valuation);
  // p's missing price at k where its leaf or its parts' kept prices settle it, kept on p; null where a part's is not
  // made yet.
  const std::optional<construct::MissingPrice> *missingPriceOfParts(const Realization &p, std::size_t k);
  // Consumes the matrix reader's answer once, including a cached unfinished answer, before exposing its value.
  std::optional<std::optional<construct::RMatrix>> matrixOf(saturate::ClassId c) {
    std::optional<MatrixAnswer> answer = matrices_.of(c);
    if (!answer) {
      return std::nullopt;
    }
    if (const auto *unfinished = std::get_if<NotFinished>(&*answer)) {
      outcome_.include(*unfinished);
    }
    if (auto *matrix = std::get_if<construct::RMatrix>(&*answer)) {
      return std::optional<construct::RMatrix>(std::move(*matrix));
    }
    return std::optional<construct::RMatrix>();
  }

  template <class Body>
  mlir::LogicalResult scoped(math::MeterAllowance &allowance, Body &&body, std::optional<math::Error> *cut) {
    std::optional<math::Error> refusal;
    const mlir::LogicalResult result = seeded_.queries->optionalWork(
        allowance,
        [&] {
          const mlir::LogicalResult answer = std::forward<Body>(body)();
          if (const auto &stopped = seeded_.queries->context().meter_refusal()) {
            outcome_.include(NotFinished::fromRefusal("candidate", *stopped));
          }
          return answer;
        },
        refusal);
    if (refusal && cut != nullptr) {
      *cut = *refusal;
    } else if (refusal) {
      dropped(*refusal);
    }
    return result;
  }

  mlir::LogicalResult candidates(saturate::ClassId c, std::vector<RealizationRef> &result);
  // The class c's frontier as run() prices a class: its candidates, an exploration class's as optional ones (cut where
  // the work left ends, the candidates made before the cut finished as a whole set is).
  mlir::LogicalResult priced(saturate::ClassId c, std::vector<RealizationRef> &set);
  // SelectionNodes.cpp: the class c's candidates from its e-node n, into `out`.
  mlir::LogicalResult nodeCandidates(saturate::ClassId c, saturate::NodeId n, Frontier &out);

  // A sum's private parts (SelectionParts.cpp). A class that is one binary + node, read by one binary + node of
  // another class and by nothing else, is a partial sum of the sum that node belongs to: (a + (b + (c + d))) holds
  // (b + (c + d)) and (c + d) so. Matrix distribution leaves a sum in the nesting it met, so a nested sum arrives as
  // such a tree where a written one arrives as one node; priced as classes of their own, the parts of d sums of up to
  // d summands are d^2/2 classes, each joined in full. They are priced where the sum's top node is priced instead, the
  // innermost first, and a part's members that a complete candidate of the top's class dominates in every completion
  // (boundedOut, with each summand's depth in the tree as it stands) are left out of the joins above it, as an n-ary
  // sum's partial sums are (SelectionBound.cpp). Those pruned sets are the sum's own (partsJoined_). Whatever else asks
  // for a part's frontier is given the class's whole one, priced then as every class is (frontier): no reader sees a
  // pruned set but the joins the bound is proved for.
  //
  // A scale by a number of magnitude 1 (a sign, -1 · (b + c), as a difference is written) stands between a sum and
  // its tail without changing what the bound reads: its realization's α is its body's, and it only adds gates (a
  // global phase, a phase under a control). So such a scale, read by a sum's node or by another such scale, is part of
  // the tree as well, and the sum below it too: a - (b - (c - d)) is bounded as a + (b + (c + d)) is. A scale of
  // another magnitude ends the tree (the bound would have to scale the completions' α).
  [[nodiscard]] bool isPrivatePart(saturate::ClassId c) const {
    return privateParts_.contains(seeded_.graph->find(c).value);
  }
  void findPrivateParts();
  // Prices the private parts below the + node e, into partsJoined_: called where e is priced, with `out` its class's
  // complete candidates so far.
  mlir::LogicalResult priceParts(const saturate::ENode &e, const Frontier &out);
  // The private part c's whole frontier and those of the parts below it, into frontiers_, as run() prices classes.
  mlir::LogicalResult priceWhole(saturate::ClassId c);
  // What a + node's join reads of its child k: a private part's set for the joins, any other class's frontier.
  [[nodiscard]] const std::vector<RealizationRef> &joined(saturate::ClassId k) const;
  // SelectionThin.cpp: `set` (the class c's, or a partial set of one of its sums) past Budget::candidates_per_class
  // candidates, thinned to at most it: an unfinished search, c among thinned_.
  mlir::LogicalResult thin(std::vector<RealizationRef> &set, saturate::ClassId c);
  mlir::FailureOr<bool> strictlyDominatesLowerBound(const Frontier &incumbents, math::XId alpha,
                                                    const Inventory &lower);
  // SelectionBound.cpp: an n-ary sum's partial sums bounded by the class's complete candidates. Its
  // parts' depths in the balanced tree of binary LCUs, and per target each part's least α (its members' enclosures'
  // lower ends), T, R and Cliffords (each under the part's depth: its LCU controls) and ancillas, and whether it has an
  // efficient member; none where a member's α is 0 by its form (the LCU then drops the part, and the tree's shape is
  // not the one bounded), or a value is past a budget, found by lowering or without an enclosure.
  struct SumBounds {
    struct Least {
      math::Dyadic alpha;
      // its members' least α exactly, where each member's α is a number there: an enclosure's ends stand apart from a
      // number of more digits than its precision, so two sums equal exactly would not be read as at most one another
      std::optional<math::Rational> exactAlpha;
      math::OpenInteger t;
      math::OpenInteger r;
      math::OpenInteger cliffords;
      math::OpenInteger ancillas;
    };
    std::vector<unsigned> depth;           // per part
    std::vector<std::vector<Least>> least; // per target, per part
    // per target, where every part has an exact least α: those of the parts before each part, summed (one more entry
    // than the parts: the last is every part's), so that the parts outside a range are two sums' difference
    std::vector<std::optional<std::vector<math::Rational>>> exactAlphaBefore;
    std::vector<bool> efficient; // per part
    bool square = false;         // a square sum: each level a branch of the parts' tolerant flags
  };
  // Whether every target has each of `parts`' values as a bound reads them: none past a budget there, none open (a
  // bound found by lowering), each with α's enclosure; false where there is no target. A bound of a sum one of whose
  // parts is not so would not order it as the frontier does: sumBounds, boundedOut, dominatedByBounds and othersOf's
  // wholes read none.
  mlir::FailureOr<bool> boundable(llvm::ArrayRef<RealizationRef> parts);
  // `depth` each part's depth in the tree of binary LCUs, the balanced tree's where empty.
  mlir::FailureOr<std::optional<SumBounds>> sumBounds(const std::vector<const std::vector<RealizationRef> *> &kids,
                                                      bool square, std::vector<unsigned> depth = {});
  // Whether a complete candidate of the class dominates every completion of `partial`, the sum of the parts lo to hi
  // at depth `depth`: at each target its α, T, R, Cliffords (where the cost model counts them) and qubits at most the
  // completions' lower bounds (P's own under its depth, each other part's least, the tree's branch qubits), and
  // efficient where a completion can be.
  mlir::FailureOr<bool> boundedOut(const RealizationRef &partial, std::size_t lo, std::size_t hi, unsigned depth,
                                   const SumBounds &bounds, const std::vector<RealizationRef> &complete);
  // Whether a member of `set` dominates every value the LCU `candidate` of two priced parts can price at, by lower
  // bounds from its parts' values alone (SelectionBound.cpp), so that it need not be priced: the frontier filter would
  // leave it out.
  mlir::FailureOr<bool> dominatedByBounds(const Frontier &set, const RealizationRef &candidate);
  // SelectionLeaves.cpp: the leaves at the comprehension `piece` of class c, built once a piece and class (the baseline
  // asks again for the pieces the classes' candidates had), each construction's match an optional candidate.
  mlir::LogicalResult leaves(saturate::ClassId c, normalize::TermId piece, Frontier &out);
  mlir::LogicalResult buildLeaves(saturate::ClassId c, normalize::TermId piece, Frontier &out);
  // The same file: the leaves of the diagonal `d` under env by the catalogue's constructions, or the per-value loader's
  // where none builds it (MatchContext::loads).
  mlir::FailureOr<std::vector<construct::ChildCircuit>> loads(const normalize::Term &d, const normalize::Env &env,
                                                              construct::LoaderOffers offers);
  // The candidates of the scale `term` of class c over its body's (Scaled.cpp).
  mlir::LogicalResult scaled(saturate::ClassId c, const normalize::Term &term, llvm::ArrayRef<RealizationRef> bodies,
                             Frontier &out);
  // The baseline at the term t under env (SelectionBaseline.cpp), made once a term and class: a term that several
  // operands share, the chain X_{k+1} = X_k + 2·X_k, is selected once, not 2^depth times.
  mlir::FailureOr<RealizationRef> baseline(normalize::TermId t, const normalize::Env &env);
  // baseline's step on the shared frames, and the realization as written (a term's operands' baselines combined):
  // terms nest as deep as the program.
  Traversal<mlir::FailureOr<RealizationRef>> baselineStep(normalize::TermId t, const normalize::Env &env);
  Traversal<mlir::FailureOr<RealizationRef>> writtenStep(normalize::TermId t, const normalize::Env &env);
  // SelectionFused.cpp: a summand as rank one (none where it is not one), and the fused sum's candidates at the sum e.
  // A summand's rank-one summands, [s ·] [L @] J [@ R]: each side's diagonal pieces, one per component, for each term
  // of its weights multiplied out (`spreadAt` none: a side of one component whole, one of several over every sum; a
  // place: each side over its sum of that place alone, the others kept); and the most sums a side has.
  using Pieces = std::vector<std::optional<normalize::TermId>>;
  struct RankOneReading {
    std::vector<construct::RankOneSummand> summands;
    std::size_t sums = 0;
    bool sumsOnSeparateComponents = false;
  };
  mlir::FailureOr<RankOneReading> rankOne(normalize::TermId summand, const normalize::Env &env,
                                          std::optional<std::size_t> spreadAt = std::nullopt,
                                          bool needSumCounts = false);
  using RankOneAlternatives = std::vector<std::vector<construct::RankOneSummand>>;
  mlir::FailureOr<std::shared_ptr<const RankOneAlternatives>> rankOneAlternatives(saturate::ClassId c,
                                                                                  const normalize::Env &env);
  mlir::LogicalResult fuseAlternatives(saturate::ClassId c, normalize::TermId term, MatrixType type,
                                       llvm::ArrayRef<saturate::Summand> classes, Frontier &out);
  // A side's pieces (none where it is no ⊗ of diagonals) and its sums; spread: a diagonal over k components so.
  struct SideReading {
    std::optional<std::vector<Pieces>> pieces;
    std::size_t sums = 0;
    bool sumsOnSeparateComponents = false;
  };
  mlir::FailureOr<SideReading> sideTerms(std::optional<normalize::TermId> side, std::size_t components,
                                         const normalize::Env &env, std::optional<std::size_t> at, bool needSumCounts);
  mlir::FailureOr<std::optional<std::vector<Pieces>>> spread(normalize::TermId diagonal, std::size_t k,
                                                             const normalize::Env &env, std::optional<std::size_t> at);
  mlir::FailureOr<std::optional<std::vector<Pieces>>>
  spreadOnce(normalize::TermId diagonal, std::size_t k, const normalize::Env &env, std::optional<std::size_t> at);
  // The fused sum's candidates of these rank-one summands (its middles), each joined to the other summands `rest`
  // (othersOf, withOthers).
  mlir::LogicalResult fuseInto(saturate::ClassId c, normalize::TermId term, MatrixType type,
                               const std::vector<construct::RankOneSummand> &summands,
                               llvm::ArrayRef<saturate::Summand> rest, Frontier &out, bool *priced = nullptr);
  mlir::LogicalResult fused(saturate::ClassId c, const saturate::ENode &e, Frontier &out);
  // The fused sum at a product: its rank-one summands, a side of one component multiplied out over each of its sums.
  mlir::LogicalResult fusedProduct(saturate::ClassId c, const saturate::ENode &e, Frontier &out);
  // SelectionSums.cpp: the sum e's summands, nested sums flattened, each class once with its copies (nullopt on a
  // cycle); the candidates of the summands `rest` summed, a summand of several copies scaled by them (nullopt where one
  // is not priced yet, none where rest is empty), built once for every candidate of the other summands (a fused sum's
  // middles, the blocks' forms); and each of `wholes` summed to them.
  std::optional<std::vector<saturate::Summand>> summandClasses(saturate::ClassId c, const saturate::ENode &e);
  // With `complete` (the class's candidates so far), a partial sum no completion of which by one of `wholes` can enter
  // the frontier (boundedOut over the tree ((s₀ + s₁) + ⋯) + s_(n−1) alone, which a whole only adds to, or drops out of
  // where its α is 0) is left out, and such a set is not kept for another caller.
  mlir::FailureOr<std::optional<std::vector<RealizationRef>>> othersOf(saturate::ClassId c, MatrixType type,
                                                                       llvm::ArrayRef<saturate::Summand> rest,
                                                                       llvm::ArrayRef<RealizationRef> wholes = {},
                                                                       const Frontier *complete = nullptr);
  mlir::LogicalResult withOthers(saturate::ClassId c, MatrixType type, llvm::ArrayRef<RealizationRef> wholes,
                                 const std::optional<std::vector<RealizationRef>> &others, Frontier &out);
  // SelectionAnchored.cpp: the anchored family (Construct/Anchored.h) at the node e (a comprehension with a sum for its
  // body, a Σ, or a sum of terms): its leaves, where its monomials sum over one tuple of indices.
  mlir::LogicalResult anchoredFamily(saturate::ClassId c, const saturate::ENode &e, Frontier &out);
  // SelectionSymbol.cpp: the symbol route (Construct/SymbolConstruction.h) at the sum e of class c, where the class is
  // a periodic stencil on Range 2^n with rational coefficients at the consts: the leaf of its circulant, none where it
  // is not one.
  mlir::LogicalResult symbol(saturate::ClassId c, const saturate::ENode &e, Frontier &out);
  // SelectionWeighted.cpp: the candidates of the sum e (of class c, the term `term`) with its body's scale as a state.
  mlir::LogicalResult weighted(saturate::ClassId c, const saturate::ENode &e, const normalize::Term &term,
                               Frontier &out);
  // SelectionBlocks.cpp: the weighted blocks of the sum e.
  mlir::LogicalResult blocks(saturate::ClassId c, const saturate::ENode &e, Frontier &out);
  // SelectionExclusive.cpp: the exclusive shifts (Construct/ExclusiveShiftsConstruction.h) among the sum e's summands.
  mlir::LogicalResult exclusive(saturate::ClassId c, const saturate::ENode &e, Frontier &out);
  // SelectionBlocksRead.cpp: the class k's matrix on Range L × Range L (L ≥ 2) as its nonzero entries, at most L of
  // them (none where it is not one, or has more); nullopt after a diagnostic. A unit E(r, s) is one entry of value 1.
  struct BlockEntry {
    unsigned row = 0;
    unsigned col = 0;
    math::Rational value;
  };
  std::optional<std::vector<BlockEntry>> blockEntries(saturate::ClassId k);
  // The class k as [c ·] E ⊗ X (E the leftmost factor, the nested ⊗ on the left looked through) through any of its
  // nodes, else as X ⊗ E (the last factor), a term per entry of E (empty where it is neither).
  std::optional<std::vector<BlockTerm>> blockTerm(saturate::ClassId k);
  // The Schur weights of the pairs (rows[k], cols[k]) with the blocks' α `alphas` (numbers, at the targets' consts);
  // nullopt where one reads a parameter, has no enclosure or the test is refused; failure() after a diagnostic.
  mlir::FailureOr<std::optional<Weighted>> weigh(unsigned levels, const std::vector<unsigned> &rows,
                                                 const std::vector<unsigned> &cols,
                                                 const std::vector<math::XId> &alphas);
  // SumReading.cpp: the class k as a sum of ⊗'s (a + node whose summands each have a ⊗ node, nested sums
  // flattened), their factors; nullopt where it is not.
  std::optional<std::vector<std::vector<saturate::ClassId>>> productSummands(saturate::ClassId k);
  // A part's member for the blocks: the least α (policy 0), or the least α·cost (policy 1, the cost model's: α·(T + R)
  // by default), ties by the qubits; null where the set is empty.
  mlir::FailureOr<RealizationRef> blockMember(const std::vector<RealizationRef> &set, int policy);
  // SelectionAssembly.cpp: the zero summand at the product e, where its middle factor p is I ⊗ … ⊗ k (or Φ ⊗ k, Φ a
  // phase field: two-phase assembly) and the others translation maps; SelectionAssembled.cpp: its candidates,
  // k's extents, the phase field and the outer factors' maps given.
  mlir::LogicalResult assembly(saturate::ClassId c, const saturate::ENode &e, Frontier &out);
  // The assembly's pattern at the e-node mid (its local block of `extents`) through the outer maps
  // (SelectionAssembled.cpp): nullopt where it is none (k past what dense builds or not a block of rationals, a sum
  // under two moduli), failure() after a diagnostic.
  mlir::FailureOr<std::optional<AssemblyPattern>>
  assemblyPattern(saturate::NodeId mid, const std::vector<math::Integer> &extents,
                  const std::vector<std::vector<TranslationMap>> &left,
                  const std::vector<std::vector<TranslationMap>> &right);
  mlir::FailureOr<bool> assembled(saturate::ClassId c, const std::vector<saturate::ClassId> &factors, std::size_t p,
                                  saturate::NodeId mid, const std::vector<math::Integer> &extents,
                                  const std::optional<construct::PhaseField> &phase,
                                  const std::vector<std::vector<TranslationMap>> &left,
                                  const std::vector<std::vector<TranslationMap>> &right, Frontier &out);
  // The assembled product as the assembly's header writes it (Construct/AssemblyConstruction.h): the factors'
  // frontiers multiplied in the order of the header's circuit, with `middle` in place of the factor p, each member's
  // subnormalization the header's; kept into `out`.
  mlir::FailureOr<bool> assembledByHeader(saturate::ClassId c, const std::vector<saturate::ClassId> &factors,
                                          std::size_t p, const RealizationRef &middle, Frontier &out);
  // The product of the outer factors' frontiers with `middle` in place of the factor p, kept into `out`; a factor in
  // `instead` takes the members given there (the tight gathers of free boundaries) in place of its frontier.
  mlir::FailureOr<bool> assembledProduct(saturate::ClassId c, const std::vector<saturate::ClassId> &factors,
                                         std::size_t p, const RealizationRef &middle, Frontier &out,
                                         const std::map<std::size_t, std::vector<RealizationRef>> &instead = {});
  // SelectionBoundary.cpp: the same product with free boundaries (a plain map or a mask among the outer factors'),
  // one zero summand a class of element (the sides of the grid it touches), solved once a regime the targets fall in
  // (SelectionBoundaryRegime.cpp: each free extent at min(m, m₀)), the middle Construct/Boundary.h's.
  // The product's site, and its free boundaries' grid: the element components the grid is free in, their
  // parameters, and m₀ by parameter.
  struct ProductSite {
    saturate::ClassId c;
    const std::vector<saturate::ClassId> &factors;
    std::size_t p;
    saturate::NodeId mid;
    const std::vector<math::Integer> &extents;
    const std::vector<std::vector<TranslationMap>> &left; // the factors before p's maps, then after it
    const std::vector<std::vector<TranslationMap>> &right;
    const std::vector<saturate::NodeId> &nodes; // per outer factor, the node its maps were read from (p's: mid)
  };
  mlir::FailureOr<bool> boundaryAssembled(const ProductSite &site, Frontier &out);
  struct BoundaryGrid {
    std::vector<std::size_t> free;
    std::vector<std::string> names;
    std::map<std::string, math::Integer> threshold;
  };
  // SelectionBoundaryTight.cpp: the outer factors with a plain gather of a box cell, each as kron(tight gather, its
  // other parts' best members), read from the node its maps were (the site's), and the corners' offset bits (the same
  // in every one); nullopt where a factor's gather is not tight, two differ, or a side of p has none (D^−½ on one side
  // only is no factorization: the classes then keep the padded gather).
  struct TightFrame {
    std::map<std::size_t, std::vector<RealizationRef>> factors;
    std::vector<std::size_t> bits;
  };
  mlir::FailureOr<std::optional<TightFrame>> tightFrame(const ProductSite &site);
  // SelectionBoundaryRegime.cpp: the classes' middle at one regime (each parameter's value there), in the product;
  // `frame` the site's tight frame, if any.
  mlir::FailureOr<bool> boundaryRegime(const ProductSite &site, const AssemblyPattern &pattern,
                                       const BoundaryGrid &grid, const std::map<std::string, math::Integer> &regime,
                                       const std::optional<TightFrame> &frame, Frontier &out);
  // Its middle at the class c (the e-node mid): I ⊗ … ⊗ dense(k + Z), the block `kz` given; or the phases' select
  // (Phases.h) on the `elements` components and k's, each core of E_p·k + Z at Z's bound. None where a core is not
  // built.
  mlir::FailureOr<std::optional<RealizationRef>> identitiesMiddle(saturate::ClassId c, saturate::NodeId mid,
                                                                  const std::vector<math::Integer> &extents,
                                                                  const construct::RMatrix &kz);
  mlir::FailureOr<std::optional<RealizationRef>> phasesMiddle(saturate::ClassId c, saturate::NodeId mid,
                                                              const std::vector<math::Integer> &extents,
                                                              std::size_t elements, const construct::PhaseField &phase,
                                                              const construct::RMatrix &k,
                                                              const math::ZeroSummand &zero);
  // SelectionCompressed.cpp: compression and symmetry split at the class c (a matrix on a parameter-free square
  // shape): its scalar part from its sums, and the leaf of Compression.h; whether it built one.
  mlir::FailureOr<bool> compressed(saturate::ClassId c, Frontier &out);
  // The class's extents where its type is a matrix on one parameter-free square shape whose N² entries are within one
  // value's nodes (compression's and the coupling's condition); an empty optional otherwise, nullopt after a
  // diagnostic.
  std::optional<std::optional<std::vector<math::Integer>>> squareExtents(saturate::ClassId c);
  // SelectionCoupled.cpp: X = D + E at the root or a site block, each summand class as E, as a coupling on a reducing
  // subspace of D (Construct/Coupled.h), one candidate a candidate of the others' sum.
  mlir::LogicalResult couplings(saturate::ClassId c, Frontier &out);
  // The classes that are a parameter-free factor of a Kronecker product with a parametric one (siteBlocks_).
  mlir::LogicalResult findSiteBlocks();
  mlir::LogicalResult findCouplingSummands();
  // The same file: dense at the class c, on parameter-free shapes, a class with no comprehension (whose match is
  // dense's own), its matrix evaluated: a class created in exploration, or a sum compression did not build
  // (`compressedBuilt`).
  mlir::LogicalResult densed(saturate::ClassId c, bool compressedBuilt, Frontier &out);
  // A shape's extents where they are integers; an empty optional on a parametric shape; nullopt after a diagnostic.
  std::optional<std::optional<std::vector<math::Integer>>> fixedExtents(ShapeType shape);
  // A headline rule over `set` (`cost` false: the least α, ties by the model's cost; true: the least α·cost, ties by
  // α), among those certified efficient, or among all; a member is chosen over another only where its order is proved,
  // and `unproved`, where given, gets those whose order against the one chosen is not.
  mlir::FailureOr<RealizationRef> best(const std::vector<RealizationRef> &set, bool cost,
                                       std::vector<RealizationRef> *unproved = nullptr);
  // Why no result of the root is priced at any target size (Values::HowPriced::nowhere for each), or none where one is:
  // the first reason a budget gave, which names the setting to raise; else, where only the routes' own reasons stopped
  // them (an exclusion at the size, an undecided premise), the first result's at the first size, which names none.
  struct NoResultPriced {
    std::string reason;
    bool stoppedByBudget = false;
  };
  mlir::FailureOr<std::optional<NoResultPriced>> whyNoResultIsPriced();
  // p into `set` unless a member dominates it, the members it dominates out; failure() where p is (a diagnostic). A
  // further member the compilation cannot compare or keep is cut (offered).
  mlir::LogicalResult keep(Frontier &set, mlir::FailureOr<RealizationRef> made);
  // The members of `set` indexed (once, counted in the filter's work): a set made some other way becomes a Frontier,
  // each member after the first kept as offered says.
  mlir::FailureOr<Frontier> adopt(std::vector<RealizationRef> set);
  // A member offered to a frontier (keep, adopt): `offer` compares it with the members and pays for keeping it
  // (Skyline::pay), before the frontier changes. A frontier's first member is selection's own work, refused where the
  // work in force refuses it (a refusal recorded during `offer` read at its end): selection keeps a realization of
  // every class it reaches, and so stays total. A further member is a candidate: `offer` runs in the enclosing work
  // with its refusals its own (math::ScopeKind::pricing), so that where the compilation cannot compare it or keep it,
  // that member is cut and reported as every cut candidate is, the frontier stays as it was, and the work left goes
  // to what comes after. False where the member was cut.
  mlir::FailureOr<bool> offered(bool first, llvm::function_ref<mlir::LogicalResult()> offer);
  // The members a join hands on (to the next join, or to the class's frontier): its working set's (JoinSet,
  // Frontier.h), thinned to the class budget (thin), narrowed by `narrow` where given (a sum's bounds), then each paid
  // for as storage the compilation keeps as it outlives the join (payForKeeping: the realizations it keeps first, and
  // its place in the set). What the join dropped was never paid for: it is bounded by the join's operands. The set's
  // first member is offered as a frontier's first is, a further one as a candidate (offered): where the compilation
  // cannot keep it, it is cut and reported, and the join hands on the rest.
  mlir::FailureOr<std::vector<RealizationRef>>
  handOn(JoinSet &&made, saturate::ClassId c,
         llvm::function_ref<mlir::LogicalResult(std::vector<RealizationRef> &)> narrow = {});
  mlir::FailureOr<bool> dominates(const RealizationRef &a, const RealizationRef &b);
  // For an exact standalone tie, whether the new candidate is cheaper under one control.
  mlir::FailureOr<bool> preferControlledPrice(const Realization &candidate, const Values &candidateValues,
                                              const Realization &incumbent, const Values &incumbentValues);
  // Whether a frontier keeps a and drops b: a dominates b, except where the two tie (each dominates the other) and b's
  // counts claim more than a's (countsClaimMore). Of two candidates equal in every judged cost and claim, the first
  // found stays (SelectionFrontier.cpp).
  mlir::FailureOr<bool> covers(const RealizationRef &a, const RealizationRef &b);
  // Whether r's counts are its circuit's own at size k (CountClaim.h): Values::countsAreExact, read with its prices
  // there (a result not priced, or with no values at k, claims no exact count). The report and lowering read the same.
  [[nodiscard]] static bool countsAreExact(const Realization &r, std::size_t k);
  // Whether p's counts claim more than q's: exact at the first size (targetOrder) where their claims differ. The
  // ladder puts exact counts before upper bounds among results equal in α, α·cost and qubits, in every place
  // that chooses between such results (the frontiers, the per-size projection, the headlines). A node's claim is
  // exact only where all its parts' are (CountClaim::jointly), so keeping the part that claims more never weakens a
  // whole that holds it, in any context.
  bool countsClaimMore(const Realization &p, const Realization &q);
  // Whether a is at least as good as b at size k alone (dominates() is this at every size b has values at): a size's
  // own view of a frontier (frontierAtSize). A comparison the size's guard cut is not proved, and is not recorded as a
  // cut of selection's (selection made no choice by it).
  mlir::FailureOr<bool> dominatesAt(const RealizationRef &a, const RealizationRef &b, std::size_t k);
  // How a (values p) compares with b (values q) at size k: at least as good (yes), not (no), or no order there (q
  // has no values at k); and the guard's cut, where the exact comparison was stopped (then no). A candidate b for a
  // coupling's rest (couplingSummands_) is also compared by the permanent ancillas the two hold at k.
  enum class SizeOrder : std::uint8_t { yes, no, unordered };
  struct SizeComparison {
    SizeOrder atLeast;
    std::optional<math::Error> cut;
    static SizeComparison of(SizeOrder order) { return {.atLeast = order, .cut = std::nullopt}; }
  };
  mlir::FailureOr<SizeComparison> compareAt(const RealizationRef &a, const RealizationRef &b, const Values &p,
                                            const Values &q, std::size_t k);
  // Whether `after` holds a member no member of `before` dominates: a frontier priced again that gained.
  mlir::FailureOr<bool> improves(const std::vector<RealizationRef> &before, const std::vector<RealizationRef> &after);

  saturate::Seeded &seeded_;
  Combine &combine_;
  construct::MatchContext &match_;
  compile::TargetSet sizes_;
  // sizes_'s Names as the request lists them: selection's per-size arrays are read by place (they move to TargetValues
  // in a step of their own)
  const std::vector<math::Names> &targets_;
  std::vector<std::size_t> targetOrder_;
  ClassMatrices matrices_;       // the classes' matrices (SelectionCompressed.cpp)
  std::vector<CountMemo> memos_; // per target: the counts' and the angles' values there (values())
  // per target, the α values priced (interned()), each its value's first expression: while every one is a number, the
  // numbers, each once (each the one expression of its value); from the first other value on, the values kept in their
  // order by value where the comparisons placing them were decided, and apart where one was not (ValueOrder.h)
  struct Interned {
    // the order by value, as math decides it exactly (a number with a number by their digits, no difference built),
    // none where it does not decide it; and equality, decided
    struct ByValue {
      math::ExactExprs *exact;
      std::optional<bool> operator()(math::XId a, math::XId b) const;
    };
    struct Same {
      math::ExactExprs *exact;
      bool operator()(math::XId a, math::XId b) const { return exact->equals(a, b) == math::Truth::yes; }
    };
    explicit Interned(math::ExactExprs &x) : values(ByValue{&x}, Same{&x}) {}
    // an id in the vector and in the set beside it (Support/KeptWords.h)
    static constexpr std::uint64_t kNumberWords = 2 * kKeptWords<std::uint32_t>;
    llvm::SetVector<std::uint32_t> numbers;
    bool ordering = false; // set by the first value that is not a number: `numbers` was then kept in `values`
    ValueOrder<math::XId, ByValue, Same> values;
  };
  std::vector<std::unique_ptr<Interned>> interned_;
  Scalars scalars_; // the classes' scalar parts
  std::vector<const construct::Construction *> catalogue_;
  std::vector<const construct::Construction *> fallbacks_;
  std::map<std::uint32_t, std::vector<RealizationRef>> frontiers_;
  std::set<std::uint32_t> privateParts_;                             // found once, before the first class
  std::map<std::uint32_t, std::vector<RealizationRef>> partsJoined_; // a private part's members for its sum's joins
  bool pricingWholeParts_ = false; // while priceWhole runs: a part's own join reads the whole frontiers below it
  bool wholePartFailed_ =
      false; // a whole frontier asked for inside frontier() could not be priced (its diagnostic is out)
  std::map<std::pair<std::uint32_t, std::uint32_t>, RealizationRef> baselines_;           // by term and class
  std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<RealizationRef>> leaves_; // by piece and class
  // Each fallback's leaf for an equivalent guarded entry in one class, by class, guarded support and fallback. Other
  // constructions still read each written form.
  using GuardedLeafKey = std::tuple<std::uint32_t, std::uint32_t, const construct::Construction *>;
  std::map<GuardedLeafKey, RealizationRef> guardedFallbacks_;
  // othersOf's partial sums, by class, type and their summands' classes and copies in their order
  std::map<std::tuple<std::uint32_t, const void *, std::vector<std::pair<std::uint32_t, math::Integer>>>,
           std::vector<RealizationRef>>
      others_;
  std::map<std::uint32_t, std::vector<BlockEntry>> blockEntries_; // by class (blockEntries)
  // The distinct rank-one readings of each class outside a family.
  llvm::DenseMap<std::uint32_t, std::shared_ptr<const RankOneAlternatives>> rankOneAlternatives_;
  construct::FusedDataCache fusedData_;
  struct PricedFusedInput {
    MatrixType type;
    std::vector<construct::RankOneSummand> summands;
    std::vector<construct::Leaf> leaves;
  };
  llvm::DenseMap<llvm::hash_code, llvm::SmallVector<PricedFusedInput, 1>> pricedFusedInputs_;
  llvm::DenseMap<MatrixType, bool> fixedFusedShapes_;
  // spread's pieces, by side and the sum it multiplies out over (none: every sum)
  std::map<std::pair<std::uint32_t, std::optional<std::size_t>>, std::optional<std::vector<Pieces>>> spreads_;
  // Classes whose candidates can supply the rest of a coupling at the root or a fixed site block.
  std::set<std::uint32_t> couplingSummands_;
  // squareExtents' established structural nonmatches, shared by compression and coupling. This records proofs,
  // never resource refusals, without another shape query or a change to matrix-cache reuse.
  std::set<std::uint32_t> squareNonmatches_;
  std::set<std::uint32_t> siteBlocks_; // I_G ⊗ block's block: the two-sided compression (c = 0) is tried there too
  SearchOutcome outcome_;
  std::uint64_t passes_ = 0;           // run's passes over cyclic components past the first
  math::SaturatingCount joinPairs_{0}; // joinPairs's sum, as made
  std::vector<std::uint32_t> thinned_; // thin's classes
  SizeGuards sizeGuards_;              // the sizes' work (atSize, certifyAtSize)
};

} // namespace marble::select
