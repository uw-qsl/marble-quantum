#pragma once

// A realization is a candidate circuit for an e-graph class: construction leaves joined by the combinators,
// p ::= c⟨M⟩ | p @ p | p ⊗ p | p + p | Σ x:σ. p | ⊕ x:σ. p. Each node records the class it realizes, its α and its
// gates (Inventory.h) as expressions in the parameters, and whether it is certified efficient. Nodes are shared: a
// node is a candidate of its class, used by every parent that chose it.

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "Construct/Construction.h"
#include "Saturate/EGraph.h"
#include "Support/KeptWords.h"
#include "marble/math/BudgetStops.h"
#include "marble/math/Dyadic.h"
#include "marble/math/TraversalRelease.h"

namespace marble::math {
class Context;
} // namespace marble::math
namespace marble::construct {
struct StatePlan;
struct Coupling;
} // namespace marble::construct
namespace marble::construct::steps {
class StepList;
} // namespace marble::construct::steps

namespace marble::select {

// A value's certified enclosure, its ends exact (math::Dyadic: nothing rounded between its ball and the order the
// enclosures give): lo ≤ value ≤ hi. Two values whose enclosures are disjoint are ordered by them, at any magnitude;
// the exact comparison runs only where they overlap.
using Enclosure = std::pair<math::Dyadic, math::Dyadic>;
// A closed real value's enclosure, from its first finite ball (ExactExprs::real_ball); none where it has none.
std::optional<Enclosure> enclosureOf(math::ExactExprs &x, math::XId c);
// A count's enclosure: a written count's exact value at both ends; a count kept open, its ball's ends (−∞ and +∞
// where it has no finite ball). For an index that orders counts by intervals (exact_selection::PriceIndex).
Enclosure countEnclosure(math::ExactExprs &x, const math::OpenInteger &count);
// A count's place as a point, ordering counts as their values do, never more finely (a frontier index's key,
// Skyline.h): a written count below 2^kCountPlaceBits exactly; every count at or past it at +∞, a written one or one
// kept open and proved so (its digits are never written to place it); none for a count kept open and not proved so.
inline constexpr std::uint64_t kCountPlaceBits = 1024;
std::optional<math::Dyadic> countPlace(math::ExactExprs &x, const math::OpenInteger &count);

enum class Op : std::uint8_t { leaf, matmul, kron, add, sum, dsum, scale, blocks, coupled };

unsigned partControls(Op operation, unsigned extra);
unsigned partBranches(Op operation, MatrixType type, std::size_t part, unsigned branches);

// A candidate's costs at each target size: α as a closed expression, T, R, qubits, the gates its circuit writes (the
// lowering budget's measure) and the Cliffords of its Clifford+T expansion (Count.h) as integers.
struct Values {
  std::vector<math::XId> alpha;
  // each α's certified enclosure (enclosureOf), where it has one: two α whose enclosures are disjoint are ordered by
  // them, and the exact comparison runs only where they overlap
  std::vector<std::optional<Enclosure>> alphaBounds;
  std::vector<math::Integer> t;
  std::vector<math::Integer> r;
  std::vector<math::Integer> qubits;
  std::vector<math::Integer> gates;
  std::vector<math::Integer> cliffords;
  // An undecided angle costs one R in the tally. Keep the resulting bound if a
  // separately completed check proves a smaller rotation cost.
  enum class RotationCounts : std::uint8_t { decided, pending, upperBound };
  mutable std::vector<RotationCounts> rotationCounts;
  // The status at target k; a target past the list is a compiler fault (a pricing path forgot it), never `decided`.
  [[nodiscard]] std::expected<RotationCounts, math::Error> rotationCountsAt(std::size_t k) const;
  [[nodiscard]] std::expected<void, math::Error> keepRotationBound(std::size_t k) const;
  // per target: why its values are missing (a value past a budget there), else none; the values at such a target are
  // placeholders that nothing reads
  std::vector<std::optional<std::string>> past;
  // per target: only α was priced because the costs are past a budget there (a count of 2^(2^100) gates), so the
  // report still gives α; past[k] is then set, and alpha[k] holds α's value, read by dominance beside openCounts
  std::vector<bool> alphaOnly;
  // per target where only α was priced because a count reads a power too long to write out (8^n gates at n = 2^32):
  // the counts, each its digits or the expression that keeps its power open (math::OpenInteger), composed from the
  // parts' as the written sizes' are (Pricing.cpp). Dominance, the sums' bounds and the frontier's index order the
  // candidate by them as they order numbers, so a value too large to build is still a value and never keeps a
  // candidate the others dominate. nullopt where the counts are past another budget.
  struct Counts {
    math::OpenInteger t;
    math::OpenInteger r;
    math::OpenInteger qubits;
    math::OpenInteger gates;
    math::OpenInteger cliffords;
    // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
    static constexpr std::uint64_t kWords = 5 * kKeptWords<math::OpenInteger>;
  };
  std::vector<std::optional<Counts>> openCounts;
  // The counts at target k, where it is ordered(k): the written ones, or those of which one is kept open.
  [[nodiscard]] Counts countsAt(std::size_t k) const {
    return openCounts[k].has_value()
               ? *openCounts[k]
               : Counts{.t = t[k], .r = r[k], .qubits = qubits[k], .gates = gates[k], .cliffords = cliffords[k]};
  }
  // per target: whether the counts are the circuit's own there (CountClaim.h), read with the prices in the size's
  // scope; false where the size has no values. The one reading that the ties of the ladder (exact counts before upper
  // bounds), the report's countsAre and lowering's check of a written circuit all use, so no later scope can weaken it.
  std::vector<bool> countsAreExact;
  // per target where a conditional claim is not exact because reading it stopped at a limit: what stopped it, which the
  // report's pricing warning names with the setting to raise; no entry elsewhere
  std::map<std::size_t, math::BudgetStops::Causes> claimStops;
  // countsAreExact at target k: false where it has no entry there or no rotation-count status (no exact count is
  // claimed without either), and where an undecided angle's rotations were kept as their bound (rotationCounts), as
  // the report and lowering read it.
  [[nodiscard]] bool countsAreExactAt(std::size_t k) const {
    const std::expected<RotationCounts, math::Error> rotations = rotationCountsAt(k);
    return k < countsAreExact.size() && countsAreExact[k] && rotations && *rotations != RotationCounts::upperBound;
  }
  // Whether dominance can order this candidate at target k: its values, or α and its counts where they are open.
  [[nodiscard]] bool ordered(std::size_t k) const { return !past[k] || (alphaOnly[k] && openCounts[k].has_value()); }
  // α reads a bound found by lowering (a fallback with no bound by its form, or the diagonalization's sum over the
  // momenta): where the result's circuit is written, lowering supplies it, and the report says it was found so.
  // Provenance only: whether α is open at a size is `open`.
  bool found = false;
  // per target: α is open there (it reads a bound no lowering has given at that size). A fallback's open α ranks after
  // every known one (dominance, the headlines); the diagonalization's is `unordered`, its order against a known α
  // unknown (it may be the least), so it is dominated only by the same bound and a headline between it and another is
  // unproved.
  enum class Open : std::uint8_t { none, unordered, last };
  std::vector<Open> open;
  // Validate the per-target arrays before selection or lowering reads by target position.
  [[nodiscard]] std::expected<void, math::Error> checkTargets(std::size_t targets) const;
  // The closed α priced at this target, including when only its gate counts went past a budget.
  [[nodiscard]] std::optional<math::XId> pricedAlphaAt(std::size_t k) const {
    return open[k] == Open::none && (!past[k] || alphaOnly[k]) ? std::optional(alpha[k]) : std::nullopt;
  }
  // How far it was priced over the targets: its values at some target; else its α alone at some target (only its counts
  // went past a budget there); else at none, its pricing stopped at every target (or its route applying at none), with
  // no number to report. Ordered: the headlines' rule puts a result priced further first (SelectionHeadlines.cpp).
  enum class HowPriced : std::uint8_t { nowhere, alphaAlone, values };
  [[nodiscard]] HowPriced howPriced() const {
    HowPriced out = HowPriced::nowhere;
    for (std::size_t k = 0; k < past.size(); ++k) {
      if (!past[k]) {
        return HowPriced::values;
      }
      if (alphaOnly[k]) {
        out = HowPriced::alphaAlone;
      }
    }
    return out;
  }
  [[nodiscard]] bool anyOpen() const {
    return std::ranges::any_of(open, [](Open o) { return o != Open::none; });
  }
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords =
      kKeptWords<decltype(alpha)> + kKeptWords<decltype(alphaBounds)> + kKeptWords<decltype(t)> +
      kKeptWords<decltype(r)> + kKeptWords<decltype(qubits)> + kKeptWords<decltype(gates)> +
      kKeptWords<decltype(cliffords)> + kKeptWords<decltype(rotationCounts)> + kKeptWords<decltype(past)> +
      kKeptWords<decltype(alphaOnly)> + kKeptWords<decltype(openCounts)> + kKeptWords<decltype(countsAreExact)> +
      kKeptWords<decltype(claimStops)> + kKeptWords<decltype(found)> + kKeptWords<decltype(open)>;
  // The words of one target's entries in its arrays: α, its enclosure, T, R, qubits, gates and Cliffords, the
  // rotations' status, why it is past, whether only α was priced, the open counts, whether the counts are exact, and
  // whether α is open. An array added above is counted here.
  static constexpr std::uint64_t kTargetWords = kKeptWords<math::XId> + kKeptWords<std::optional<Enclosure>> +
                                                (kKeptWords<math::Integer> * 5) + kKeptWords<RotationCounts> +
                                                kKeptWords<std::optional<std::string>> + kKeptWords<bool> +
                                                kKeptWords<std::optional<Counts>> + kKeptWords<bool> + kKeptWords<Open>;
  // The words its arrays keep beside it (one entry a target in each, and a claim's stop where one is kept), charged
  // where a realization's values are kept (Selector::values).
  [[nodiscard]] std::uint64_t words() const {
    return (kTargetWords * alpha.size()) + (claimStops.size() * kTreeEntryWords<decltype(claimStops)::value_type>);
  }
};

// The first target size at which both have values; none where every size is past a budget for one of them.
inline std::optional<std::size_t> firstShared(const Values &a, const Values &b, llvm::ArrayRef<std::size_t> order) {
  for (const std::size_t k : order) {
    if (k < a.past.size() && k < b.past.size() && !a.past[k] && !b.past[k]) {
      return k;
    }
  }
  return std::nullopt;
}

// Qubits of a blocks node's data register: `width` qubits from qubit `start` (the lowest is 0), exact values in the
// sizes, evaluated where the node is written.
struct QubitSpan {
  math::XId start;
  math::XId width;
  friend bool operator==(const QubitSpan &, const QubitSpan &) = default;
};

// One step of a blocks node's own circuit around its parts, as a block family's header writes it
// (Select/CircuitSteps.h): under one code of the term register; under one of several codes, through a flag set
// before and cleared after; two spans of the data register swapped qubit by qubit; a constant added to the level
// register, modulo its size; part `part` from the span `first` into the span `second` followed by `third`, whose
// qubits it finds |0⟩; or the span `first` moved onto as many fresh qubits, which are postselected.
struct CircuitStep {
  enum class Kind : std::uint8_t { whenCode, whenOneOf, swap, add, part, discard };
  Kind kind = Kind::whenCode;
  std::vector<unsigned> codes;
  std::vector<CircuitStep> body;
  QubitSpan first;
  QubitSpan second;
  QubitSpan third;
  math::Integer shift{0};
  std::size_t part = 0;
  bool lowest = false; // a part a layout brought to the lowest units (the report's "piece")
  friend bool operator==(const CircuitStep &, const CircuitStep &) = default;
};

// The weighted blocks of Σ_k E(r_k, s_k) ⊗ X_k (Blocks.h): the parts are the X_k, in the order of the pairs. In the
// shared form (a header's steps, Construct/SharedBlocks.h) the codes are the header's summands and each part serves
// the codes of the steps it runs under. Held by value in a blocks node, empty in the others.
struct Blocks {
  std::vector<unsigned> rows;                    // r_k: the code's row level
  std::vector<unsigned> cols;                    // s_k: the code's column level
  unsigned levelWidth = 0;                       // w(L): the level register's qubits
  unsigned termWidth = 0;                        // w(K + 2): the term register's qubits
  math::XId alpha;                               // A
  math::XId carries;                             // the level adders' peak temporaries
  std::vector<std::vector<math::XId>> prepare;   // the right preparation's multiplexed angles, level by level
  std::vector<std::vector<math::XId>> unprepare; // the left preparation's (applied inverted)
  bool low = false;                              // the level register is the lowest component (X_k ⊗ E(r_k, s_k))
  // the shared form: the steps between the two preparations, on a data register of Realization::register_ qubits
  bool shared = false;
  std::vector<CircuitStep> steps;
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords =
      kKeptWords<decltype(rows)> + kKeptWords<decltype(cols)> + kKeptWords<decltype(levelWidth)> +
      kKeptWords<decltype(termWidth)> + kKeptWords<decltype(alpha)> + kKeptWords<decltype(carries)> +
      kKeptWords<decltype(prepare)> + kKeptWords<decltype(unprepare)> + kKeptWords<decltype(low)> +
      kKeptWords<decltype(shared)> + kKeptWords<decltype(steps)>;
};

// The part steps of `steps` in the order the circuit runs them, each with the codes of the steps it runs under.
struct PartUse {
  const CircuitStep *step = nullptr;
  std::vector<unsigned> codes;
};
std::vector<PartUse> partUses(const std::vector<CircuitStep> &steps);
// Each step of `steps` and of the bodies within, in the order the circuit runs them, with its depth (0 in `steps`).
template <class Visit> void forEachStep(const std::vector<CircuitStep> &steps, Visit &&visit) {
  struct Open {
    const std::vector<CircuitStep> *list;
    std::size_t next;
    unsigned depth;
  };
  std::vector<Open> open{Open{.list = &steps, .next = 0, .depth = 0}};
  while (!open.empty()) {
    if (open.back().next == open.back().list->size()) {
      open.pop_back();
      continue;
    }
    const CircuitStep &step = (*open.back().list)[open.back().next++];
    const unsigned depth = open.back().depth;
    visit(step, depth);
    if (!step.body.empty()) {
      open.push_back(Open{.list = &step.body, .next = 0, .depth = depth + 1});
    }
  }
}
// Whether the step writes a gate: a control around nothing, a discard of no span and a shift by a multiple of the
// level register's size write none.
bool stepWrites(const CircuitStep &step, unsigned levelWidth);

// A candidate's creation number, from a counter that only grows. The frontier's index (Skyline.h) breaks ties between
// equal lower ends by it rather than by address, so what is kept never depends on where the heap put a candidate. (A
// report uses the canonical order, Order.h.) Not copyable: a copy of a realization would carry the number of the one
// it copies, and two candidates would tie.
inline std::uint64_t nextSerial() {
  static std::atomic<std::uint64_t> counter{0};
  return ++counter;
}
struct CreationNumber {
  std::uint64_t value = nextSerial();
  CreationNumber() = default;
  CreationNumber(const CreationNumber &) = delete;
  CreationNumber &operator=(const CreationNumber &) = delete;
  CreationNumber(CreationNumber &&) = delete; // a moved-from realization would share the number
  CreationNumber &operator=(CreationNumber &&) = delete;
  ~CreationNumber() = default;
  static constexpr std::uint64_t kWords = 1; // its value, where it is kept (Support/KeptWords.h)
};

// What a realization holds beside its parts, as the order of candidates that tie on every price reads it
// (SelectionContent.h): its plain fields as one text, with a mark where it holds a type, an exact value or a formula,
// and those as they are, in the order they are written, each with the place of its mark in the text.
struct LocalContent {
  struct Kept {
    std::size_t place = 0;
    std::variant<mlir::Type, math::XId, math::ExprId> what;
  };
  std::string fieldsWithMarks;
  std::vector<Kept> kept;
  static constexpr std::uint64_t kWords = kKeptWords<decltype(fieldsWithMarks)> + kKeptWords<decltype(kept)>;
  // The words it keeps: itself, its text, and for each thing kept its place, what it is and which kind.
  [[nodiscard]] std::uint64_t words() const {
    constexpr std::uint64_t kBytesInAWord = 8;
    constexpr std::uint64_t kKeptItemWords = 3;
    return kWords + ((fieldsWithMarks.size() + kBytesInAWord - 1) / kBytesInAWord) + (kept.size() * kKeptItemWords);
  }
};

struct Realization {
  explicit Realization(CountClaim claim) : countClaim(std::move(claim)) {}
  // Its parts released without a native call per level: a product's realization nests one level per factor.
  ~Realization() { releaseChildrenIteratively(parts); }
  Realization(const Realization &) = delete;
  Realization &operator=(const Realization &) = delete;
  Realization(Realization &&) = delete;
  Realization &operator=(Realization &&) = delete;

  CreationNumber serial;
  Op op = Op::leaf;
  // The class it was built in. It denotes the class's matrix where it is a member of the class's frontier
  // (Selector::frontier); a part a combinator builds in its parent's class (an n-ary ⊗'s or @'s prefix, a partial sum,
  // the blocks' term parts, the middles) denotes less, and nothing may read the class's facts into it (the σ₁
  // certificate's part()).
  saturate::ClassId cls;
  MatrixType type;
  std::vector<std::shared_ptr<const Realization>> parts;
  std::unique_ptr<const construct::Leaf> leaf; // op == leaf; null for a combinator's node
  normalize::TermId piece;                     // op == leaf: the comprehension it builds
  std::string var;                             // sum and dsum: the family's index and its shape
  ShapeType shape;
  math::ExprId factor; // scale: its factor, a closed scalar formula
  // A scalar recovered from an entry follows its body, preserving that entry’s phase placement.
  bool scalePhaseFollowsBody = false;
  // What the node adds to its parts' gates and registers, apart from an LCU's branch rotations (whose angle reads its
  // parts' α): a ⊗'s or ⊕'s swaps, a Σ's prepare, a ⊕'s padding flags, a scale's phase; the LCU's branch qubit.
  Inventory own;
  math::XId widthPlus; // dsum: its index's register, beside the body's data register
  // kron: its data register, Σ_k max(w(rows_k), w(cols_k)), each part's input and output side by side (Lower.cpp's
  // kron draws a part's output past its input from the pool); a part's registers beyond them are fresh qubits it
  // draws and leaves in |0⟩: ancillas. Shared blocks: the slots' register.
  math::XId register_;
  // matmul: what its right factor is given, max(w(cols), w(middle)), past which its registers hold what it
  // postselects while the left runs (ancillas); and what its left factor finds besides clean qubits, the middle and the
  // narrow rows, past which its registers are the product's data register (Lower.cpp's matmul)
  math::XId rightGiven;
  math::XId leftGiven;
  math::XId times; // α's factor over its parts': a Σ's |σ| or, weighted, S = Σ|w|; a scale's |s|; else unused
  // sum: the state its weights load, in place of the uniform one (Construct/Prepare.h); null for the uniform Σ
  std::shared_ptr<const construct::StatePlan> prepare;
  Blocks blocks; // op == blocks
  // op == coupled: X = W·C·Vᵀ + D·(I − V·Vᵀ) (Construct/Coupled.h), its part D's realization
  std::shared_ptr<const construct::Coupling> coupling;
  // op == coupled: the circuit around D as steps, with this node's two angles (Construct/Coupled.h's nodeSteps)
  std::shared_ptr<const construct::steps::StepList> steps;
  // Certified efficient: every leaf's gates and widths polylog.
  bool efficient = true;
  // What its counts are of its circuit (CountClaim.h): its own gates' claim, stated where the node is made (a leaf's
  // lemma's, a bound for a fallback, whose rotations are counted R each; a combinator's own: a bound for swaps that
  // move a register onto the rows one per row qubit, a geometric state's rotations counted R each, the blocks'
  // ladders), joined with its parts' (Combinators.cpp's inherit). Stated when the node is made.
  CountClaim countClaim;
  // Whether a leaf or load built by a fallback lies below it (it, for such a leaf): what blocks the verdict efficient
  // and is named in warning[fallback]. The leaves themselves are collected when reported (fallbacksOf).
  bool holdsFallback = false;
  // Whether its words are charged as storage the compilation keeps: set where keeping it in a frontier, or keeping a
  // realization above it, is paid for (Skyline::pay); a cache filled after is charged as it is filled. A candidate
  // made and pruned before any frontier kept it is freed with its caches, and charged nothing for them.
  mutable bool storageCharged = false;
  // Its costs at the selection's target sizes, once computed (Selector::values). Held here, not in a map keyed by its
  // address, which a realization freed by pruning hands to the next one made.
  mutable std::optional<Values> values;
  // Pricing.cpp's per-target caches: its α's value, its tally under each number of added controls (and of square sums'
  // branches among them, Inventory.h's tolerant), and its registers.
  mutable std::vector<std::optional<math::XId>> alphaAt;
  mutable std::vector<std::map<std::pair<unsigned, unsigned>, Tally>> tallies;
  mutable std::vector<std::optional<Registers>> registersAt;
  // per target, once asked: why its route does not apply there (a leaf's Construction::missingPrice), or none
  mutable std::vector<std::optional<std::optional<construct::MissingPrice>>> missingPrices;
  [[nodiscard]] bool excludedAtEverySize() const {
    return !missingPrices.empty() && std::ranges::all_of(missingPrices, [](const auto &asked) {
      return asked && *asked && (**asked).exclusion();
    });
  }
  // Its α, an LCU's branch angle 2·arccos(√(α/S)) and its registers as expressions in the parameters, made from its
  // parts' when first asked (alphaOf, angleOf, registersOf), and its whole inventory, gathered from the parts under it
  // where asked (inventoryOf): selection prices a candidate from its parts' values, and only those kept are ever read
  // as expressions (the report's, lowering's).
  mutable std::optional<math::XId> alpha;
  mutable std::optional<math::XId> angle;
  mutable std::optional<RegisterExpressions> registers;
  mutable std::optional<Inventory> inventory;
  mutable std::map<std::pair<unsigned, unsigned>, math::XId> peaks; // peakOf's, by the controls added and branches
  // costOf's gates (T, R, ANDs, the gates written; its qubits 0), likewise; and cliffordsOf's, for a cost model that
  // counts Cliffords
  mutable std::map<std::pair<unsigned, unsigned>, GateCost> costs;
  mutable std::map<std::pair<unsigned, unsigned>, math::XId> cliffords;
  // Its own content for the order of tied candidates, written the first time it is compared with one
  // (SelectionContent.cpp): held here as its other caches are, and freed with it.
  mutable std::unique_ptr<const LocalContent> localContent;
  // The branches a part's tolerant flags skip, from p's (Inventory.h's tolerant): one more under a square sum, as many
  // through ⊗, a scale, Σ, ⊕ and a product's right factor, none under its left factor, the blocks or another sum.
  [[nodiscard]] unsigned branchesOf(std::size_t part, unsigned branches) const;
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords =
      kKeptWords<decltype(serial)> + kKeptWords<decltype(op)> + kKeptWords<decltype(cls)> + kKeptWords<decltype(type)> +
      kKeptWords<decltype(parts)> + kKeptWords<decltype(leaf)> + kKeptWords<decltype(piece)> +
      kKeptWords<decltype(var)> + kKeptWords<decltype(shape)> + kKeptWords<decltype(factor)> +
      kKeptWords<decltype(scalePhaseFollowsBody)> + kKeptWords<decltype(own)> + kKeptWords<decltype(widthPlus)> +
      kKeptWords<decltype(register_)> + kKeptWords<decltype(rightGiven)> + kKeptWords<decltype(leftGiven)> +
      kKeptWords<decltype(times)> + kKeptWords<decltype(prepare)> + kKeptWords<decltype(blocks)> +
      kKeptWords<decltype(coupling)> + kKeptWords<decltype(steps)> + kKeptWords<decltype(efficient)> +
      kKeptWords<decltype(countClaim)> + kKeptWords<decltype(holdsFallback)> + kKeptWords<decltype(storageCharged)> +
      kKeptWords<decltype(values)> + kKeptWords<decltype(alphaAt)> + kKeptWords<decltype(tallies)> +
      kKeptWords<decltype(registersAt)> + kKeptWords<decltype(missingPrices)> + kKeptWords<decltype(alpha)> +
      kKeptWords<decltype(angle)> + kKeptWords<decltype(registers)> + kKeptWords<decltype(inventory)> +
      kKeptWords<decltype(peaks)> + kKeptWords<decltype(costs)> + kKeptWords<decltype(cliffords)> +
      kKeptWords<decltype(localContent)>;
};

// A realization's words: itself, and the block a shared pointer keeps beside it.
inline constexpr std::uint64_t kRealizationWords = kKeptWords<Realization> + kSharedBlockWords;
// An entry of a realization's caches by the controls and branches added (tallies, peaks, costs, cliffords).
template <class Value>
inline constexpr std::uint64_t kCacheEntryWords =
    kTreeEntryWords<std::pair<const std::pair<unsigned, unsigned>, Value>>;
// The words a realization keeps beside the block of its parts' pointers: itself, its parts' pointers, its values and
// its caches as they are filled now.
std::uint64_t keptWords(const Realization &p);
// What keeping `p` in a frontier adds to what the compilation keeps, since what a frontier keeps stays to selection's
// end or until it is pruned, and its parts with it: `p` and each realization below it whose words are not charged yet
// (a part two parents share counted once), walked without a native call per level, and their words (keptWords). The
// payer (Skyline::pay) marks them charged once it has paid for them.
struct FirstKept {
  std::vector<const Realization *> realizations;
  std::uint64_t words = 0;
};
FirstKept firstKept(const Realization &p);
// Pays for keeping `p` where it outlives the work that made it (a frontier keeps it, Skyline::pay; a join hands it on,
// Selector::joined): the realizations kept first with it (firstKept) and `place` more words, its place in what keeps
// it, as storage the compilation keeps (math::Context::try_keep_storage, to `account`'s work in force). Paid, those
// realizations are marked charged, and a cache filled on them later is charged as it is filled; refused, nothing is
// marked and the refusal is returned.
std::expected<void, math::Error> payForKeeping(const Realization &p, std::uint64_t place, const math::Context &account);

using RealizationRef = std::shared_ptr<const Realization>;

// Its α, its branch angle (an LCU's), its registers and its whole inventory, as expressions in the parameters
// (Combinators.cpp; the inventory WholeInventory.cpp). Its registers are composed from its parts' and kept on each
// node; its inventory's gate groups are gathered where asked (a headline's check of its prices, the blocks' peak) from
// the parts under it, a part whose groups are made (a leaf's, an inventory asked before, a part two parts share) read
// as they are, and kept on it.
math::XId alphaOf(math::ExactExprs &x, const Realization &p);
math::XId angleOf(math::ExactExprs &x, const Realization &p);
const RegisterExpressions &registersOf(math::ExactExprs &x, const Realization &p);
const Inventory &inventoryOf(math::ExactExprs &x, const Realization &p);
// A header's blocks node's parts' registers past the units each is given (the larger of its input span and its output
// spans, Lower/LowerSteps.cpp): ancillas, since the parts are not exclusive (no pool). Read by its inventory and by
// Pricing.cpp.
math::XId sharedPast(math::ExactExprs &x, const Realization &p);
// Its qubits: the data register, the ancillas, and the most temporaries live at once, its parts' largest peak under the
// controls it adds to them, since its parts run one after another (Inventory.h's peakOf, a part's).
// Its costs as expressions, α aside: costOf of its inventory, composed from its parts' as Selector::tallyAt composes
// their values (each part's under the controls p adds, its own gates, an LCU's branch rotations) and memoized on each
// realization. A frontier's results share their parts, so each costs only its own gates rather than its whole
// inventory.
GateCost costOf(math::ExactExprs &x, const Realization &p);
// Its Clifford+T expansion's Cliffords as an expression (Inventory.h's cliffordsOf of its inventory), made from its
// parts' as costOf is; only a cost model that counts Cliffords asks.
math::XId cliffordsOf(math::ExactExprs &x, const Realization &p);

} // namespace marble::select
