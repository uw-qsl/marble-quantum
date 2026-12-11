#pragma once

#include <functional>

#include "Selection.h"
#include "SelectionContent.h"
#include "SelectionOrder.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::select::exact_selection {

using StageId = std::size_t;

// An ordinary operation with already numbered operands, or the union of a class's alternatives.
struct Stage {
  saturate::ClassId cls;
  MatrixType type;
  Op op = Op::leaf;
  normalize::TermId term{};
  llvm::SmallVector<StageId, 2> operands{};
  llvm::SmallVector<RealizationRef> offers{};
  std::optional<std::size_t> component{};
  llvm::SmallVector<RealizationRef> written{};
};

struct Plan {
  llvm::SmallVector<Stage, 0> stages;
  StageId root;
  llvm::SmallVector<std::size_t, 0> componentStepLimits{};
};

// One in-component step is an edge of the e-graph. Internal joins in the
// balanced reading of a single n-ary e-node do not add steps.
inline std::size_t cycleStepLimit(std::size_t classes) { return classes * classes - 1; }

bool hasSelectionCycle(const Selector &selector, const saturate::Seeded &seeded,
                       llvm::ArrayRef<saturate::ClassId> component);
bool takesComponentStep(const Stage &parent, const Stage &operand);

MatrixType joinType(MatrixType left, MatrixType right, Op op);
std::optional<Op> ordinary(const saturate::Seeded &seeded, const saturate::ENode &node);
mlir::FailureOr<Plan> buildPlan(const Selector &selector, const saturate::Seeded &seeded);
mlir::FailureOr<RealizationRef> assemble(Combine &combine, const saturate::Seeded &seeded, const Stage &stage,
                                         llvm::ArrayRef<RealizationRef> operands);

struct Controls {
  unsigned extra = 0;
  unsigned branches = 0;
  auto operator<=>(const Controls &) const = default;
};

Controls controlsOf(const Stage &stage, std::size_t operand, Controls context);

struct SelectionReadings {
  llvm::SmallVector<RealizationRef, 0> joins;
  llvm::SmallVector<ControlReadings, 0> controls;

  [[nodiscard]] Controls observed(StageId stage, Controls controlsInForce) const {
    const auto &read = controls[stage];
    return {.extra = read.extra ? controlsInForce.extra : 0,
            .branches = read.branches ? std::min(controlsInForce.branches, controlsInForce.extra) : 0};
  }
};

std::expected<SelectionReadings, math::Error> readSelection(const Plan &plan, Combine &combine,
                                                            const saturate::Seeded &seeded);

struct Substitution {
  math::OpenInteger prepareSlack;
  bool alphaMayVanish = false;
  bool readsAlpha = false;

  [[nodiscard]] bool requiresMatchingAlpha(bool gateAdvantagePossible) const {
    return readsAlpha || (!gateAdvantagePossible && alphaMayVanish && !prepareSlack.is_zero());
  }
};

struct Price {
  math::XId alpha;
  std::optional<Enclosure> alphaBounds;
  mutable math::XId alphaCost{};
  math::OpenInteger cost;
  math::OpenInteger t;
  math::OpenInteger r;
  math::OpenInteger cliffords;
  math::OpenInteger gates;
  math::OpenInteger width;
  math::OpenInteger ancillas;
  math::OpenInteger peak;
  math::OpenInteger qubits;
  bool efficient = false;
  bool countsAreExact = false;
  bool zero = false;
  bool positive = false;
  bool alphaIsOpen = false;
  std::uint64_t reading = 0;
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords = kKeptWords<decltype(alpha)> + kKeptWords<decltype(alphaBounds)> +
                                          kKeptWords<decltype(alphaCost)> + (kKeptWords<math::OpenInteger> * 9) +
                                          (kKeptWords<bool> * 5) + kKeptWords<decltype(reading)>;
};

// Before reading any witnesses, check whether a floor admits the required proof.
[[nodiscard]] inline bool mayHaveBoundWitness(const Price &floor, bool atRoot, bool fewestGates,
                                              const Substitution &substitution) {
  return atRoot ? !floor.alphaIsOpen
                : floor.positive && !substitution.readsAlpha && (fewestGates || !substitution.alphaMayVanish);
}

// A nonzero written lower bound proves that the data register has qubits.
[[nodiscard]] inline bool provesNonemptyDataRegister(const math::OpenInteger &width) {
  return width.written() && !width.is_zero();
}

struct Label {
  RealizationRef realization;
  Price price;
  std::size_t componentSteps = 0;
};

using Labels = llvm::SmallVector<Label, 0>;

class TargetPricing {
public:
  TargetPricing(Selector &selector, Combine &combine, const saturate::Seeded &seeded, std::size_t target,
                const math::Names &resolved, compiler::ExactSelectionWork &work,
                std::optional<math::XId> certifiedLower = {})
      : selector_(selector), combine_(combine), seeded_(seeded), target_(target), valuation_{.names = resolved},
        work_(work), content_(combine.exact, *seeded.terms), certifiedLower_(certifiedLower) {}

  math::XId scaledCost(const Price &price);
  std::optional<Enclosure> boundsOf(math::XId value);
  std::optional<math::Truth> offerZero(const Realization &source);
  bool mayBeZero(const Realization &source);
  std::expected<std::optional<Price>, math::Error> floorAcrossControls(const Realization &offer);
  std::optional<math::XId> factorAt(const Stage &stage);
  math::OpenInteger lowerDataWidth(const Stage &stage);
  void addPreparationFloor(Price &price, const math::OpenInteger &dataWidth, unsigned extra);
  [[nodiscard]] math::OpenInteger prepareSlack(std::uint64_t rotations) const;
  std::expected<std::optional<Label>, math::Error> price(RealizationRef realization, Controls context);
  std::expected<Price, math::Error> pricePair(const Realization &join, llvm::ArrayRef<const Price *> operands,
                                              Controls context);
  void noteCycleClass(const Realization &realization, saturate::ClassId cls);
  bool samePrice(const Price &left, const Price &right);
  std::expected<void, math::Error> publish(llvm::ArrayRef<Label> frontier, llvm::ArrayRef<Label> gates,
                                           compiler::ExactSelectionTarget &out);
  std::partial_ordering compare(math::XId left, math::XId right);
  std::partial_ordering compare(const math::OpenInteger &left, const math::OpenInteger &right);
  std::partial_ordering compareAtRoot(const Label &left, const Label &right, Coordinate coordinate);
  std::partial_ordering comparePrices(const Price &left, const Price &right, Coordinate coordinate);
  bool covers(const Price &left, const Price &right, bool atRoot, bool fewestGates,
              const Substitution &substitution = {});
  bool covers(const Label &left, const Label &right, bool atRoot, bool fewestGates,
              const Substitution &substitution = {});
  bool strictlyBeatsBound(const Price &left, const Price &floor, bool fewestGates);
  bool strictlyBeatsPartBound(const Price &left, const Price &floor, bool fewestGates,
                              const Substitution &substitution);
  [[nodiscard]] Price joinFloor(const Price &left, const Price &right, Op op, const math::OpenInteger &dataWidth = {});
  [[nodiscard]] Price lowerEnvelope(const Price &left, const Price &right);

  [[nodiscard]] math::ExactExprs &exact() { return combine_.exact; }
  // A memo's entry kept to the selection's end, paid for as storage the compilation keeps where it is made
  // (math::Context::keep_storage, to the work in force).
  void kept(std::uint64_t words) { combine_.exact.context().keep_storage(words); }
  [[nodiscard]] std::size_t targetCount() const { return selector_.targets().size(); }
  [[nodiscard]] SelectionContent &content() { return content_; }
  [[nodiscard]] compiler::ExactSelectionWork &work() { return work_; }

private:
  std::expected<Price, math::Error> finishPrice(ComposedPrice composed, math::XId alpha, bool efficient,
                                                bool exactClaim);
  std::optional<math::XId> resolvedAlpha(const Realization &realization);
  std::optional<math::XId> replaceOperandAlpha(const Realization &parent, std::size_t operand, math::XId replacement);
  void reportCycle(llvm::ArrayRef<Label> frontier, const Label &published, compiler::ExactSelectionTarget &out);
  compiler::ExactSelectionPoint point(const Label &label);
  Selector &selector_;
  Combine &combine_;
  const saturate::Seeded &seeded_;
  std::size_t target_;
  TallyValuation valuation_;
  compiler::ExactSelectionWork &work_;
  SelectionContent content_;
  std::optional<math::XId> certifiedLower_;
  llvm::DenseMap<std::uint64_t, llvm::SmallVector<saturate::ClassId, 1>> cycleClasses_;
  CountMemo floorCounts_;
  JoinPriceMemo joinMemo_;
  using OfferReading = std::tuple<std::uint64_t, unsigned, unsigned>;
  using JoinReading = std::tuple<std::uint64_t, unsigned, unsigned, std::uint64_t, std::uint64_t>;
  llvm::DenseMap<OfferReading, Price> offerPrices_;
  llvm::DenseMap<JoinReading, Price> joinPrices_;
  llvm::DenseMap<std::uint32_t, std::optional<math::XId>> factors_;
  llvm::DenseMap<ShapeType, math::OpenInteger> dataWidths_;
  struct AlphaReadings {
    std::optional<Enclosure> bounds;
    std::optional<math::Truth> zero;
    // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
    static constexpr std::uint64_t kWords = kKeptWords<decltype(bounds)> + kKeptWords<decltype(zero)>;
  };
  llvm::DenseMap<std::uint32_t, AlphaReadings> alphaReadings_;
};

std::optional<Plan> withoutProvedZeroSummands(const Plan &plan, TargetPricing &prices);

std::expected<Labels, math::Error> select(const Plan &plan, Combine &combine, const saturate::Seeded &seeded,
                                          TargetPricing &prices, compiler::ExactSelection mode, bool fewestGates);
std::expected<void, math::Error> selectAndPublish(const Plan &plan, Combine &combine, const saturate::Seeded &seeded,
                                                  TargetPricing &prices, compiler::ExactSelection mode,
                                                  compiler::ExactSelectionTarget &out);
std::expected<void, math::Error> enumerateAndPublish(const Selector &selector, Combine &combine,
                                                     const saturate::Seeded &seeded, TargetPricing &prices,
                                                     compiler::ExactSelectionTarget &out);

} // namespace marble::select::exact_selection
