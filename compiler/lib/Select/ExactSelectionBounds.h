#pragma once

#include "ExactSelectionIndex.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::select::exact_selection {

using RequestId = std::size_t;

struct Setting {
  Controls controls;
  std::uint64_t prepareSlots = 0;
  bool alphaMayVanish = false;
};

struct Answer {
  RequestId request;
  std::size_t label;
  bool operator==(const Answer &) const = default;
};

struct Way {
  RealizationRef offer{};
  llvm::SmallVector<Answer, 2> operands{};
  bool operator==(const Way &) const = default;

  using Identity = std::tuple<const Realization *, std::optional<std::pair<RequestId, std::size_t>>,
                              std::optional<std::pair<RequestId, std::size_t>>>;
  [[nodiscard]] Identity identity() const {
    const auto operandAt = [&](std::size_t position) -> std::optional<std::pair<RequestId, std::size_t>> {
      if (position >= operands.size()) {
        return std::nullopt;
      }
      return std::pair(operands[position].request, operands[position].label);
    };
    return {offer.get(), operandAt(0), operandAt(1)};
  }
};

struct Option {
  Price price;
  llvm::SmallVector<Way, 1> ways;
  llvm::DenseSet<Way::Identity> waysSeen{};
};

struct Use {
  RequestId asker;
  StageId alternative;
  std::optional<Price> missing{};
};

// One edge in the use graph. A class contributes one use. An ordinary operation contributes
// the uses of its result, completed with the floor of any missing operand.
struct UseSource {
  RequestId parent;
  std::optional<RequestId> sibling{};
  bool bypass = false;
};

struct OptionRequest;

class OperandBoxes {
public:
  struct Box {
    Price floor;
    std::size_t members = 0;
    std::size_t first = 0;
  };

  OperandBoxes(TargetPricing &prices, const OptionRequest &request, bool excludeZero);
  const Box &operator[](std::size_t index) const { return boxes_[index]; }
  [[nodiscard]] std::size_t leaf(std::size_t index) const { return leaves_[boxes_[index].first]; }

private:
  llvm::SmallVector<Box, 0> boxes_;
  llvm::SmallVector<std::size_t, 0> leaves_;
};

// Disjoint power-of-two blocks of operands, in arrival order. A reader may
// skip a block as soon as one price beats its floor.
class ArrivedOperands {
public:
  using Skip = llvm::function_ref<bool(const Price &, std::size_t, std::size_t)>;
  using Visit = llvm::function_ref<std::expected<void, math::Error>(std::size_t)>;

  std::expected<std::size_t, math::Error> append(TargetPricing &prices, std::size_t label, std::size_t arrival,
                                                 std::size_t steps, PriceIndex::ReadPrice read);
  void erase(std::size_t leaf, bool zero);
  std::expected<void, math::Error> visit(TargetPricing &prices, std::size_t through, std::size_t available,
                                         std::optional<bool> needsZero, Skip skip, Visit accept) const;

private:
  struct Box {
    std::size_t firstArrival;
    std::size_t lastArrival;
    std::size_t live;
    std::size_t zeroes;
    std::size_t leastSteps;
    std::size_t mostSteps;
    std::array<std::size_t, 2> children{};
    std::optional<std::size_t> label{};
    std::optional<std::size_t> parent{};
    std::size_t floor{};
  };

  llvm::SmallVector<Box, 0> boxes_;
  llvm::SmallVector<Price, 0> floors_;
  llvm::SmallVector<std::optional<std::size_t>, 1> blocks_;
};

struct OptionRequest {
  StageId stage;
  Setting setting;
  Substitution substitution{};
  llvm::SmallVector<RequestId, 2> inputs{};
  std::array<std::optional<RequestId>, 2> bypass{};
  std::optional<Price> floor{};
  llvm::SmallVector<Option, 0> options{};
  std::array<std::optional<std::size_t>, 4> first{};
  llvm::SmallVector<UseSource, 2> useSources{};
  std::optional<Use> firstUse{};
  llvm::SmallVector<std::size_t, 0> kept{};
  std::unique_ptr<PriceIndex> index{};
  mutable std::array<std::unique_ptr<OperandBoxes>, 2> operandBoxes{};
  bool hasZero = false;
  bool live = false;
  bool reachesRootUnchanged = true;
};

bool everyCompletedUse(TargetPricing &prices, const Plan &plan, llvm::ArrayRef<OptionRequest> requests,
                       RequestId request, llvm::function_ref<bool(const Use &)> check,
                       const Use *alreadyChecked = nullptr);
void completeUse(TargetPricing &prices, const Plan &plan, llvm::ArrayRef<OptionRequest> requests, Use &use,
                 const UseSource &source);
Price completedFloor(TargetPricing &prices, const Stage &alternative, const Use &use, const Price &floor);

using InspectRequests = llvm::function_ref<void(llvm::ArrayRef<OptionRequest>, llvm::ArrayRef<RequestId>)>;
std::expected<Labels, math::Error> selectWithControls(const Plan &plan, Combine &combine,
                                                      const saturate::Seeded &seeded, TargetPricing &prices,
                                                      compiler::ExactSelection mode, bool fewestGates,
                                                      Controls controls, InspectRequests inspect = {});

using PairOffer = llvm::function_ref<std::expected<void, math::Error>(std::size_t, std::size_t)>;
std::expected<void, math::Error> visitUncoveredPairs(TargetPricing &prices, const OptionRequest &left,
                                                     const OptionRequest &right, const Stage &stage,
                                                     llvm::function_ref<bool(const Price &)> beaten, PairOffer offer);
struct CycleFacts {
  llvm::SmallVector<bool, 0> mayBeZero;
  llvm::SmallVector<bool, 0> alphaMayVanish;
  llvm::SmallVector<std::size_t, 0> leastSteps;
  llvm::SmallVector<Price, 0> floors;
};

std::expected<CycleFacts, math::Error> analyzeCycles(TargetPricing &prices, const Plan &plan);
struct CycleEntry {
  StageId stage;
  Controls controls;
};

std::expected<llvm::SmallVector<Labels, 0>, math::Error>
selectCyclic(const Plan &plan, Combine &combine, TargetPricing &prices, compiler::ExactSelection mode, bool fewestGates,
             llvm::ArrayRef<CycleEntry> entries, const CycleFacts &facts, const SelectionReadings &readings,
             bool rootOrder);
// The largest binary64 value at most `value`, exactly (DBL_MAX for every larger one, 0 for a positive one below the
// smallest subnormal; a negative one past every double, the power of two below it):
// the floors of a cycle's measures keep 53 significant bits, since a shared product can square its operand at every
// stage and an unrounded rational would grow exponentially in the stages. Read as a lower bound, never as a double.
math::Rational binary64Below(const math::Rational &value);
std::expected<llvm::SmallVector<Price, 0>, math::Error> cycleFloors(TargetPricing &prices, const Plan &plan,
                                                                    const llvm::SmallVectorImpl<bool> &mayBeZero);
Price scaleFloor(TargetPricing &prices, const Stage &stage, Price floor);

} // namespace marble::select::exact_selection
