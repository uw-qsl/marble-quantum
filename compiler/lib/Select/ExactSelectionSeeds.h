#pragma once

#include "ExactSelection.h"

namespace marble::select::exact_selection {

struct CycleFacts;

inline constexpr std::array firstMeasures{Coordinate::alpha, Coordinate::alphaTimesCost, Coordinate::qubits,
                                          Coordinate::gates};

// Floors do not depend on the incoming controls. These representatives are
// feasible incumbents; the frontier walk still considers every uncovered way.
class SelectionSeeds {
public:
  SelectionSeeds(const Plan &plan, const SelectionReadings &readings, TargetPricing &prices,
                 const CycleFacts *cycleFacts)
      : plan_(plan), readings_(readings), prices_(prices), cycleFacts_(cycleFacts) {}

  std::expected<void, math::Error> prepare();
  std::expected<Labels, math::Error> quote(StageId stage, Controls controls);

  [[nodiscard]] std::optional<Price> floor(StageId stage, Controls controls) const;
  [[nodiscard]] bool hasZero(StageId stage) const { return stages_[stage].hasZero; }

private:
  using SeedId = std::size_t;
  using QuoteKey = std::tuple<SeedId, unsigned, unsigned>;
  struct Seed {
    StageId stage;
    Price estimate;
    RealizationRef realization;
    llvm::SmallVector<SeedId, 2> operands{};
  };
  // With two effective controls every ordinary gate is in its ladder
  // form. The cells also retain the separate effect of tolerated branches.
  static constexpr unsigned ladderControls = 2;
  static constexpr std::size_t floorSettings = (ladderControls + 1) * (ladderControls + 2) / 2;
  static std::size_t floorSetting(Controls controls);
  struct Growth {
    math::Integer cost;
    math::Integer gates;
    math::Integer peak;
  };
  struct Floor {
    std::optional<Price> base{};
    Growth extra{};
    Growth effective{};
  };
  using Floors = std::array<Floor, floorSettings>;
  struct Candidates {
    Floors floors{};
    std::array<std::optional<SeedId>, firstMeasures.size()> first{};
    llvm::SmallVector<SeedId, 2> offered{};
    bool hasZero = false;
  };

  static Growth growthBetween(const Price &lower, const Price &higher);
  static Controls anotherControl(Controls controls, bool tolerated);
  static void addGrowth(Price &price, const Growth &growth, unsigned amount);
  void includeFloor(Floor &current, Floor candidate);
  std::expected<void, math::Error> readOfferFloors(StageId stage, const RealizationRef &offer, const Price &fallback);
  void readJoinFloors(StageId stage);
  void prefer(Candidates &candidates, SeedId seed);
  std::expected<void, math::Error> prepareClass(StageId id);
  void prepareJoin(StageId id);
  [[nodiscard]] QuoteKey quoteKey(SeedId seed, Controls controls) const;
  std::expected<const Label *, math::Error> quoteSeed(SeedId seed, Controls controls);

  const Plan &plan_;
  const SelectionReadings &readings_;
  TargetPricing &prices_;
  const CycleFacts *cycleFacts_;
  llvm::SmallVector<Candidates, 0> stages_;
  llvm::SmallVector<Seed, 0> seeds_;
  llvm::DenseMap<QuoteKey, Label> quotes_;
};

} // namespace marble::select::exact_selection
