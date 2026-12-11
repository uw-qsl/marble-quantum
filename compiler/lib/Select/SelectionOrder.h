#pragma once

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace marble::select {

enum class Coordinate : std::uint8_t {
  efficiency,
  headlineMeasure,
  alpha,
  alphaTimesCost,
  qubits,
  exactCounts,
  tGates,
  cliffords,
  gates,
  content,
};

enum class RungRole : std::uint8_t { judged, objective, tie };
enum class PreferredValue : std::uint8_t { greater, smaller };

struct SelectionRung {
  Coordinate coordinate;
  RungRole role;
  PreferredValue preferred = PreferredValue::smaller;
};

// The root frontier judges the efficiency mark and the three resource coordinates. The headline objective
// is promoted in its own run.
inline constexpr std::array selectionLadder{
    SelectionRung{.coordinate = Coordinate::efficiency, .role = RungRole::judged, .preferred = PreferredValue::greater},
    SelectionRung{.coordinate = Coordinate::headlineMeasure, .role = RungRole::objective},
    SelectionRung{.coordinate = Coordinate::alpha, .role = RungRole::judged},
    SelectionRung{.coordinate = Coordinate::alphaTimesCost, .role = RungRole::judged},
    SelectionRung{.coordinate = Coordinate::qubits, .role = RungRole::judged},
    SelectionRung{.coordinate = Coordinate::exactCounts, .role = RungRole::tie, .preferred = PreferredValue::greater},
    SelectionRung{.coordinate = Coordinate::tGates, .role = RungRole::tie},
    SelectionRung{.coordinate = Coordinate::cliffords, .role = RungRole::tie},
    SelectionRung{.coordinate = Coordinate::gates, .role = RungRole::tie},
    SelectionRung{.coordinate = Coordinate::content, .role = RungRole::tie},
};

template <typename Visit> constexpr bool everySelectionRung(Visit &&visit) {
  return [&]<std::size_t... Index>(std::index_sequence<Index...>) {
    return (visit.template operator()<selectionLadder[Index]>() && ...);
  }(std::make_index_sequence<selectionLadder.size()>());
}

template <SelectionRung rung> constexpr std::partial_ordering preferredOrder(std::partial_ordering raw) {
  if constexpr (rung.preferred == PreferredValue::greater) {
    return 0 <=> raw;
  }
  return raw;
}

template <typename Compare> std::partial_ordering compareHeadlineTies(Compare &&compare) {
  std::partial_ordering order = std::partial_ordering::equivalent;
  everySelectionRung([&]<SelectionRung rung>() {
    if constexpr (rung.coordinate == Coordinate::qubits ||
                  (rung.role == RungRole::tie && rung.coordinate != Coordinate::content)) {
      order = preferredOrder<rung>(compare.template operator()<rung.coordinate>());
    }
    return order == 0;
  });
  return order;
}

// Only this tie rung entered pass 1 class pruning and per-size projection. Their next tie is the existing
// contextual price or arrival order, respectively.
inline std::partial_ordering compareCountClaims(bool left, bool right) {
  std::partial_ordering order = std::partial_ordering::equivalent;
  everySelectionRung([&]<SelectionRung rung>() {
    if constexpr (rung.coordinate == Coordinate::exactCounts) {
      order = preferredOrder<rung>(left <=> right);
    }
    return true;
  });
  return order;
}

enum class HeadlineMeasure : std::uint8_t { alpha, cost, gates };

constexpr Coordinate coordinateOf(HeadlineMeasure measure) {
  switch (measure) {
  case HeadlineMeasure::alpha:
    return Coordinate::alpha;
  case HeadlineMeasure::cost:
    return Coordinate::alphaTimesCost;
  case HeadlineMeasure::gates:
    return Coordinate::gates;
  }
  return Coordinate::headlineMeasure;
}

template <typename Compare> std::partial_ordering compareHeadline(HeadlineMeasure measure, Compare &&compare) {
  const Coordinate own = coordinateOf(measure);
  std::partial_ordering order = std::partial_ordering::equivalent;
  everySelectionRung([&]<SelectionRung rung>() {
    if constexpr (rung.role == RungRole::objective) {
      order = preferredOrder<rung>(compare(own));
    } else if (rung.coordinate != own) {
      order = preferredOrder<rung>(compare(rung.coordinate));
    }
    return order == 0;
  });
  return order;
}

template <typename Compare> bool coversSelectionPoint(bool fewestGates, bool strictOnly, Compare &&compare) {
  bool strict = false;
  const bool noWorse = everySelectionRung([&]<SelectionRung rung>() {
    if constexpr (rung.role != RungRole::judged) {
      return true;
    } else {
      // In the gates run, strictly fewer gates precede every judged resource.
      if constexpr (rung.coordinate != Coordinate::efficiency) {
        if (fewestGates) {
          const auto gates = compare(coordinateOf(HeadlineMeasure::gates));
          if (gates != 0) {
            strict = strict || gates < 0;
            return gates < 0;
          }
        }
      }
      const auto order = preferredOrder<rung>(compare(rung.coordinate));
      strict = strict || order < 0;
      return order <= 0;
    }
  });
  if (!noWorse || strict || strictOnly) {
    return noWorse && strict;
  }
  std::partial_ordering order = std::partial_ordering::equivalent;
  everySelectionRung([&]<SelectionRung rung>() {
    if constexpr (rung.role == RungRole::tie) {
      order = preferredOrder<rung>(compare(rung.coordinate));
    }
    return order == 0;
  });
  return order <= 0;
}

} // namespace marble::select
