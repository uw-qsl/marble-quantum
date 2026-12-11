#pragma once

#include "Normalize/Declarations/HeaderTerms.h"
#include "Normalize/Declarations/LegacyRule.h"
#include "Rules/RuleList.h"

#include <utility>

namespace marble::normalize::declaration {

namespace detail {

template <class... Left, class... Right> constexpr auto operator+(RuleList<Left...>, RuleList<Right...>) {
  return RuleList<Left..., Right...>{};
}

template <class RuleClass, class... Rules> constexpr bool names(RuleList<Rules...>) {
  return (std::same_as<RuleClass, Rules> || ...);
}

template <class Declaration, class... Listed> constexpr bool hasPrintedName(RuleList<Listed...>) {
  return ((Declaration::name == Listed::name) || ...);
}

template <class Condition> struct WaitDependencies {
  static constexpr auto rules = RuleList<Condition>{};
};

template <class... Conditions> struct WaitDependencies<Or<Conditions...>> {
  static constexpr auto rules = (RuleList<>{} + ... + WaitDependencies<Conditions>::rules);
};

template <class Condition, auto... Placeholders>
struct WaitDependencies<WhenFilled<Condition, Placeholders...>> : WaitDependencies<Condition> {};

template <class... Rules> consteval auto listedWaits(::marble::declaration::WaitsFor<Rules...>) {
  return RuleList<Rules...>{};
}

template <class RuleClass> consteval auto waitsFor() {
  if constexpr (RuleHeader<RuleClass>) {
    return listedWaits(typename RuleClass::OptionsInUse::ListedWaits{});
  } else if constexpr (requires { typename RuleClass::waits_for; }) {
    return WaitDependencies<typename RuleClass::waits_for>::rules;
  } else {
    return RuleList<>{};
  }
}

template <class... RulesInCycle> consteval void rejectCycle(RuleList<RulesInCycle...>) {
  static_assert(sizeof...(RulesInCycle) == 0, "cyclic waits_for among the named reduction rules");
}

template <std::size_t Size> using WaitGraph = std::array<std::array<bool, Size>, Size>;

template <std::size_t Size> struct OrderedRules {
  std::array<std::size_t, Size> positions{};
  std::array<bool, Size> inCycle{};
};

template <std::size_t Size>
consteval OrderedRules<Size> sortRules(WaitGraph<Size> dependencies, const std::array<std::string_view, Size> &names) {
  OrderedRules<Size> result;
  std::array<bool, Size> placed{};
  std::array<std::size_t, Size> remaining{};
  for (std::size_t rule = 0; rule < Size; ++rule) {
    remaining[rule] = static_cast<std::size_t>(std::ranges::count(dependencies[rule], true));
  }
  for (auto &position : result.positions) {
    std::size_t next = Size;
    for (std::size_t rule = 0; rule < Size; ++rule) {
      if (!placed[rule] && remaining[rule] == 0 && (next == Size || names[rule] < names[next])) {
        next = rule;
      }
    }
    if (next == Size) {
      // The leftover graph can also contain rules waiting on a cycle. Name only rules that reach themselves.
      for (std::size_t through = 0; through < Size; ++through) {
        for (std::size_t rule = 0; rule < Size; ++rule) {
          if (dependencies[rule][through]) {
            for (std::size_t target = 0; target < Size; ++target) {
              dependencies[rule][target] = dependencies[rule][target] || dependencies[through][target];
            }
          }
        }
      }
      for (std::size_t rule = 0; rule < Size; ++rule) {
        result.inCycle[rule] = dependencies[rule][rule];
      }
      break;
    }
    position = next;
    placed[next] = true;
    for (std::size_t rule = 0; rule < Size; ++rule) {
      remaining[rule] -= dependencies[rule][next];
    }
  }
  return result;
}

template <class WaitingRule, class... RuleClasses> consteval auto dependenciesOf(RuleList<RuleClasses...>) {
  return std::array<bool, sizeof...(RuleClasses)>{names<RuleClasses>(waitsFor<WaitingRule>())...};
}

template <class... Dependencies, class... RuleClasses>
consteval bool allListed(RuleList<Dependencies...>, RuleList<RuleClasses...> available) {
  return (names<Dependencies>(available) && ...);
}

template <class RuleClass, class... RuleClasses> consteval bool checkListedWaits(RuleList<RuleClasses...>) {
  if constexpr (!checkWaits<RuleClass>()) {
    return false;
  } else if constexpr (!allListed(waitsFor<RuleClass>(), RuleList<RuleClasses...>{})) {
    return rejectDeclaration<RuleClass, "add the rule named in waits_for to ReductionRules.">();
  } else {
    return true;
  }
}

} // namespace detail

template <class... RuleClasses> consteval auto reductionPositions(RuleList<RuleClasses...>) {
  if constexpr ((detail::checkListedWaits<RuleClasses>(RuleList<RuleClasses...>{}) && ...)) {
    using detail::operator+;
    constexpr auto order = detail::sortRules(
        detail::WaitGraph<sizeof...(RuleClasses)>{detail::dependenciesOf<RuleClasses>(RuleList<RuleClasses...>{})...},
        std::array<std::string_view, sizeof...(RuleClasses)>{RuleClasses::name...});
    [&]<std::size_t... Positions>(std::index_sequence<Positions...>) {
      detail::rejectCycle(
          (RuleList<>{} + ... + std::conditional_t<order.inCycle[Positions], RuleList<RuleClasses>, RuleList<>>{}));
    }(std::index_sequence_for<RuleClasses...>{});
    return order.positions;
  } else {
    return std::array<std::size_t, sizeof...(RuleClasses)>{};
  }
}

template <class Declaration> consteval auto originalDeclaration() {
  if constexpr (requires { typename Declaration::original_declaration; }) {
    return RuleList<typename Declaration::original_declaration>{};
  } else {
    return RuleList<Declaration>{};
  }
}

template <class... Declarations> consteval auto originalDeclarations(RuleList<Declarations...>) {
  using detail::operator+;
  return (RuleList<>{} + ... + originalDeclaration<Declarations>());
}

template <class... Groups> consteval auto flattenRuleLists(RuleList<Groups...>) {
  using detail::operator+;
  return (RuleList<>{} + ... + Groups{});
}

template <class... Listed, class... Additional>
consteval auto extendRuleList(RuleList<Listed...> listed, RuleList<Additional...>) {
  using detail::operator+;
  // A name shared by reduction and exploration denotes the reduction declaration in the named registry.
  return (listed + ... +
          std::conditional_t<detail::hasPrintedName<Additional>(RuleList<Listed...>{}), RuleList<>,
                             RuleList<Additional>>{});
}

} // namespace marble::normalize::declaration
