#pragma once

#include "Normalize/Declarations/FixedString.h"
#include "Normalize/Declarations/Language.h"
#include "Normalize/Declarations/WaitConditions.h"

namespace marble::declaration {
using marble::detail::FixedString;

// One independently authored alternative of a rule.
struct Case {};
template <class... Alternatives> struct Cases {};

namespace detail {
template <class> inline constexpr bool isCaseOption = false;
template <class... Alternatives> inline constexpr bool isCaseOption<Cases<Alternatives...>> = true;

template <class... Options> struct RuleOptions;
template <> struct RuleOptions<> {
  using ListedCases = void;
  using ListedWaits = WaitsFor<>;
};
template <class... Alternatives> struct RuleOptions<Cases<Alternatives...>> : RuleOptions<> {
  using ListedCases = Cases<Alternatives...>;
};
template <class... Dependencies> struct RuleOptions<WaitsFor<Dependencies...>> : RuleOptions<> {
  using ListedWaits = WaitsFor<Dependencies...>;
};
template <class... Alternatives, class... Dependencies>
struct RuleOptions<Cases<Alternatives...>, WaitsFor<Dependencies...>> {
  using ListedCases = Cases<Alternatives...>;
  using ListedWaits = WaitsFor<Dependencies...>;
};
template <class... Dependencies, class... Alternatives>
struct RuleOptions<WaitsFor<Dependencies...>, Cases<Alternatives...>>
    : RuleOptions<Cases<Alternatives...>, WaitsFor<Dependencies...>> {};

struct RuleDeclaration {};
} // namespace detail

// A named rewrite rule. For example, Rule<"constant extraction", WaitsFor<EntrySum>>.
template <FixedString Name, class... Options> struct Rule : detail::RuleDeclaration {
  static_assert(((detail::isCaseOption<Options> || detail::isWaitOption<Options>) && ...),
                "use Cases<...> and WaitsFor<...> as rule options");
  static_assert((0 + ... + detail::isCaseOption<Options>) <= 1 && (0 + ... + detail::isWaitOption<Options>) <= 1,
                "write each rule option once");
  static constexpr std::string_view name = Name.view();
  using OptionsInUse = detail::RuleOptions<Options...>;
};

namespace detail {

template <class Header>
concept NamedRule = std::derived_from<Header, RuleDeclaration>;

template <class Result, class Owner> auto memberOwner(Result (Owner::*)() const) -> std::type_identity<Owner>;
template <class Result, class Owner> auto memberOwner(Result (Owner::*)() const &) -> std::type_identity<Owner>;

template <class Header>
concept HasLeftSide = requires(const Header &header) {
  { header.lhs() } -> std::same_as<Pattern>;
  memberOwner<Pattern>(&Header::lhs);
};
template <class Header>
concept HasRightSide = requires(const Header &header) {
  requires std::same_as<decltype(header.rhs()), Formula> || std::same_as<decltype(header.rhs()), Matrix>;
  memberOwner<decltype(header.rhs())>(&Header::rhs);
};
template <class Header>
concept HasCondition = requires(const Header &header) {
  { header.when() } -> std::same_as<Condition>;
  memberOwner<Condition>(&Header::when);
};
template <class Header>
concept HasBooleanCondition = requires(const Header &header) {
  { header.when() } -> std::same_as<bool>;
};
template <class Header>
concept OwnsCaseMembers = requires(const Header &header) {
  { memberOwner<Pattern>(&Header::lhs) } -> std::same_as<std::type_identity<Header>>;
  { memberOwner<decltype(header.rhs())>(&Header::rhs) } -> std::same_as<std::type_identity<Header>>;
  { memberOwner<Condition>(&Header::when) } -> std::same_as<std::type_identity<Header>>;
};

template <class Header> consteval bool checkCondition() {
  if constexpr (HasBooleanCondition<Header>) {
    static_assert(HasCondition<Header>, "a condition is proved by the framework, not tested: return it");
  } else {
    static_assert(HasCondition<Header>, "Declare Condition when() const; with no condition it returns true.");
  }
  return HasCondition<Header>;
}

template <class Header> consteval bool checkRuleMembers() {
  static_assert(HasLeftSide<Header>, "Declare Pattern lhs() const.");
  static_assert(HasRightSide<Header>, "Declare Matrix or Formula rhs() const.");
  constexpr bool hasCondition = checkCondition<Header>();
  if constexpr (HasLeftSide<Header> && HasRightSide<Header> && hasCondition && std::derived_from<Header, Case>) {
    static_assert(OwnsCaseMembers<Header>,
                  "a case writes its own lhs(), rhs() and when(); share logic through a free function");
    return OwnsCaseMembers<Header>;
  }
  return HasLeftSide<Header> && HasRightSide<Header> && hasCondition;
}

template <class... Alternatives> consteval bool checkCases(Cases<Alternatives...>) {
  static_assert(sizeof...(Alternatives) > 0, "name at least one case in Cases");
  static_assert((std::derived_from<Alternatives, Case> && ...), "derive each case from Case");
  return (checkRuleMembers<Alternatives>() && ...);
}

template <class... Dependencies> consteval bool checkWaits(WaitsFor<Dependencies...>) {
  static_assert((NamedRule<Dependencies> && ...), "name a rule in WaitsFor");
  return (NamedRule<Dependencies> && ...);
}

template <NamedRule Header> consteval bool checkRule() {
  using Options = Header::OptionsInUse;
  constexpr bool waitsAreRules = checkWaits(typename Options::ListedWaits{});
  if constexpr (std::same_as<typename Options::ListedCases, void>) {
    return checkRuleMembers<Header>() && waitsAreRules;
  } else {
    static_assert(
        !requires { &Header::lhs; } && !requires(const Header &header) { header.lhs(); } &&
            !requires { &Header::rhs; } && !requires(const Header &header) { header.rhs(); } &&
            !requires { &Header::when; } && !requires(const Header &header) { header.when(); },
        "write lhs(), rhs() and when() or list Cases<...>");
    return checkCases(typename Options::ListedCases{}) && waitsAreRules;
  }
}

} // namespace detail
} // namespace marble::declaration
