#pragma once

#include "Normalize/Declarations/FixedString.h"
#include "Normalize/Declarations/LegacyLanguage.h"
#include "Normalize/Declarations/RuleShape.h"
#include "llvm/Support/TypeName.h"

#include <algorithm>
#include <array>
#include <concepts>
#include <string_view>
#include <type_traits>

namespace marble::normalize::declaration {

struct AlsoApply {};
struct OnlyAsWritten {};

template <class Declaration> constexpr bool alsoAppliesUnderTranspose() {
  if constexpr (requires { typename Declaration::transpose; }) {
    static_assert(std::same_as<typename Declaration::transpose, AlsoApply> ||
                  std::same_as<typename Declaration::transpose, OnlyAsWritten>);
    return std::same_as<typename Declaration::transpose, AlsoApply>;
  }
  return false;
}

using marble::detail::FixedString;

namespace detail {

// An omitted guard inherits this type. An overload set hides it, even when neither taking its address nor
// calling it can select an overload.
struct OptionalConditionDeclaration {
  struct when;
};

} // namespace detail

// A placeholder condition may retain the address of a member of its declaration.
struct Case : detail::OptionalConditionDeclaration {
  Case() = default;
  Case(const Case &) = delete;
  Case &operator=(const Case &) = delete;
  Case(Case &&) = delete;
  Case &operator=(Case &&) = delete;
};

template <class... CasesInOrder> struct Cases {};
template <class... CasesInOrder> class Each<Cases<CasesInOrder...>> {};

template <FixedString Name> struct Rule;

namespace detail {

template <class Result, class Owner> void acceptsConstNoArgumentMethod(Result (Owner::*)() const);
template <class Result, class Owner> void acceptsConstNoArgumentMethod(Result (Owner::*)() const &);

} // namespace detail

template <class Declaration>
concept RuleCase = std::derived_from<Declaration, Case>;
// A rule of either form: Rule<Name> below or a header's Rule<"name", Options...> (Rule.h); each is the other's
// NamedRule, so that one can wait for, apply or compose with the other.
template <class Declaration>
concept NamedRule = std::derived_from<Declaration, ::marble::declaration::detail::RuleDeclaration> && requires {
  { Declaration::name } -> std::convertible_to<std::string_view>;
};

template <class Declaration>
concept DeclaresLeftSide = requires { &Declaration::lhs; } || requires(Declaration &rule) { rule.lhs(); };
template <class Declaration>
concept DeclaresRightSide = requires { &Declaration::rhs; } || requires(Declaration &rule) { rule.rhs(); };
template <class Declaration>
concept OmitsCondition =
    requires { requires std::same_as<typename Declaration::when, detail::OptionalConditionDeclaration::when>; };

template <class Declaration>
concept HasConstLeftSide = requires(const Declaration &rule) {
  detail::acceptsConstNoArgumentMethod<decltype(rule.lhs()), Declaration>(&Declaration::lhs);
};
template <class Declaration>
concept HasConstRightSide = requires(const Declaration &rule) {
  detail::acceptsConstNoArgumentMethod<decltype(rule.rhs()), Declaration>(&Declaration::rhs);
};
template <class Declaration>
concept HasConstCondition = requires(const Declaration &rule) {
  detail::acceptsConstNoArgumentMethod<decltype(rule.when()), Declaration>(&Declaration::when);
};

template <class Result>
concept FormulaPattern = std::derived_from<std::remove_cvref_t<Result>, Formula>;
template <class Result>
concept MatrixPattern = std::derived_from<std::remove_cvref_t<Result>, Matrix>;
template <class Result>
concept PatternSide = MatrixPattern<Result> || FormulaPattern<Result>;
template <class Declaration>
concept HasLeftPattern = HasConstLeftSide<Declaration> && requires(const Declaration &rule) {
  { rule.lhs() } -> PatternSide;
};
template <class Declaration>
concept HasRightPattern = HasConstRightSide<Declaration> && requires(const Declaration &rule) {
  { rule.rhs() } -> PatternSide;
};
template <class Declaration>
concept HasBooleanCondition = HasConstCondition<Declaration> && requires(const Declaration &rule) {
  { rule.when() } -> std::same_as<bool>;
};
template <class Declaration>
concept OptionalCondition = OmitsCondition<Declaration> || HasBooleanCondition<Declaration>;
namespace detail {

bool conditionHolds(bool condition);

template <OptionalCondition Declaration> bool enabled(const Declaration &declaration) {
  if constexpr (OmitsCondition<Declaration>) {
    return true;
  } else {
    return conditionHolds(declaration.when());
  }
}

} // namespace detail

template <class Declaration>
concept MatchableCase = RuleCase<Declaration> && HasLeftPattern<Declaration> && HasRightPattern<Declaration> &&
                        OptionalCondition<Declaration>;
template <class Declaration>
concept DefaultCase = MatchableCase<Declaration> && std::is_default_constructible_v<Declaration>;
template <class Declaration>
concept FormulaCase = DefaultCase<Declaration> && requires(const Declaration &rule) {
  { rule.lhs() } -> FormulaPattern;
  { rule.rhs() } -> FormulaPattern;
};

template <class Selection> inline constexpr bool listsRuleCases = false;
template <class... Alternatives>
inline constexpr bool listsRuleCases<Cases<Alternatives...>> =
    sizeof...(Alternatives) > 0 && (RuleCase<Alternatives> && ...);
template <class... Alternatives>
inline constexpr bool listsRuleCases<Any<Cases<Alternatives...>>> = listsRuleCases<Cases<Alternatives...>>;
template <class... Alternatives>
inline constexpr bool listsRuleCases<Each<Cases<Alternatives...>>> = listsRuleCases<Cases<Alternatives...>>;
template <class Selection>
concept CaseSelection = listsRuleCases<Selection>;
template <class Declaration>
concept SelectsCases = requires { typename Declaration::cases; };

namespace detail {

template <class Owner, class Declaration, FixedString Instruction> consteval auto declarationError() {
  constexpr bool namedCase = !std::same_as<Owner, Declaration>;
  constexpr std::string_view prefix = NamedRule<Owner> ? "rule '" : "case '";
  constexpr std::string_view name = [] {
    if constexpr (NamedRule<Owner>) {
      return Owner::name;
    } else {
      return std::string_view(llvm::getTypeName<Owner>());
    }
  }();
  constexpr std::string_view casePrefix = namedCase ? "case " : "";
  constexpr std::string_view caseName = [] {
    if constexpr (namedCase) {
      constexpr std::string_view type = llvm::getTypeName<Declaration>();
      constexpr auto separator = type.rfind("::");
      return separator == std::string_view::npos ? type : type.substr(separator + 2);
    } else {
      return std::string_view{};
    }
  }();
  constexpr std::string_view caseSuffix = namedCase ? " must " : "";
  constexpr std::string_view separator = "': ";
  constexpr auto instruction = Instruction.view();
  std::array<char, prefix.size() + name.size() + separator.size() + casePrefix.size() + caseName.size() +
                       caseSuffix.size() + instruction.size()>
      message{};
  auto destination = message.begin();
  for (const auto part : {prefix, name, separator, casePrefix, caseName, caseSuffix, instruction}) {
    destination = std::ranges::copy(part, destination).out;
  }
  return message;
}

#define RULE_DIAGNOSTIC(Name, Text) inline constexpr FixedString Name{Text};
#include "Normalize/Declarations/RuleDiagnostics.def"
#undef RULE_DIAGNOSTIC

template <class Owner, FixedString Instruction, class Declaration = Owner> consteval bool rejectDeclaration() {
  // Clang supports a computed static_assert message in C++23 as an extension.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++26-extensions"
  static_assert(false, declarationError<Owner, Declaration, Instruction>());
#pragma clang diagnostic pop
  return false;
}

template <class Declaration, class Owner = Declaration> consteval bool checkCondition() {
  if constexpr (OptionalCondition<Declaration>) {
    return true;
  } else if constexpr (!HasConstCondition<Declaration>) {
    return rejectDeclaration<Owner, whenSignature, Declaration>();
  } else {
    return rejectDeclaration<Owner, "return bool from when().", Declaration>();
  }
}

template <class Declaration, class Owner = Declaration> consteval bool checkCase() {
  if constexpr (!RuleCase<Declaration>) {
    return rejectDeclaration<Owner, "derive from Case.", Declaration>();
  } else if constexpr (!DeclaresLeftSide<Declaration>) {
    return rejectDeclaration<Owner, "add a Matrix or Formula lhs() const.", Declaration>();
  } else if constexpr (!HasConstLeftSide<Declaration>) {
    return rejectDeclaration<Owner, lhsSignature, Declaration>();
  } else if constexpr (!HasLeftPattern<Declaration>) {
    return rejectDeclaration<Owner, "return Matrix or Formula from lhs().", Declaration>();
  } else if constexpr (!DeclaresRightSide<Declaration>) {
    return rejectDeclaration<Owner, "add a Matrix or Formula rhs() const.", Declaration>();
  } else if constexpr (!HasConstRightSide<Declaration>) {
    return rejectDeclaration<Owner, rhsSignature, Declaration>();
  } else if constexpr (!HasRightPattern<Declaration>) {
    return rejectDeclaration<Owner, "return Matrix or Formula from rhs().", Declaration>();
  } else {
    return checkCondition<Declaration, Owner>();
  }
}

template <class Declaration, class Owner = Declaration, bool EachFactor = false> consteval bool checkAlternative() {
  if constexpr (!checkCase<Declaration, Owner>()) {
    return false;
  } else if constexpr (!DefaultCase<Declaration>) {
    return rejectDeclaration<Owner, "supply a default constructor.", Declaration>();
  } else if constexpr (EachFactor && !FormulaCase<Declaration>) {
    return rejectDeclaration<Owner, "return Formula from lhs() and rhs() when using Each<Cases>.", Declaration>();
  } else {
    return true;
  }
}

template <class Owner, bool EachFactor, class... Alternatives> consteval bool checkCaseList() {
  if constexpr (sizeof...(Alternatives) == 0) {
    return rejectDeclaration<Owner, "name at least one case in Cases.">();
  } else {
    return (checkAlternative<Alternatives, Owner, EachFactor>() && ...);
  }
}

template <class Owner, class... Alternatives> consteval bool checkCases(Cases<Alternatives...>) {
  return checkCaseList<Owner, false, Alternatives...>();
}
template <class Owner, class... Alternatives> consteval bool checkCases(Any<Cases<Alternatives...>>) {
  return checkCases<Owner>(Cases<Alternatives...>{});
}
template <class Owner, class... Alternatives> consteval bool checkCases(Each<Cases<Alternatives...>>) {
  return checkCaseList<Owner, true, Alternatives...>();
}

template <NamedRule Declaration, class... Arguments> consteval bool checkRule() {
  if constexpr (!std::constructible_from<Declaration, Arguments...>) {
    return rejectDeclaration<Declaration, "supply a constructor for the given arguments.">();
  } else if constexpr (SelectsCases<Declaration>) {
    using Selection = typename Declaration::cases;
    if constexpr (requires { checkCases<Declaration>(Selection{}); }) {
      return checkCondition<Declaration>() && checkCases<Declaration>(Selection{});
    } else {
      return rejectDeclaration<Declaration, "use Cases, Any<Cases>, or Each<Cases> for cases.">();
    }
  } else {
    return checkCase<Declaration>();
  }
}

} // namespace detail

} // namespace marble::normalize::declaration
