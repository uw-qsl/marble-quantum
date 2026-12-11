#pragma once

#include "Normalize/Declarations/HeaderRule.h"
#include "Normalize/Declarations/LegacyRule.h"
#include "marble/Support/Check.h"

namespace marble::normalize {

template <declaration::NamedRule RuleClass> constexpr Rule makeRule();
template <declaration::NamedRule RuleClass> inline constexpr Rule ruleFor = makeRule<RuleClass>();

namespace declaration::detail {

template <class Condition> struct Waits {
  static mlir::FailureOr<bool> holds(Queries &queries, TermId term, const Env &env, Operands operands,
                                     std::string_view waiting = {}, const Redex * = nullptr) {
    if (skipsRuleWait(waiting, Condition::name)) {
      return false;
    }
    // A rule named in waits_for counts when it could apply to this term now (couldApplyNow). The chain of waits is
    // acyclic (checked when the order is sorted), so this asks at most as many rules as the chain is long; a wait only
    // removes applications.
    return couldApplyNow(ruleFor<Condition>, queries, term, env, operands);
  }
};

// The rule waits while any rule it names could apply.
template <class... Conditions> struct Waits<Or<Conditions...>> {
  static mlir::FailureOr<bool> holds(Queries &queries, TermId term, const Env &env, Operands operands,
                                     std::string_view waiting = {}, const Redex *match = nullptr) {
    using Check = mlir::FailureOr<bool> (*)(Queries &, TermId, const Env &, Operands, std::string_view, const Redex *);
    for (Check check : std::array<Check, sizeof...(Conditions)>{&Waits<Conditions>::holds...}) {
      MARBLE_CHECK(ready, check(queries, term, env, operands, waiting, match));
      if (*ready) {
        return true;
      }
    }
    return false;
  }
};

template <class Condition, auto... Placeholders> struct Waits<WhenFilled<Condition, Placeholders...>> {
  static mlir::FailureOr<bool> holds(Queries &queries, TermId term, const Env &env, Operands operands,
                                     std::string_view waiting, const Redex *match) {
    if (!match || !llvm::is_contained(match->filledWaits, &WhenFilled<Condition, Placeholders...>::key)) {
      return false;
    }
    const auto &family = queries.terms().at(term);
    if (!isFamily(family.kind)) {
      return false;
    }
    return Waits<Condition>::holds(queries, family.operands.front(), operandEnv(queries.terms(), family, env, 0),
                                   operands, waiting);
  }
};

template <class... Rules> Or<Rules...> waitsOfHeader(::marble::declaration::WaitsFor<Rules...>);

// What the scheduler asks before it applies the rule: a header's WaitsFor<A, B> is Or<A, B>; a rule without a header
// says it in waits_for.
template <class RuleClass> consteval auto scheduledWaits() {
  if constexpr (RuleHeader<RuleClass>) {
    return std::type_identity<decltype(waitsOfHeader(typename RuleClass::OptionsInUse::ListedWaits{}))>{};
  } else if constexpr (requires { typename RuleClass::waits_for; }) {
    return std::type_identity<typename RuleClass::waits_for>{};
  } else {
    return std::type_identity<Or<>>{};
  }
}
template <class RuleClass> using ScheduledWaits = typename decltype(scheduledWaits<RuleClass>())::type;

} // namespace declaration::detail

template <declaration::NamedRule RuleClass>
mlir::FailureOr<Matched> findDeclaration(Queries &queries, TermId term, const Env &env, Operands operands, bool inspect,
                                         SubjectOrientation orientation = SubjectOrientation::asWritten) {
  declaration::Scope scope{.queries = queries,
                           .term = term,
                           .env = env,
                           .workReason = RuleClass::name,
                           .orientation = orientation,
                           .inspect = inspect,
                           .operands = operands};
  return declaration::savedMatch(scope, &ruleFor<RuleClass>, [&] {
    if constexpr (declaration::RuleHeader<RuleClass>) {
      return declaration::HeaderRule<RuleClass>::find(scope);
    } else {
      return declaration::findMatches<RuleClass>(scope);
    }
  });
}

template <declaration::NamedRule RuleClass>
mlir::FailureOr<bool> scheduleAllows(Queries &queries, const Redex &redex, const Env &env) {
  if constexpr (declaration::RuleHeader<RuleClass> ||
                (requires { typename RuleClass::waits_for; } && declaration::detail::checkWaits<RuleClass>())) {
    if (skipsRuleWait(RuleClass::name, {})) {
      return true;
    }
    using Waits = declaration::detail::Waits<declaration::detail::ScheduledWaits<RuleClass>>;
    MARBLE_CHECK(wait, Waits::holds(queries, redex.term, env, redex.operands, RuleClass::name, &redex));
    return !*wait;
  }
  return true;
}

template <declaration::NamedRule RuleClass> constexpr Rule makeRule() {
  return {.name = RuleClass::name,
          .findMatches =
              [](Queries &queries, TermId term, const Env &env, Operands operands, SubjectOrientation orientation) {
                return findDeclaration<RuleClass>(queries, term, env, operands, false, orientation);
              },
          .condition = &scheduleAllows<RuleClass>,
          .build = &declaration::writeRightSide,
          .inspect = [](Queries &queries, TermId term, const Env &env,
                        Operands operands) { return findDeclaration<RuleClass>(queries, term, env, operands, true); },
          .selfContainedTerms = []() -> const declaration::HeaderTerms * {
            if constexpr (declaration::RuleHeader<RuleClass> &&
                          std::same_as<declaration::detail::ScheduledWaits<RuleClass>, declaration::Or<>>) {
              return &declaration::headerTerms<RuleClass>();
            }
            return nullptr;
          }};
}

namespace declaration {

// The matches of a header at `scope.term` that its schedule allows (its waits): what exploration applies, as
// reduction does.
template <RuleHeader Header> Matches findScheduled(Scope &scope) {
  MARBLE_CHECK(found, HeaderRule<Header>::find(scope));
  std::vector<Redex> allowed;
  for (Redex &redex : *found) {
    if (!redex.patternRefusal) {
      MARBLE_CHECK(now, ruleFor<Header>.condition(scope.queries, redex, scope.env));
      if (!*now) {
        continue;
      }
    }
    allowed.push_back(std::move(redex));
  }
  return allowed;
}

// Whether the rule or case applies at `scope.term`, read as `scope` reads operands; what it read is added to `scope`'s.
template <class RuleClass> mlir::FailureOr<bool> applies(Scope &scope) {
  if constexpr (NamedRule<RuleClass>) {
    MARBLE_CHECK(matches, findDeclaration<RuleClass>(scope.queries, scope.term, scope.env, scope.operands, true));
    addNestedReads(scope, matches->reads);
    return llvm::any_of(matches->redexes, [](const Redex &redex) { return !redex.patternRefusal; });
  } else if constexpr (detail::checkAlternative<RuleClass>()) {
    scope.inspect = true;
    std::vector<Redex> matches;
    MARBLE_CHECK_OK(detail::fillChoices<RuleClass>(scope, matches));
    return !matches.empty();
  } else {
    return mlir::failure();
  }
}

namespace detail {

template <class Target, class Owner, FixedString Instruction> consteval bool checkComposition() {
  if constexpr (NamedRule<Target>) {
    return true;
  } else if constexpr (RuleCase<Target>) {
    return checkAlternative<Target, Owner>();
  } else {
    return rejectDeclaration<Owner, Instruction>();
  }
}

template <class Target, class Owner, FixedString Instruction, class... Alternatives>
consteval bool checkCompositionCases() {
  if constexpr (NamedRule<Target>) {
    return checkCases<Owner>(Cases<Alternatives...>{});
  } else {
    return rejectDeclaration<Owner, Instruction>();
  }
}

inline constexpr FixedString appliesTargetInstruction{"name a rule or case in applies."};
inline constexpr FixedString rewrittenByTargetInstruction{"name a rule or case in rewritten_by."};

} // namespace detail

template <FixedString Name> template <class Target> bool Rule<Name>::applies() {
  if constexpr (detail::checkComposition<Target, Rule, detail::appliesTargetInstruction>()) {
    auto *scope = FrameworkAccess::currentScope();
    if (scope) {
      Scope nested{.queries = scope->queries, .term = scope->term, .env = scope->env, .operands = scope->operands};
      const bool found = scope->answer(declaration::applies<Target>(nested)).value_or(false);
      addNestedReads(*scope, nested.operandReads); // the same term: what the other rule read, this one read
      return found;
    }
  }
  return false;
}

namespace detail {

// Whether `asks` holds of `input` written out: at some written occurrence of a list it holds where the condition is
// asked of some part, of `input` whole otherwise. What applies<R> asks of a matrix (Rules.cpp).
FormulaCondition appliesToWritten(const Matrix &input, std::function<std::optional<bool>(Scope &, TermId)> asks);

template <class RuleClass> FormulaCondition appliesToMatrix(const Matrix &input) {
  return appliesToWritten(input, [](Scope &scope, TermId term) -> std::optional<bool> {
    if constexpr (NamedRule<RuleClass>) {
      // The composed writer uses the same matched term. Keep its bindings
      // from this guard so the right side can use them directly.
      const auto matched = scope.answer(findDeclaration<RuleClass>(
          scope.queries, term, scope.env, Operands::readAsTheyStand, false, scope.orientation));
      return matched && llvm::any_of(matched->redexes, [](const Redex &redex) { return !redex.patternRefusal; });
    } else {
      // Another term: read once, by this rule, so its own operands are read as they stand.
      Scope nested{.queries = scope.queries, .term = term, .env = scope.env, .orientation = scope.orientation};
      return scope.answer(declaration::applies<RuleClass>(nested));
    }
  });
}

} // namespace detail

// Compose a rule's two sides. The reduction schedule is independent of this application.
template <class RuleClass> mlir::FailureOr<TermId> rewritten_by(Build &build, TermId input, const Env &env) {
  if constexpr (NamedRule<RuleClass>) {
    return composedRightSide(build, ruleFor<RuleClass>, input, env, false);
  } else if constexpr (detail::checkAlternative<RuleClass>()) {
    const auto *outer = FrameworkAccess::currentScope();
    Scope scope{.queries = build.queries(),
                .term = input,
                .env = env,
                .publishEquivalent = outer ? outer->publishEquivalent : PublishEquivalent{},
                .orientation = outer ? outer->orientation : SubjectOrientation::asWritten};
    std::vector<Redex> matched;
    MARBLE_CHECK_OK(detail::fillChoices<RuleClass>(scope, matched));
    std::optional<TermId> first;
    for (const auto &redex : matched) {
      MARBLE_CHECK(right, builtAsTheyStand(build.queries(), redex, writeRightSide(build, redex, env)));
      if (!first) {
        first = *right;
      }
      const bool exploration = scope.publishEquivalent && build.terms().at(input).kind == Kind::comp;
      if (exploration && input != *right) {
        MARBLE_CHECK_OK(scope.publishEquivalent(input, *right, env));
      }
      if (!exploration || !redex.oneOccurrence) {
        break;
      }
    }
    return first.value_or(input);
  } else {
    return mlir::failure();
  }
}

template <FixedString Name> template <class Target> Matrix Rule<Name>::rewritten_by(const Matrix &input) {
  if constexpr (detail::checkComposition<Target, Rule, detail::rewrittenByTargetInstruction>()) {
    return compose(input, [](Build &build, TermId term, const Env &env) {
      return declaration::rewritten_by<Target>(build, term, env);
    });
  }
  return {};
}

template <FixedString Name>
template <class Target, class... Alternatives>
Matrix Rule<Name>::rewritten_by(const Matrix &input, Cases<Alternatives...>) {
  if constexpr (detail::checkCompositionCases<Target, Rule, "name a rule before selecting cases in rewritten_by.",
                                              Alternatives...>()) {
    return rewritten_by<WithCases<Target, Alternatives...>>(input);
  }
  return {};
}

template <FixedString Name> template <class Target> FormulaCondition Rule<Name>::applies(const Matrix &input) {
  if constexpr (detail::checkComposition<Target, Rule, detail::appliesTargetInstruction>()) {
    return detail::appliesToMatrix<Target>(input);
  }
  return FormulaCondition([] { return false; });
}

template <FixedString Name>
template <class Target, class... Alternatives>
FormulaCondition Rule<Name>::applies(const Matrix &input, Cases<Alternatives...>) {
  if constexpr (detail::checkCompositionCases<Target, Rule, "name a rule before selecting cases in applies.",
                                              Alternatives...>()) {
    return applies<WithCases<Target, Alternatives...>>(input);
  }
  return FormulaCondition([] { return false; });
}

} // namespace declaration

template <class Declaration> const Rule *ruleForComposition() {
  if constexpr (::marble::declaration::detail::NamedRule<Declaration>) {
    return &ruleFor<Declaration>;
  } else {
    using CaseRule = ::marble::declaration::Rule<"a rule case", ::marble::declaration::Cases<Declaration>>;
    return &ruleFor<CaseRule>;
  }
}

} // namespace marble::normalize
