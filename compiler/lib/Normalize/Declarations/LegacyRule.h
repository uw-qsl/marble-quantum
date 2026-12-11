#pragma once

#include "Normalize/Declarations/LegacyWaitConditions.h"
#include "Normalize/Declarations/Matching.h"
#include "Normalize/Rule.h"
#include "marble/Support/Check.h"
#include "marble/math/CompactViews.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/SaveAndRestore.h"

#include <algorithm>
#include <array>
#include <compare>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace marble::normalize::declaration {

template <NamedRule Declaration, class... Alternatives> struct WithCases : Declaration {
  using original_declaration = Declaration;
  using cases = Cases<Alternatives...>;
  [[nodiscard]] bool when() const { return true; }
};

namespace detail {

template <class Conditions> struct SaveWaitBindings {
  static void markFilledWaits(Redex &, const auto &) {}
};

template <class Condition, auto... Placeholders> struct SaveWaitBindings<WhenFilled<Condition, Placeholders...>> {
  static void markFilledWaits(Redex &redex, const auto &declaration) {
    if ((!(declaration.*Placeholders).empty() || ...)) {
      redex.filledWaits.push_back(&WhenFilled<Condition, Placeholders...>::key);
    }
  }
};

template <class... Conditions> struct SaveWaitBindings<Or<Conditions...>> {
  static void markFilledWaits(Redex &redex, const auto &declaration) {
    (SaveWaitBindings<Conditions>::markFilledWaits(redex, declaration), ...);
  }
};

template <class Recipe> Redex savedRight(Scope &scope, Recipe &&recipe, MatrixGroupReading reading = {}) {
  Redex redex{.term = scope.term,
              .positions = {scope.positions.begin(), scope.positions.end()},
              .oneOccurrence = scope.selectedOccurrence.has_value(),
              .readsOfItsAnswer = scope.readsInOrder,
              .readsToFindIt = scope.readsInOrder ? scope.readsInOrder->size() : 0,
              .operandCount = static_cast<std::uint32_t>(scope.queries.terms().at(scope.term).operands.size()),
              .operands = scope.operands};
  if (!scope.inspect || scope.selectedFactor) {
    redex.readRight = [term = scope.term, reason = scope.workReason, reduce = scope.reduce,
                       matrixChoices = scope.matrixChoices, matrixClass = scope.matrixClass,
                       flattenedSum = scope.flattenedSum, publishEquivalent = scope.publishEquivalent,
                       orientation = scope.orientation, bindings = scope.releaseBindings(),
                       remainder = scope.groupRemainder, reading = std::move(reading),
                       comprehension = scope.comprehension, factor = scope.selectedFactor,
                       entryFactors = scope.entryFactors, leftSideWritten = scope.leftSideWritten,
                       recipe = std::forward<Recipe>(recipe)](Queries &queries, const Env &env, Operands operands,
                                                              Redex::ReadRight read) {
      Scope writing{.queries = queries,
                    .term = term,
                    .env = env,
                    .workReason = reason,
                    .reduce = reduce,
                    .matrixChoices = matrixChoices,
                    .matrixClass = matrixClass,
                    .flattenedSum = flattenedSum,
                    .publishEquivalent = publishEquivalent,
                    .orientation = orientation,
                    .matchedGroups = reading.groups,
                    .comprehension = comprehension,
                    .selectedFactor = factor,
                    .entryFactors = entryFactors,
                    .operands = operands,
                    .leftSideWritten = leftSideWritten};
      const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &writing);
      for (const auto &binding : bindings) {
        binding->scope = &writing;
      }
      const llvm::scope_exit release([&] {
        for (const auto &binding : bindings) {
          binding->scope = nullptr;
        }
      });
      std::optional<llvm::SaveAndRestore<std::vector<TermId>>> writtenRemainder;
      std::optional<llvm::SaveAndRestore<llvm::SmallVector<std::size_t>>> remainderPositions;
      if (remainder) {
        writtenRemainder.emplace(remainder->matrices, reading.remainder);
        remainderPositions.emplace(remainder->matrixPositions, reading.remainderPositions);
      }
      const Matrix right = [&] {
        if constexpr (FormulaPattern<decltype(recipe())>) {
          return replaceEntryFactor(writing, recipe());
        } else {
          return recipe();
        }
      }();
      if (writing.failed) {
        return mlir::failure();
      }
      return mlir::success(mlir::succeeded(read(right, writing)) && !writing.failed);
    };
  }
  return redex;
}

// One attempt of a rule: one case, at one position. An attempt that had to read an operand not yet normal keeps no
// redex, since its when() ran on an answer that was not one (readOperand).
template <MatchableCase Declaration>
Matches fill(Scope &scope, const std::shared_ptr<Declaration> &declaration, llvm::function_ref<bool()> enabledOutside) {
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  const auto &pattern = std::as_const(*declaration);
  const auto left = pattern.lhs();
  const llvm::SaveAndRestore written(scope.leftSideWritten, isMarkedWritten(left));
  scope.attemptNotedAnOperand = false;
  scope.attemptUndecided = false;
  const bool found = matches(scope, left, [&] { return enabled(pattern) && enabledOutside(); });
  if (scope.failed) {
    return mlir::failure();
  }
  if (!found) {
    scope.groupRemainder.reset();
    return std::vector<Redex>{};
  }
  if (scope.attemptNotedAnOperand || scope.attemptUndecided) { // what it bound is not kept either
    (void)scope.releaseBindings();
    scope.groupReadings.clear();
    scope.groupRemainder.reset();
    return std::vector<Redex>{};
  }
  scope.foundRedexWithoutNotes = true;
  const auto save = [&](MatrixGroupReading reading) {
    auto redex =
        savedRight(scope, [matched = declaration] { return std::as_const(*matched).rhs(); }, std::move(reading));
    if constexpr (requires { typename Declaration::waits_for; } && checkWaits<Declaration>()) {
      SaveWaitBindings<typename Declaration::waits_for>::markFilledWaits(redex, *declaration);
    }
    return redex;
  };
  std::vector<Redex> matches;
  if (scope.groupReadings.empty()) {
    matches.push_back(save({}));
    return matches;
  }
  const auto bindings = scope.releaseBindings();
  for (auto &reading : scope.groupReadings) {
    for (const auto &binding : bindings) {
      scope.attach(binding);
    }
    matches.push_back(save(std::move(reading)));
  }
  scope.groupReadings.clear();
  scope.groupRemainder.reset();
  return matches;
}

// The matches a rule found at several terms of an entry, each with its term (first_in_fixed_order).
using MatchesByTerm = std::vector<std::pair<math::ExprId, std::vector<Redex>>>;

// Of `found`, the matches at the term whose canonical form comes first in marble_math's canonical order: an order of
// values, never of positions. Matches at one term alone are that term's, with no canonical form asked for.
inline Matches firstInFixedOrder(Scope &scope, MatchesByTerm found) {
  if (found.empty()) {
    return std::vector<Redex>{};
  }
  std::size_t first = 0;
  if (found.size() >= 2) {
    std::optional<math::PolyId> least;
    for (std::size_t position = 0; position < found.size(); ++position) {
      MARBLE_CHECK(canonical, scope.queries.canonicalIn(scope.entry(), scope.env, found[position].first));
      if (!least || scope.queries.context().compare(*canonical, *least) == std::strong_ordering::less) {
        least = *canonical;
        first = position;
      }
    }
  }
  return std::move(found[first].second);
}

template <MatchableCase Declaration>
Matches fillAll(Scope &scope, const std::shared_ptr<Declaration> &declaration,
                llvm::function_ref<bool()> enabledOutside) {
  std::vector<Redex> matches;
  bool entryFormula = false;
  std::optional<EntryBinder> binder;
  if constexpr (std::is_default_constructible_v<Declaration>) {
    std::optional<MatrixAlternatives> alternatives;
    const auto &rule = std::as_const(*declaration);
    if constexpr (FormulaPattern<decltype(rule.lhs())>) {
      entryFormula = true;
    } else {
      const auto &pattern = rule.lhs();
      binder = entryBinder(pattern);
      entryFormula = binder.has_value();
      if (!entryFormula) {
        alternatives = matrixAlternatives(scope, pattern);
      }
    }
    if (entryFormula) {
      auto candidates = formulaSumFactors(scope);
      if (binder) {
        keepPossibleBinders(scope, *binder, candidates);
      }
      if (scope.failed) {
        return mlir::failure();
      }
      // With first_in_fixed_order, the matches at each sum factor that matches, for firstInFixedOrder.
      MatchesByTerm inFixedOrder;
      // Each sum factor is a piece of its own: its attempts share no reading with those at another.
      const llvm::SaveAndRestore unshared(scope.sharedReading, static_cast<SharedReading *>(nullptr));
      for (const auto position : candidates) {
        scope.selectedFactor = position;
        scope.positions.clear();
        auto filled = fill(scope, std::make_shared<Declaration>(), enabledOutside);
        if (mlir::failed(filled)) {
          return mlir::failure();
        }
        if (filled->empty()) {
          continue;
        }
        if (binder && binder->byValue) {
          inFixedOrder.emplace_back((*scope.entryFactors)[position], *std::move(filled));
          continue;
        }
        llvm::append_range(matches, llvm::make_range(std::make_move_iterator(filled->begin()),
                                                     std::make_move_iterator(filled->end())));
        if (binder && binder->first) {
          break;
        }
      }
      MARBLE_CHECK(first, firstInFixedOrder(scope, std::move(inFixedOrder)));
      llvm::append_range(
          matches, llvm::make_range(std::make_move_iterator(first->begin()), std::make_move_iterator(first->end())));
      scope.selectedFactor.reset();
      scope.entryFactors.reset();
      return matches;
    }
    if (alternatives) {
      for (std::uint32_t position = 0; position < alternatives->positions; ++position) {
        Scope candidate{.queries = scope.queries,
                        .term = scope.term,
                        .env = scope.env,
                        .inspect = scope.inspect,
                        .matrixPosition = position,
                        .operands = scope.operands,
                        .operandReads = std::move(scope.operandReads),
                        .foundRedexWithoutNotes = scope.foundRedexWithoutNotes,
                        .readsInOrder = scope.readsInOrder,
                        .equalOperands = std::move(scope.equalOperands),
                        .operandEnvs = std::move(scope.operandEnvs)};
        MARBLE_CHECK(filled, fill(candidate, std::make_shared<Declaration>(), enabledOutside));
        scope.operandsRead += candidate.operandsRead;
        scope.operandReads = std::move(candidate.operandReads);
        scope.foundRedexWithoutNotes = candidate.foundRedexWithoutNotes;
        scope.notedAnOperand = scope.notedAnOperand || candidate.notedAnOperand;
        scope.readsInOrder = std::move(candidate.readsInOrder);
        scope.equalOperands = std::move(candidate.equalOperands);
        scope.operandEnvs = std::move(candidate.operandEnvs);
        if (candidate.patternRefusal) {
          scope.patternRefusal = candidate.patternRefusal;
        }
        if (!filled->empty()) {
          llvm::append_range(matches, llvm::make_range(std::make_move_iterator(filled->begin()),
                                                       std::make_move_iterator(filled->end())));
          if (alternatives->firstOnly) {
            break;
          }
        }
      }
      return matches;
    }
  }
  return fill(scope, declaration, enabledOutside);
}

using ReadFormula = std::function<Formula()>;

// The entry whose factors are `written`, each replaced where `replaced` holds a formula: one step over its factors.
inline Matrix entryWithFactorsReplaced(llvm::ArrayRef<Formula> written,
                                       llvm::ArrayRef<std::optional<Formula>> replaced) {
  llvm::SmallVector<Formula> factors;
  llvm::SmallVector<FormulaReplacement> replacements;
  for (const auto &[factor, replacement] : llvm::zip_equal(written, replaced)) {
    factors.push_back(replacement.value_or(factor));
    if (replacement) {
      replacements.push_back({.from = factor, .to = *replacement});
    }
  }
  const Formula body = product(factors);
  return entry_comprehension(substitute(body, replacements).value_or(body));
}

template <FormulaCase Alternative> ReadFormula fillFactorCase(Scope &scope, math::ExprId factor) {
  auto declaration = std::make_shared<Alternative>();
  const auto &rule = std::as_const(*declaration);
  const llvm::SaveAndRestore currentAttempt(scope.attemptUndecided, false);
  if (!matchFormula(scope, factor, rule.lhs()) || !enabled(rule) || scope.attemptUndecided) {
    return {};
  }
  return [matched = std::move(declaration)] { return std::as_const(*matched).rhs(); };
}

template <OptionalCondition Declaration, FormulaCase... CasesInOrder>
Matches fillCases(Scope &scope, const Declaration &declaration, Each<Cases<CasesInOrder...>>) {
  const auto &term = scope.queries.terms().at(scope.term);
  if (term.kind != Kind::comp) {
    return std::vector<Redex>{};
  }
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  if (!enabled(declaration)) {
    return scope.failed ? Matches(mlir::failure()) : Matches(std::vector<Redex>{});
  }
  // A per-factor case reads the written occurrence. The scoped reading of a
  // sign may have already erased an even summand that the rule needs to see.
  MARBLE_CHECK(factors, scope.queries.writtenFactors(term.formula));
  llvm::SmallVector<std::pair<Formula, ReadFormula>> right;
  bool changed = false;
  for (const auto factor : *factors) {
    ReadFormula replacement;
    for (auto fillCase : std::array{&fillFactorCase<CasesInOrder>...}) {
      replacement = fillCase(scope, factor);
      if (scope.failed) {
        return mlir::failure();
      }
      if (replacement) {
        changed = true;
        break;
      }
    }
    if (!scope.inspect) {
      right.emplace_back(readFormula(scope, factor), std::move(replacement));
    }
  }
  if (!changed) {
    return std::vector<Redex>{};
  }
  return std::vector{savedRight(scope, [right = std::move(right)] {
    llvm::SmallVector<Formula> written;
    llvm::SmallVector<std::optional<Formula>> replaced;
    for (const auto &[factor, replacement] : right) {
      written.push_back(factor);
      replaced.push_back(replacement ? std::optional(as_value(replacement())) : std::nullopt);
    }
    return entryWithFactorsReplaced(written, replaced);
  })};
}

template <DefaultCase Alternative>
mlir::LogicalResult fillChoices(
    Scope &scope, std::vector<Redex> &matches, llvm::function_ref<bool()> enabledOutside = [] { return true; }) {
  llvm::SmallVector<std::size_t> positions;
  std::size_t occurrence = 0;
  // Where one Any is tried at each term, the other terms go to the same placeholders each time (TermAssignment).
  TermAssignment assignment;
  const llvm::SaveAndRestore assigned(scope.termAssignment, &assignment);
  // The attempts share the first one's reading of what no candidate changes (SharedReading); what it read is released
  // with the last of them.
  SharedReading shared;
  const llvm::SaveAndRestore sharing(scope.sharedReading, &shared);
  const llvm::scope_exit release([&] {
    for (const auto &attached : shared.attached) {
      if (const auto expression = attached.lock(); expression && expression->scope == &scope) {
        expression->scope = nullptr;
      }
    }
  });
  // With first_in_fixed_order around the Any, the matches at each term the rule matches at, for firstInFixedOrder.
  MatchesByTerm inFixedOrder;
  for (;;) {
    llvm::SmallVector<ExpressionRef> choices;
    const auto alternative = [&] {
      const llvm::SaveAndRestore registration(literalChoices, &choices);
      return std::make_shared<Alternative>();
    }();
    if constexpr (requires { alternative->reading(); }) {
      if (shared.reader == nullptr) {
        shared.attempt = alternative;
        shared.reader = &alternative->reading();
      }
    }
    if (positions.empty()) {
      positions.resize(choices.size());
    }
    for (const auto &[position, choice] : llvm::zip_equal(positions, choices)) {
      if (choice->choices.empty()) {
        return mlir::success();
      }
      choice->literal = choice->choices[position];
      scope.attach(choice);
    }
    std::optional<std::size_t> occurrences;
    std::optional<math::ExprId> takenInFixedOrder;
    const auto &rule = std::as_const(*alternative);
    if constexpr (MatrixPattern<decltype(rule.lhs())>) {
      const auto &pattern = rule.lhs();
      occurrences = formulaOccurrences(scope, pattern);
      if (occurrences && occurrence < *occurrences) {
        takenInFixedOrder = termTakenInFixedOrder(scope, pattern, occurrence);
      }
    }
    if (occurrences == 0) {
      return mlir::success(!scope.failed);
    }
    const llvm::SaveAndRestore selected(scope.selectedOccurrence,
                                        occurrences ? std::optional(occurrence) : std::nullopt);
    scope.positions.clear();
    MARBLE_CHECK(matched, fillAll(scope, alternative, enabledOutside));
    if (takenInFixedOrder) {
      if (!matched->empty()) {
        inFixedOrder.emplace_back(*takenInFixedOrder, *std::move(matched));
      }
    } else {
      llvm::append_range(matches, llvm::make_range(std::make_move_iterator(matched->begin()),
                                                   std::make_move_iterator(matched->end())));
    }
    if (occurrences && ++occurrence < *occurrences) {
      continue;
    }
    MARBLE_CHECK(first, firstInFixedOrder(scope, std::exchange(inFixedOrder, {})));
    llvm::append_range(
        matches, llvm::make_range(std::make_move_iterator(first->begin()), std::make_move_iterator(first->end())));
    occurrence = 0;
    assignment.placeholderOf.clear();
    std::size_t next = positions.size();
    while (next != 0) {
      --next;
      if (++positions[next] < choices[next]->choices.size()) {
        break;
      }
      positions[next] = 0;
    }
    if (next == 0 && (positions.empty() || positions.front() == 0)) {
      return mlir::success();
    }
  }
}

template <bool StopAfterFirst, OptionalCondition Declaration, DefaultCase... CasesInOrder>
Matches fillCasesInOrder(Scope &scope, const Declaration &declaration, Cases<CasesInOrder...>) {
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  std::vector<Redex> matches;
  const bool applies = [&] {
    if (scope.caseCondition && scope.caseCondition->has_value()) {
      return **scope.caseCondition == math::Tri::true_;
    }
    const bool satisfied = enabled(declaration);
    if (scope.caseCondition && !scope.failed) {
      *scope.caseCondition = scope.attemptUndecided ? math::Tri::unknown
                             : satisfied            ? math::Tri::true_
                                                    : math::Tri::false_;
    }
    return satisfied;
  }();
  if (!applies) {
    return scope.failed ? Matches(mlir::failure()) : Matches(std::move(matches));
  }
  using Fill = mlir::LogicalResult (*)(Scope &, std::vector<Redex> &, llvm::function_ref<bool()>);
  const auto cases = std::array<Fill, sizeof...(CasesInOrder)>{&fillChoices<CasesInOrder>...};
  for (const auto &[position, fill] : llvm::enumerate(cases)) {
    if (scope.selectedCase && position != *scope.selectedCase) {
      continue;
    }
    if (mlir::failed(fill(scope, matches, [] { return true; }))) {
      return mlir::failure();
    }
    if constexpr (StopAfterFirst) {
      if (!matches.empty()) {
        break;
      }
    }
  }
  return matches;
}

template <OptionalCondition Declaration, DefaultCase... CasesInOrder>
Matches fillCases(Scope &scope, const Declaration &declaration, Cases<CasesInOrder...> cases) {
  return fillCasesInOrder<true>(scope, declaration, cases);
}

template <OptionalCondition Declaration, DefaultCase... CasesInOrder>
Matches fillCases(Scope &scope, const Declaration &declaration, Any<Cases<CasesInOrder...>>) {
  return fillCasesInOrder<false>(scope, declaration, Cases<CasesInOrder...>{});
}

} // namespace detail

template <FixedString Name> struct Rule : Case, ::marble::declaration::detail::RuleDeclaration {
  static constexpr std::string_view name = Name.view();

  template <class Target> static bool applies();
  template <class Target> static FormulaCondition applies(const Matrix &input);
  template <class Target, class... Alternatives>
  static FormulaCondition applies(const Matrix &input, Cases<Alternatives...>);
  template <class Target> static Matrix rewritten_by(const Matrix &input);
  template <class Target, class... Alternatives>
  static Matrix rewritten_by(const Matrix &input, Cases<Alternatives...>);

  static Formula where(const Formula &pattern, FormulaCondition condition) {
    return declaration::where(pattern, std::move(condition));
  }

  static auto where(const Each<Formula> &parts, const FormulaCondition &condition) {
    return declaration::where(parts, condition);
  }

  static auto where(const Each<Matrix> &parts, const FormulaCondition &condition) {
    return declaration::where(parts, condition);
  }

  template <auto, class... Values> static Formula where(Values &&...) {
    (void)detail::rejectDeclaration<Rule, detail::callbackPattern>();
    return {};
  }

protected:
  Rule() = default;

private:
  template <NamedRule Declaration, class... Arguments> friend Matches findMatches(Scope &, Arguments &&...);

  template <class Declaration>
  Matches find(this const Declaration &declaration, Scope &scope, const std::shared_ptr<Declaration> &owner) {
    auto filled = [&]() -> Matches {
      if constexpr (SelectsCases<Declaration>) {
        return detail::fillCases(scope, declaration, typename Declaration::cases{});
      } else {
        return detail::fillAll(scope, owner, [] { return true; });
      }
    }();
    if (mlir::succeeded(filled) && filled->empty() && scope.patternRefusal) {
      filled->push_back({.term = scope.term, .patternRefusal = scope.patternRefusal});
    }
    return filled;
  }
};

// Whether a left side of the rule, of any of its cases, is a sum (no reduction rule's may be, since
// reduction reads a written sum's summands before they are normal; OperandReadsTest checks ReductionRules).
template <class Declaration> bool someLeftSideIsASum();

namespace detail {
template <class... Alternatives> bool someCaseIsASum(Cases<Alternatives...>) {
  return (someLeftSideIsASum<Alternatives>() || ...);
}
template <class... Alternatives> bool someCaseIsASum(Any<Cases<Alternatives...>>) {
  return someCaseIsASum(Cases<Alternatives...>{});
}
template <class... Alternatives> bool someCaseIsASum(Each<Cases<Alternatives...>>) {
  return someCaseIsASum(Cases<Alternatives...>{});
}
} // namespace detail

template <class Declaration> bool someLeftSideIsASum() {
  if constexpr (requires { typename Declaration::cases; }) {
    return detail::someCaseIsASum(typename Declaration::cases{});
  } else {
    return isSumPattern(std::make_shared<Declaration>()->lhs());
  }
}

template <NamedRule Declaration, class... Arguments> Matches findMatches(Scope &scope, Arguments &&...arguments) {
  if constexpr (detail::checkRule<Declaration, Arguments...>() && detail::checkWaits<Declaration>()) {
    const auto owner = std::make_shared<Declaration>(std::forward<Arguments>(arguments)...);
    return owner->find(scope, owner);
  }
  return mlir::failure();
}

} // namespace marble::normalize::declaration
