#pragma once

#include "Normalize/ReductionRules.h"
#include "Saturate/ExplorationDeclaration.h"
#include "Saturate/ExplorationRules.h"

#include "llvm/ADT/StringExtras.h"

#include <concepts>
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <type_traits>
#include <utility>

namespace marble::normalize::testing {
using declaration::Matrix;
using saturate::exploration::FindMatches;

inline Matrix entryPattern(const declaration::Formula &formula) { return entry_comprehension(formula); }
inline Matrix entryPattern(const Matrix &matrix) { return matrix; }

template <class... Alternatives>
void appendPatterns(declaration::Cases<Alternatives...>, llvm::SmallVectorImpl<Matrix> &patterns) {
  (patterns.push_back(entryPattern(Alternatives().lhs())), ...);
}
template <class Cases> void appendPatterns(declaration::Any<Cases>, llvm::SmallVectorImpl<Matrix> &patterns) {
  appendPatterns(Cases{}, patterns);
}
template <class Cases> void appendPatterns(declaration::Each<Cases>, llvm::SmallVectorImpl<Matrix> &patterns) {
  appendPatterns(Cases{}, patterns);
}

// Whether a bound placeholder holds a given set of parts (RuleContextCost.cpp's padded factors).
using HoldsParts = llvm::function_ref<bool(const declaration::Expression &)>;
// The form a rule is written in, whose words name its placeholders: the old declarations or a header.
enum class RuleForm : std::uint8_t { legacy, header };
// The placeholder of `left` that holds the parts once `left` matches `scope.term`, as its declaration reads; empty
// where none does (RuleContextCost.cpp).
std::string holderIn(declaration::Scope &scope, const Matrix &left, HoldsParts holds, RuleForm form);

template <class Declaration> std::string holderOfDeclaration(declaration::Scope &scope, HoldsParts holds) {
  if constexpr (requires(const Declaration &rule) {
                  { rule.lhs() } -> std::derived_from<Matrix>;
                }) {
    const auto owner = std::make_shared<Declaration>();
    return holderIn(scope, std::as_const(*owner).lhs(), holds, RuleForm::legacy);
  } else {
    return {};
  }
}
template <class... Alternatives>
std::string holderOfCases(declaration::Scope &scope, HoldsParts holds, declaration::Cases<Alternatives...>) {
  std::string found;
  ((found = found.empty() ? holderOfDeclaration<Alternatives>(scope, holds) : found), ...);
  return found;
}
template <class Cases> std::string holderOfCases(declaration::Scope &scope, HoldsParts holds, declaration::Any<Cases>) {
  return holderOfCases(scope, holds, Cases{});
}
template <class Cases>
std::string holderOfCases(declaration::Scope &scope, HoldsParts holds, declaration::Each<Cases>) {
  return holderOfCases(scope, holds, Cases{});
}
template <class Declaration> std::string holderOf(declaration::Scope &scope, HoldsParts holds) {
  if constexpr (declaration::SelectsCases<Declaration>) {
    return holderOfCases(scope, holds, typename Declaration::cases{});
  } else {
    return holderOfDeclaration<Declaration>(scope, holds);
  }
}
// The same for a header: the first case whose left side, a matrix, holds the parts in a placeholder. A case that
// rewrites a factor holds none: the framework writes the other factors beside it.
template <class Header> std::string holderOfHeader(declaration::Scope &scope, HoldsParts holds) {
  std::string found;
  declaration::HeaderRule<Header>::forEachLeftSide([&](const auto &left) {
    if constexpr (std::derived_from<std::remove_cvref_t<decltype(left)>, Matrix>) {
      if (found.empty())
        found = holderIn(scope, left, holds, RuleForm::header);
    }
  });
  return found;
}

struct RegisteredRule {
  std::string_view name;
  std::string family;
  FindMatches find;
  llvm::SmallVector<Matrix> (*patterns)();
  void (Queries::*prepare)() = nullptr;
  bool alsoApply = false;
  bool onlyAsWritten = false;
  std::string (*holder)(declaration::Scope &, HoldsParts) = nullptr;
  RuleForm form = RuleForm::legacy;
  // A header's overlapping requirements at a term (HeaderRule.h, requirementOverlapAt); null for a rule of the old
  // form.
  std::optional<std::string_view> (*overlap)(Queries &, TermId) = nullptr;
  FindMatches findBeforeWaits = nullptr;
};

inline void PrintTo(const RegisteredRule &rule, std::ostream *out) { *out << rule.family << " rule " << rule.name; }

template <class T> void collect(llvm::SmallVectorImpl<RegisteredRule> &rules, T *) {
  if constexpr (declaration::RuleHeader<T>) {
    rules.push_back({T::name, {}, &declaration::findScheduled<T>, [] {
                       llvm::SmallVector<Matrix> patterns;
                       declaration::HeaderRule<T>::forEachLeftSide(
                           [&](const auto &left) { patterns.push_back(entryPattern(left)); });
                       return patterns;
                     }});
    rules.back().overlap = &declaration::requirementOverlapAt<T>;
    rules.back().findBeforeWaits = &declaration::HeaderRule<T>::find;
    rules.back().holder = &holderOfHeader<T>;
    rules.back().form = RuleForm::header;
  } else {
    rules.push_back({T::name, {}, &declaration::findMatches<T>, [] {
                       llvm::SmallVector<Matrix> patterns;
                       if constexpr (declaration::SelectsCases<T>) {
                         appendPatterns(typename T::cases{}, patterns);
                       } else {
                         patterns.push_back(entryPattern(T().lhs()));
                       }
                       return patterns;
                     }});
    rules.back().alsoApply = declaration::alsoAppliesUnderTranspose<T>();
    if constexpr (requires { typename T::transpose; })
      rules.back().onlyAsWritten = std::same_as<typename T::transpose, declaration::OnlyAsWritten>;
    rules.back().holder = &holderOf<T>;
  }
}
template <class T, auto Prepare>
void collect(llvm::SmallVectorImpl<RegisteredRule> &rules, saturate::WithReading<T, Prepare> *) {
  collect(rules, static_cast<T *>(nullptr));
  rules.back().prepare = Prepare;
}
template <class T, class Retained>
void collect(llvm::SmallVectorImpl<RegisteredRule> &rules, saturate::WithGuardedQuotients<T, Retained> *) {
  collect(rules, static_cast<T *>(nullptr));
}
template <class... Ts> void collect(llvm::SmallVectorImpl<RegisteredRule> &rules, RuleList<Ts...> *) {
  (collect(rules, static_cast<Ts *>(nullptr)), ...);
}

template <class AdditionalRules> auto registeredRules(AdditionalRules *) {
  llvm::SmallVector<RegisteredRule> rules;
  const auto append = [&](auto *list, std::string_view family) {
    const auto start = rules.size();
    collect(rules, list);
    for (auto &rule : llvm::MutableArrayRef(rules).drop_front(start)) {
      rule.family = family;
    }
  };
  append(static_cast<ReductionRules *>(nullptr), "Reduction");
  append(static_cast<saturate::ExplorationRules *>(nullptr), "Exploration");
  append(static_cast<AdditionalRules *>(nullptr), "Tutorial");
  return rules;
}

inline std::string ruleTestName(const RegisteredRule &rule) {
  auto name = rule.family;
  for (const auto letter : rule.name)
    if (llvm::isAlnum(letter))
      name += letter;
  return name;
}

} // namespace marble::normalize::testing
