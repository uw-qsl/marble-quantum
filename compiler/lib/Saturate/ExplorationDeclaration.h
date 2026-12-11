#pragma once

#include <array>
#include <map>
#include <tuple>

#include "Normalize/RuleAdapter.h"
#include "Saturate/Exploration.h"
#include "marble/Support/Check.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::saturate {

// A guarded inverse power of a difference already vanishes off its inequality support.
// On the complementary equality support, its totalized quotient is zero.
mlir::FailureOr<std::optional<normalize::TermId>>
asQuotientOnEqualitySupport(const Seeded &seeded, const normalize::Term &comp, const normalize::Env &env);

// Give offset families a scope-local binder: the first offset name the scope does not use, so that the families
// opened from a reciprocal of i − j and from its restriction to i > j read one binder. Each weight keeps its written
// spelling (a fallback's α is a bound read from that spelling).
mlir::FailureOr<normalize::TermId> renameOffsetBindersAndDropZeroWeights(const Seeded &seeded,
                                                                         normalize::TermId reading,
                                                                         normalize::TermId right,
                                                                         const normalize::Env &env);

// Offset families of one binder and one common entry whose weights MARBLE math proves equal are one class, whichever
// spelling each was opened with and whichever came first: a reciprocal's family and the same family of its
// restriction are then one operand, so like terms meet.
class OffsetFamiliesByValue {
public:
  mlir::LogicalResult merge(const Seeded &seeded, normalize::TermId right, const normalize::Env &env);

private:
  // The common entry, the binder's shape and the scope's key.
  using Key = std::tuple<std::uint32_t, const void *, std::size_t>;
  using CanonicalWeights = llvm::SmallDenseMap<std::uint32_t, ClassId, 2>;
  struct Bucket {
    std::pair<math::ExprId, ClassId> first;
    CanonicalWeights forms{};
  };
  struct Weights {
    llvm::SmallDenseMap<std::uint32_t, ClassId, 2> written{};
    std::map<std::uint64_t, Bucket> byPoint;
    std::optional<CanonicalWeights> withoutPoint;
  };
  std::map<Key, Weights> classes_;
};

} // namespace marble::saturate

namespace marble::saturate::exploration {

// The outer operator of a match, with optional restrictions on its domain.
struct Pattern {
  std::optional<normalize::Kind> kind;
  std::optional<normalize::Kind> body;
  bool written = false;
};

inline Pattern scanPattern(const normalize::declaration::Matrix &left) {
  using normalize::declaration::Form;
  const auto &expression = *normalize::declaration::FrameworkAccess::expression(left);
  if (expression.form == Form::matrixSum) {
    return {.kind = normalize::Kind::add};
  }
  if (expression.form == Form::matrixFamily) {
    const auto &body = *expression.operands.back();
    return {.kind = expression.matrixOperation,
            .body = body.form == Form::matrixFamily ? std::optional(body.matrixOperation) : std::nullopt,
            .written = expression.written};
  }
  return {.kind = expression.form == Form::comprehension ? std::optional(normalize::Kind::comp) : std::nullopt,
          .written = expression.written};
}

inline Pattern scanPattern(const normalize::declaration::Formula &) { return {.kind = normalize::Kind::comp}; }

// Where several left sides meet: the kind each shares with the others, written only where every one is.
inline Pattern commonPattern(std::optional<Pattern> known, const Pattern &next) {
  if (!known) {
    return next;
  }
  if (known->kind != next.kind) {
    known->kind.reset();
  }
  if (known->body != next.body) {
    known->body.reset();
  }
  known->written &= next.written;
  return *known;
}

template <class... Cases> Pattern scanCases(normalize::declaration::Cases<Cases...>) {
  std::optional<Pattern> result;
  ((result = commonPattern(result, scanPattern(Cases().lhs()))), ...);
  return *result;
}

template <class Cases> Pattern scanCases(normalize::declaration::Any<Cases>) { return scanCases(Cases{}); }
template <class Cases> Pattern scanCases(normalize::declaration::Each<Cases>) { return scanCases(Cases{}); }

template <class Declaration>
  requires(normalize::declaration::HasLeftPattern<Declaration> || normalize::declaration::SelectsCases<Declaration>)
Pattern scanPattern(const Declaration &declaration) {
  if constexpr (requires { declaration.lhs(); }) {
    return scanPattern(declaration.lhs());
  } else {
    return scanCases(typename Declaration::cases{});
  }
}

// Whether the header's operations and composed rules preserve its match and written order under transpose.
bool canReuseUnderTranspose(const normalize::Rule &rule);

using FindMatches = normalize::Matches (*)(normalize::declaration::Scope &);

struct CaseOrder {
  std::size_t count = 0;
  bool stopAfterFirst = false;
};

template <class Cases> CaseOrder caseOrder(Cases) { return {}; }
template <class... Cases> CaseOrder caseOrder(normalize::declaration::Cases<Cases...>) {
  return {.count = sizeof...(Cases), .stopAfterFirst = true};
}
template <class... Cases> CaseOrder caseOrder(normalize::declaration::Any<normalize::declaration::Cases<Cases...>>) {
  return {.count = sizeof...(Cases)};
}

struct ScheduledRule {
  std::string_view name;
  exploration::Pattern pattern;
  FindMatches findMatches = nullptr;
  const normalize::Rule *asWritten = nullptr;
  void (normalize::Queries::*prepare)() = nullptr;
  bool readsGuardedQuotients = false;
  bool alsoApplyUnderTranspose = false;
  std::optional<std::size_t> retainedTransposedCase;
  CaseOrder cases;
};

// A header's rule (Rule.h) is offered for the transposed matrix too, the framework deriving what that needs; every
// case that matches adds its right side, the factor rewrites of a formula rule in one step.
template <normalize::declaration::RuleHeader Declaration> ScheduledRule scheduleHeader() {
  using Host = normalize::declaration::HeaderRule<Declaration>;
  std::optional<Pattern> pattern;
  Host::forEachLeftSide([&](const auto &left) { pattern = commonPattern(pattern, scanPattern(left)); });
  return {.name = Declaration::name,
          .pattern = pattern.value_or(Pattern{}),
          .findMatches = &normalize::declaration::findScheduled<Declaration>,
          .alsoApplyUnderTranspose = !canReuseUnderTranspose(normalize::ruleFor<Declaration>),
          .cases = {.count = Host::rewritesFactors() ? 0 : Host::caseCount, .stopAfterFirst = false}};
}

template <class Declaration> ScheduledRule scheduleDeclaration() {
  if constexpr (normalize::declaration::RuleHeader<Declaration>) {
    return scheduleHeader<Declaration>();
  } else {
    const Declaration declaration;
    ScheduledRule rule{.name = Declaration::name,
                       .pattern = scanPattern(declaration),
                       .findMatches = &normalize::declaration::findMatches<Declaration>,
                       .alsoApplyUnderTranspose = normalize::declaration::alsoAppliesUnderTranspose<Declaration>()};
    if constexpr (normalize::declaration::alsoAppliesUnderTranspose<Declaration>() &&
                  normalize::declaration::SelectsCases<Declaration>) {
      rule.cases = caseOrder(typename Declaration::cases{});
    }
    return rule;
  }
}

// Exercises declaration registration and publication through the normal scheduler.
mlir::LogicalResult exploreDeclarationForTesting(Seeded &seeded, compiler::Report &report, const ScheduledRule &rule);
// Every registered rule, and `rule` after them, in one exploration: a planted rule beside the shipped ones.
mlir::LogicalResult exploreBesideRegisteredRulesForTesting(Seeded &seeded, compiler::Report &report,
                                                           const ScheduledRule &rule);

} // namespace marble::saturate::exploration
