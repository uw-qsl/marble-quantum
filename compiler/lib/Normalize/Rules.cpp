// The reduction host's rule order, the registry for named applications and the shared side conditions.

#include <algorithm>
#include <array>
#include <iterator>
#include <string>
#include <vector>

#include "Applications.h"
#include "Driver.h"
#include "Normalize/Declarations/RuleOrder.h"
#include "Normalize/ReductionRules.h"
#include "Normalize/RuleAdapter.h"
#include "Normalize/RuleBuilds.h"
#include "RuleReads.h"
#include "Saturate/ExplorationRules.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/Transforms/Faults.h"

namespace marble::normalize {
namespace {

template <class... RuleClasses> consteval auto orderedRegistry(RuleList<RuleClasses...> rules) {
  const std::array listed{&ruleFor<RuleClasses>...};
  const auto positions = declaration::reductionPositions(rules);
  auto ordered = listed;
  for (std::size_t index = 0; index < positions.size(); ++index) {
    ordered[index] = listed[positions[index]];
  }
  return ordered;
}

constexpr auto kReductionRules = declaration::flattenRuleLists(ReductionRules{});
constexpr auto kRegisteredRules = orderedRegistry(declaration::extendRuleList(
    kReductionRules, declaration::originalDeclarations(saturate::ComprehensionExplorationRules{})));

template <class... RuleClasses> consteval auto rulesIn(RuleList<RuleClasses...>) {
  static_assert((!declaration::alsoAppliesUnderTranspose<RuleClasses>() && ...),
                "a reduction rule may apply under transpose only after its decrease and forks have been checked.");
  std::array<const Rule *, sizeof...(RuleClasses)> rules{};
  auto next = rules.begin();
  for (const Rule *rule : kRegisteredRules) {
    if (((rule == &ruleFor<RuleClasses>) || ...)) {
      *next++ = rule;
    }
  }
  return rules;
}

constexpr auto kEntryRules = rulesIn(EntryReductionRules{});
constexpr auto kMatrixRules = rulesIn(MatrixReductionRules{});
constexpr std::string_view kRuleDisabledWithoutInnerSumProduct =
#define MARBLE_REDUCTION_SETTING(setting, rule) rule
#include "Normalize/ReductionSettings.def"
#undef MARBLE_REDUCTION_SETTING
    ;

#if MARBLE_FAULTS
enum class RuleFaultCheck : std::uint8_t { schedule, condition };

struct RuleFault {
  CompilerFault fault;
  std::string_view rule;
  std::string_view prerequisite = {};
  RuleFaultCheck check = RuleFaultCheck::schedule;
};

constexpr auto kRuleFaults = std::to_array<RuleFault>({
#define MARBLE_FAULT_POINT(id, name, ...) __VA_OPT__({CompilerFault::id, __VA_ARGS__}, )
#include "marble/Transforms/Faults.def"
#undef MARBLE_FAULT_POINT
});

const RuleFault *activeRuleFault() {
  static const auto active = std::ranges::find_if(kRuleFaults, [](const auto &fault) {
    return fault.check == RuleFaultCheck::schedule && compilerFault(fault.fault);
  });
  return active == kRuleFaults.end() ? nullptr : active;
}
#endif

} // namespace

bool declaration::omitRangeGuard() { return compilerFault(CompilerFault::pin_no_guard); }

std::span<const Rule *const> rules() { return kRegisteredRules; }

bool enabledForReduction(const Rule &rule, const Queries &queries) {
  return queries.innerSumProduct() || rule.name != kRuleDisabledWithoutInnerSumProduct;
}

#if MARBLE_FAULTS
bool skipsRuleWait(std::string_view rule, std::string_view prerequisite) {
  const auto *fault = activeRuleFault();
  return fault != nullptr && fault->rule == rule && fault->prerequisite == prerequisite;
}
bool ruleConditionHolds(std::string_view rule, bool condition) {
  return condition || std::ranges::any_of(kRuleFaults, [rule](const auto &fault) {
           return fault.check == RuleFaultCheck::condition && fault.rule == rule && compilerFault(fault.fault);
         });
}
#endif

llvm::ArrayRef<const Rule *> Driver::rules(Level level, const Queries &queries) {
#if MARBLE_FAULTS
  static const auto kComprehension = [] {
    auto ordered = kEntryRules;
    const auto *fault = activeRuleFault();
    if (fault != nullptr && !fault->prerequisite.empty()) {
      const auto name = [](const Rule *rule) { return rule->name; };
      const auto waiting = std::ranges::find(ordered, fault->rule, name);
      const auto prerequisite = std::ranges::find(ordered, fault->prerequisite, name);
      if (waiting != ordered.end() && prerequisite != ordered.end()) {
        std::iter_swap(waiting, prerequisite);
      }
    }
    return ordered;
  }();
#else
  constexpr const auto &kComprehension = kEntryRules;
#endif
  static const auto kWithoutInnerSumProduct = [] {
    llvm::SmallVector<const Rule *> out;
    std::ranges::copy_if(kComprehension, std::back_inserter(out),
                         [](const Rule *rule) { return rule->name != kRuleDisabledWithoutInnerSumProduct; });
    return out;
  }();
  if (level == Level::matrix) {
    return kMatrixRules;
  }
  if (queries.innerSumProduct()) {
    return kComprehension;
  }
  return kWithoutInnerSumProduct;
}

mlir::FailureOr<bool> holds(Queries &queries, const Rule &rule, const Redex &redex, const Env &env) {
  // The family's rules go first (familyFirst); the injected fault `priority-dropped` skips this, and the fork check
  // catches it.
  if (queries.terms().at(redex.term).kind == Kind::comp && !compilerFault(CompilerFault::priority_dropped)) {
    mlir::FailureOr<bool> first = familyFirst(queries, redex.term, env);
    if (mlir::failed(first) || *first) {
      return mlir::failed(first) ? first : mlir::FailureOr<bool>(false);
    }
  }
  return rule.condition(queries, redex, env);
}

mlir::FailureOr<bool> couldApplyNow(const Rule &rule, Queries &queries, TermId term, const Env &env, Operands operands,
                                    SubjectOrientation orientation) {
  if (!enabledForReduction(rule, queries)) {
    return false;
  }
  MARBLE_CHECK(matches, rule.match(queries, term, env, operands, orientation));
  if (!matches->reads.known()) {
    return true;
  }
  for (const Redex &redex : matches->redexes) {
    MARBLE_CHECK(now, rule.condition(queries, redex, env));
    if (*now) {
      return true;
    }
  }
  return false;
}

mlir::FailureOr<std::optional<TermId>> rightSide(Build &build, const Rule &rule, TermId term, const Env &env,
                                                 bool scheduled, SubjectOrientation orientation) {
  MARBLE_CHECK(found, rule.match(build.queries(), term, env, Operands::readAsTheyStand, orientation));
  for (const Redex &redex : found->redexes) {
    if (redex.patternRefusal) {
      continue;
    }
    if (scheduled) {
      MARBLE_CHECK(allowed, rule.condition(build.queries(), redex, env));
      if (!*allowed) {
        continue;
      }
    }
    return builtAsTheyStand(build.queries(), redex, rule.build(build, redex, env));
  }
  return std::optional<TermId>();
}

mlir::FailureOr<TermId> composedRightSide(Build &build, const Rule &rule, TermId input, const Env &env,
                                          bool scheduled) {
  const auto *scope = declaration::FrameworkAccess::currentScope();
  const auto orientation = scope ? scope->orientation : SubjectOrientation::asWritten;
  MARBLE_CHECK(result, rightSide(build, rule, input, env, scheduled, orientation));
  const auto &source = build.terms().at(input);
  if (scope && scope->publishEquivalent && source.kind == Kind::comp && *result &&
      build.terms().at(**result).kind == Kind::matmul) {
    MARBLE_CHECK(map, build.queries().isStrictMap(source, env));
    MARBLE_CHECK(piece, *map ? map : build.queries().isDiagonal(source, env));
    if (*piece) {
      MARBLE_CHECK_OK(scope->publishEquivalent(input, **result, env));
    }
  }
  return result->value_or(input);
}

mlir::FailureOr<TermId> builtAsTheyStand(const Queries &queries, const Redex &redex, mlir::FailureOr<Built> built) {
  MARBLE_CHECK_OK(built);
  if (built->term) {
    return *built->term;
  }
  return reportInternalError(queries.terms().origin(redex.term), "writing a rule's right side",
                             math::internal_error("a right side read with the operands as they stand found an "
                                                  "operand it could not read")
                                 .error());
}

OperandUses Redex::operandUses() const {
  OperandUses out(operandCount, OperandUse::carried);
  if (readsOfItsAnswer) {
    for (const OperandRead &read : llvm::ArrayRef(*readsOfItsAnswer).take_front(readsToFindIt)) {
      if (read.position < out.size()) {
        out[read.position] = std::max(out[read.position], read.use);
      }
    }
  }
  return out;
}

OperandUses usesOfApplication(const Redex &redex, const Built &built) {
  OperandUses out = redex.operandUses();
  out.resize(std::max(out.size(), built.reads.uses.size()), OperandUse::carried);
  for (const auto &[use, more] : llvm::zip(out, built.reads.uses)) {
    use = std::max(use, more);
  }
  return out;
}

mlir::Location matchedAt(const Queries &queries, const Rule &rule, const Redex &redex) {
  if (compilerFault(CompilerFault::drop_locations)) { // fault `drop-locations`: the program's location alone
    return queries.program().getLoc();
  }
  const Terms &terms = queries.terms();
  llvm::SmallVector<mlir::Location> matched = {terms.origin(redex.term)};
  for (const TermId operand : terms.at(redex.term).operands) {
    matched.push_back(terms.origin(operand));
  }
  mlir::MLIRContext *context = queries.program()->getContext();
  return mlir::FusedLoc::get(context, matched, mlir::StringAttr::get(context, rule.name));
}

const Rule *rule(std::string_view name) {
  const auto found = std::ranges::find(kRegisteredRules, name, [](const Rule *rule) { return rule->name; });
  return found == kRegisteredRules.end() ? nullptr : *found;
}

namespace {

// Each registered rule, through the lists and the exploration schedule's wrappers (Explore.cpp, addRule).
template <class Declaration> void collectUnread(std::vector<std::string> &found, Declaration *) {
  if constexpr (declaration::RuleHeader<Declaration>) {
    if (const auto &unread = declaration::unreadConstruct<Declaration>();
        unread && !llvm::is_contained(found, *unread)) {
      found.push_back(*unread);
    }
  }
}
template <class Declaration, class Retained>
void collectUnread(std::vector<std::string> &found, saturate::WithGuardedQuotients<Declaration, Retained> *) {
  collectUnread(found, static_cast<Declaration *>(nullptr));
}
template <class Declaration, void (Queries::*Prepare)()>
void collectUnread(std::vector<std::string> &found, saturate::WithReading<Declaration, Prepare> *) {
  collectUnread(found, static_cast<Declaration *>(nullptr));
}
template <class... Declarations> void collectUnread(std::vector<std::string> &found, RuleList<Declarations...> *) {
  (collectUnread(found, static_cast<Declarations *>(nullptr)), ...);
}

} // namespace

std::vector<std::string> unreadHeaderConstructs() {
  std::vector<std::string> found;
  collectUnread(found, static_cast<ReductionRules *>(nullptr));
  collectUnread(found, static_cast<saturate::ExplorationRules *>(nullptr));
  return found;
}

} // namespace marble::normalize

namespace marble::normalize::declaration::detail {

FormulaCondition appliesToWritten(const Matrix &input, std::function<std::optional<bool>(Scope &, TermId)> asks) {
  return FormulaCondition([input, asks = std::move(asks)](bool somePart) {
    auto *scope = scopeOf(FrameworkAccess::expression(input));
    if (!scope) {
      return false;
    }
    Build build(scope->queries);
    const auto holdsAt = [&](std::optional<std::size_t> occurrence) {
      const auto term = scope->answer(write(build, *scope, input, occurrence));
      if (!term || !readOperand(*scope, *term, ReadFor::anything)) {
        return false;
      }
      return asks(*scope, *term).value_or(false);
    };
    if (somePart) {
      const auto size = boundOccurrences(input);
      for (std::size_t occurrence = 0; occurrence < size && !scope->failed; ++occurrence) {
        if (holdsAt(occurrence)) {
          return true;
        }
      }
      return size == 0 && holdsAt(std::nullopt);
    }
    return holdsAt(std::nullopt);
  });
}

} // namespace marble::normalize::declaration::detail
