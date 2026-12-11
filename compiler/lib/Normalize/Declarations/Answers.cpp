#include <format>
#include <map>
#include <tuple>

#include "Normalize/Declarations/Matching.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Decide.h"

namespace marble::normalize::declaration {

// A rule's known answer at a term that found no redex, and how it used each operand in all its attempts (savedMatch).
// An answer that found redexes is not remembered: each redex keeps what its right side is written from (a header case's
// whole reading, its placeholders and their bindings), much more than the answer, and such an answer is rarely asked
// for again; one that is is found afresh.
struct SavedMatch {
  OperandUses uses;
};

struct TermAnswers {
  std::map<std::pair<const void *, std::optional<std::uint32_t>>, llvm::Any> readingsByQuestion;
  std::map<std::pair<std::uint32_t, FormulaTransform>, std::optional<math::ExprId>> transformed;
  std::map<std::tuple<const Rule *, bool, SubjectOrientation>, SavedMatch> matches;
  std::map<std::pair<std::uint32_t, bool>, std::vector<math::ExprId>> factors;
  std::map<std::uint32_t, Queries::Opened> openedBinders;
  std::map<std::uint32_t, std::vector<math::ExprId>> summands;
  std::map<std::uint32_t, bool> identities;
};

// The words of a term's answers besides its memo entry: the headers of its seven maps, three words each (the map's
// root, its first node and its size), stated so that every platform counts the same.
constexpr std::uint64_t kMapHeaderWords = 3;
constexpr std::uint64_t kTermAnswersMaps = 7;
constexpr std::uint64_t kTermAnswersWords = kTermAnswersMaps * kMapHeaderWords;
// The maps kTermAnswersWords counts, one name each: a map added to TermAnswers or taken from it stops the build here
// until it is counted.
[[maybe_unused]] void countedMaps(const TermAnswers &answers) {
  [[maybe_unused]] const auto &[readings, transformed, matches, factors, opened, summands, identities] = answers;
  static_assert(kTermAnswersMaps == 7);
}

struct SavedAnswers {
  std::map<IrreducibleKey, TermAnswers> byTerm;
  // Scope::scopedReading's answers, by question, scope (Queries::scopeIndexOf) and subject: one for every term of that
  // scope.
  std::map<std::tuple<const void *, std::uint32_t, std::uint32_t>, llvm::Any> byScope;
};

namespace {

// Only an answered question can be reused. A failed query already reported its own diagnostic.
template <class Key, class Value>
const Value *remembered(Scope &scope, std::map<Key, Value> TermAnswers::*question, const Key &key, auto ask) {
  auto &saved = scope.saved().*question;
  if (scope.answersBeforeCheck != nullptr) {
    const auto &earlier = scope.answersBeforeCheck->*question;
    if (const auto found = earlier.find(key); found != earlier.end()) {
      return &found->second;
    }
  }
  if (const auto found = saved.find(key); found != saved.end()) {
    return &found->second;
  }
  auto answer = ask();
  if (mlir::failed(answer)) {
    return nullptr;
  }
  const auto [entry, made] = saved.try_emplace(key, *std::move(answer));
  if (made) {
    scope.queries.keepMemoEntry();
  }
  return &entry->second;
}

} // namespace

std::pair<const SavedAnswers *, SavedAnswers *> Scope::answerStores() {
  auto *inCheck = queries.declarationAnswersInCheck_;
  auto &added = inCheck == nullptr ? queries.declarationAnswers_ : *inCheck;
  if (!added) {
    added = std::make_shared<SavedAnswers>();
  }
  return {inCheck != nullptr ? queries.declarationAnswers_.get() : nullptr, added.get()};
}

TermAnswers &Scope::saved() {
  if (answers == nullptr) {
    const IrreducibleKey key = queries.irreducibleKey(term, env);
    const auto [before, added] = answerStores();
    if (before != nullptr) {
      if (const auto found = before->byTerm.find(key); found != before->byTerm.end()) {
        answersBeforeCheck = &found->second;
      }
    }
    const auto [entry, made] = added->byTerm.try_emplace(key);
    if (made) {
      queries.keepMemoEntry(kTermAnswersWords);
    }
    answers = &entry->second;
  }
  return *answers;
}

const llvm::Any *Scope::semanticReading(const void *question, llvm::function_ref<mlir::FailureOr<llvm::Any>()> ask,
                                        std::optional<math::ExprId> subject) {
  const auto id = subject ? std::optional(subject->value()) : std::nullopt;
  const auto *result = remembered(*this, &TermAnswers::readingsByQuestion, std::pair{question, id}, ask);
  failed |= result == nullptr;
  return result;
}

std::optional<math::ExprId>
Scope::formulaReading(FormulaTransform transform, math::ExprId value,
                      llvm::function_ref<mlir::FailureOr<std::optional<math::ExprId>>()> ask) {
  const auto *found = remembered(*this, &TermAnswers::transformed, std::pair(value.value(), transform), ask);
  failed |= found == nullptr;
  return found ? *found : std::nullopt;
}

const std::vector<math::ExprId> *Scope::factors(math::ExprId value, bool solved) {
  const auto *found = remembered(*this, &TermAnswers::factors, std::pair(value.value(), solved),
                                 [&] { return queries.factors(entry(), env, value, solved); });
  failed = failed || found == nullptr;
  return found;
}

const Queries::Opened *Scope::openedBinder(math::ExprId value) {
  const auto *found =
      remembered(*this, &TermAnswers::openedBinders, value.value(), [&] { return queries.opened(value, env); });
  failed = failed || found == nullptr;
  return found;
}

const std::vector<math::ExprId> *Scope::summands(math::ExprId value) {
  const auto *found = remembered(*this, &TermAnswers::summands, value.value(), [&] { return queries.summands(value); });
  failed = failed || found == nullptr;
  return found;
}

// The queries remember it by scope and formula (Queries.h): no copy kept per term, so a term written again with the
// same factors reads their axes from what an earlier term of the scope asked.
std::optional<std::vector<math::Axis>> Scope::reads(math::ExprId value) {
  return answer(queries.reads(queries.terms().at(term), env, value));
}

const llvm::Any *Scope::keptScopedReading(const char *question, math::ExprId subject,
                                          llvm::function_ref<mlir::FailureOr<llvm::Any>()> ask,
                                          [[maybe_unused]] llvm::function_ref<bool(const llvm::Any &)> readsAgain) {
  const std::optional<std::uint32_t> index = answer(queries.scopeIndexOf(entry(), env));
  if (!index) {
    return nullptr;
  }
  const std::tuple key(static_cast<const void *>(question), *index, subject.value());
  const auto [before, added] = answerStores();
  auto &saved = added->byScope;
  const llvm::Any *found = nullptr;
  if (before != nullptr) {
    if (const auto earlier = before->byScope.find(key); earlier != before->byScope.end()) {
      found = &earlier->second;
    }
  }
  if (const auto kept = saved.find(key); found == nullptr && kept != saved.end()) {
    found = &kept->second;
  }
  if (found != nullptr) {
#ifndef NDEBUG
    // the reading is kept for every term of its scope, so it must read nothing else of the term: asked again for this
    // term in a development check (charged to no meter, leaving nothing behind), it reads what is kept
    math::MeterAllowance allowance(math::ScopeKind::check, queries.checkSteps());
    const Queries::OptionalWorkScope check(queries, allowance);
    const bool same = readsAgain(*found);
    if (mlir::failed(check.checkFault(queries.terms().here(), "checking a scoped reading"))) {
      failed = true;
      return nullptr;
    }
    if (!same && !check.cut()) {
      (void)reportInternalError(
          queries.terms().here(), "remembering a scoped reading",
          math::internal_error(
              std::format("the scoped reading `{}` reads more than its scope and subject: another term "
                          "of its scope reads another answer",
                          question))
              .error());
      failed = true;
      return nullptr;
    }
#endif
    return found;
  }
  mlir::FailureOr<llvm::Any> asked = ask();
  if (mlir::failed(asked)) {
    failed = true;
    return nullptr;
  }
  const auto [kept, made] = saved.try_emplace(key, *std::move(asked));
  if (made) {
    queries.keepMemoEntry();
  }
  return &kept->second;
}

// A question whose answer is a value, asked of the queries, which remember it (Queries.h): no copy kept per term.
std::optional<math::Reading> Scope::reading(math::ExprId value) {
  return answer(queries.reading(queries.terms().at(term), env, value));
}

std::optional<bool> Scope::identity(TermId value) {
  const auto *found =
      remembered(*this, &TermAnswers::identities, value.value, [&] { return queries.isIdentity(value, env); });
  failed = failed || found == nullptr;
  return found == nullptr ? std::nullopt : std::optional(*found);
}

std::optional<bool> Scope::equal(math::ExprId left, math::ExprId right) {
  return answer(queries.equal(queries.terms().at(term), env, left, right));
}

std::optional<math::Tri> Scope::nonnegative(math::ExprId value) {
  return answer(queries.nonnegative(entry(), env, value)).value_or(math::Tri::unknown);
}

namespace {

// Whether an answer that used the operands so is the answer of a rule that reads an operand only once it is known to be
// normal: it read no operand that is not.
bool readOnlyKnownNormalOperands(Scope &scope, const OperandUses &uses) {
  Queries &queries = scope.queries;
  const normalize::Term &matched = queries.terms().at(scope.term);
  for (std::uint32_t operand = 0; operand < uses.size(); ++operand) {
    if (uses[operand] != OperandUse::read) {
      continue; // carried, a written sum's summands, or read as written: any form serves
    }
    if (!scope.operandEnvs) {
      scope.operandEnvs.emplace(queries.terms(), matched, scope.env);
    }
    const IrreducibleKey key = queries.irreducibleKey(matched.operands[operand], scope.operandEnvs->at(operand));
    if (!queries.knownIrreducible(key).value_or(false)) {
      return false;
    }
  }
  return true;
}

} // namespace

mlir::FailureOr<normalize::Matched> savedMatch(Scope &scope, const Rule *rule, llvm::function_ref<Matches()> match) {
  const std::tuple key(rule, scope.inspect, scope.orientation);
  auto &saved = scope.saved().matches; // first: it finds the answers from before a check (remembered())
  const SavedMatch *found = nullptr;
  if (scope.answersBeforeCheck != nullptr) {
    const auto &before = scope.answersBeforeCheck->matches;
    if (const auto earlier = before.find(key); earlier != before.end()) {
      found = &earlier->second;
    }
  }
  if (found == nullptr) {
    if (const auto known = saved.find(key); known != saved.end()) {
      found = &known->second;
    }
  }
  normalize::Matched out;
  if (found != nullptr &&
      (scope.operands == Operands::readAsTheyStand || readOnlyKnownNormalOperands(scope, found->uses))) {
    out = normalize::Matched{.reads = {.uses = found->uses}};
  } else {
    MARBLE_CHECK(redexes, match());
    out = normalize::Matched{.redexes = *std::move(redexes), .reads = std::move(scope.operandReads)};
    out.reads.uses.resize(scope.queries.terms().at(scope.term).operands.size(), OperandUse::carried);
    // An answer that holds as the operands stand, too, and found nothing.
    if (!scope.notedAnOperand && !scope.sawUndecided && found == nullptr && out.redexes.empty()) {
      if (saved.try_emplace(key, SavedMatch{.uses = out.reads.uses}).second) {
        scope.queries.keepMemoEntry();
      }
    }
  }
  if (scope.operands == Operands::readOnceNormal && !out.redexes.empty()) {
    requireNormalWhereCarriedAsWritten(scope, out.reads);
  }
  if (!out.reads.known()) {
    out.redexes.clear(); // the rule may apply once those operands are normal
  }
  for (Redex &redex : out.redexes) {
    redex.operands = scope.operands;
  }
  return out;
}

} // namespace marble::normalize::declaration
