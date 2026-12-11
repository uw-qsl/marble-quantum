#pragma once

#include "RuleSpellings.h"
#include "RuleTestRegistration.h"
#include "Saturate/Seed.h"
#include "marble/math/ExactEval.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/ADT/SetVector.h"

namespace marble::normalize::testing {

using Subjects = llvm::SetVector<TermId>;
constexpr std::array spellings{Spelling::operandOrder, Spelling::doubleNegation, Spelling::arithmeticComplement,
                               Spelling::deMorgan, Spelling::definition};

using InspectExamples = llvm::function_ref<void(Build &, Driver &, ProgramOp, math::ExactExprs &, const Subjects &)>;
mlir::LogicalResult fillPattern(Build &build, MatrixType type, const declaration::Matrix &pattern,
                                const Subjects &vocabulary, Subjects &out);
enum class Repetition : std::uint8_t { entry, matrixSum, nestedCondition };
void checkRuleWork(ProgramOp program, const RegisteredRule &rule, Repetition repetition);
// The rule's cost in the context it passes through, on each of `matched` (smallest first): the work it adds stays flat
// as factors it does not change are padded into the match.
void checkContextCost(Build &build, Driver &driver, ProgramOp program, const RegisteredRule &rule,
                      llvm::ArrayRef<TermId> matched);
// The first equality the language refuses (between an Index and a Value) in a formula of `root`, as the verifier
// words it: a generated subject holding one is no program to compile.
std::optional<std::string> equalityErrorIn(const Build &build, TermId root);
// A copy of `program` whose result is `term`, its matrix operands flattened as a compilation reads them.
mlir::FailureOr<mlir::OwningOpRef<ProgramOp>> programReturning(Terms &terms, ProgramOp program, TermId term);
// Every row of tests/ledger/rule_context_costs.tsv names one of `rules`.
void checkContextLedgerNamesRegisteredRules(llvm::ArrayRef<RegisteredRule> rules);
void checkGeneratedMatch(const RegisteredRule &rule, std::uint64_t *generationWork = nullptr);
void withRuleExamples(const RegisteredRule &rule, InspectExamples inspect);
// Where two matches of the rule in one term (two of its own matched examples, and of `entries`, which it must match, in
// both written orders) reach two normal forms, or the fork check fails on it: what to fix, naming the rule. None where
// they join.
std::optional<std::string> matchesThatFork(const RegisteredRule &rule, llvm::ArrayRef<std::string_view> entries = {});
// Where matching the rule twice at one of its examples, each time afresh, finds different matches (their places,
// parts or right sides): what to fix, naming the rule. None where every example's matches repeat, as they must: an
// answer that found matches is not remembered but found again each time it is asked (Answers.cpp).
std::optional<std::string> matchesThatDoNotRepeat(const RegisteredRule &rule);
mlir::FailureOr<Subjects> atPositions(Build &build, TermId subject);
void checkPositionedRightSides(const RegisteredRule &rule);
void checkRightSide(Build &build, TermId subject, const Redex &redex, math::ExactExprs &exact);
// A placeholder as its declaration reads, in the words of the rule's form: its kind and the readings it requires.
std::string placeholderText(const declaration::Expression &placeholder, RuleForm form);
// The same, with the value it is bound to.
std::string boundText(const Queries &queries, const declaration::Expression &placeholder, RuleForm form);
// The first formula placeholder under `root` bound to parts that `holds` accepts, as boundText writes it; empty where
// none is.
std::string boundHolder(const Queries &queries, const declaration::ExpressionRef &root, HoldsParts holds,
                        RuleForm form);

} // namespace marble::normalize::testing
