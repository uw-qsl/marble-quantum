#pragma once

// The reduction host's adapter interface. A match states the left side and all requirements for soundness.
// The side condition only places the application in the fixed order. Exploration can take a right side without it.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include "Queries.h"
#include "Terms.h"
#include "marble/math/Interval.h"

namespace marble::normalize {

class Build;

namespace declaration {
class Matrix;
struct Scope;
} // namespace declaration

// How a rule may read the operands of the term it is tried at. Reduction's checks, which take a rule at
// a term whose operands need not be normal (the fork check, the random orders, --marble-verify-normal), let it read an
// operand only once the operand is known to be in normal form (Queries::knownIrreducible): its answer is not known
// before. Every other caller lets it read operands as they stand: the strategy, which asks the matrix rules at a term
// only once its operands are normal; exploration; apply_rule; a rule's own composition with another.
enum class Operands : std::uint8_t { readOnceNormal, readAsTheyStand };

// What a rule application did with one operand of the term it matched, from the least to the most:
// carried it, copying it to the right side as a bare placeholder; read it for its summands only, where a pattern asked
// only whether it is a sum and what its summands are (a written sum, whose normal form is the sum of its summands'
// normal forms); read it, where a pattern looked into it, a condition was put on it or when() or rhs() asked a question
// of it (is_identity, matches, reads, ...); or read it as written, where the rule's left side is marked written(...).
// Example: matrix distribution at A @ (B + C) @ D reads A (First passes over it), reads B + C for its summands and
// carries D.
enum class OperandUse : std::uint8_t { carried, readForItsSummands, read, readAsWritten };
// One use for each operand of the matched term, in operand order.
using OperandUses = llvm::SmallVector<OperandUse, 4>;
// One read of an operand, by its position: a rule's reads in the order it made them (Redex::operandUses).
struct OperandRead {
  std::uint32_t position = 0;
  OperandUse use = OperandUse::carried;
};

// What a rule read of the operands of the term it was tried at: how it used each one (OperandUses), and, where its
// caller lets it read an operand only once it is in normal form (Operands::readOnceNormal), the operands it had to
// read but found not yet normal, by position, ascending. Its answer is not known until they are normal.
struct OperandReads {
  OperandUses uses;
  llvm::SmallVector<std::uint32_t, 2> notYetNormal;
  [[nodiscard]] bool known() const { return notYetNormal.empty(); }
};

// What the match worked out for one part of its redex, which the build reads and does not ask again: the formulas it
// made (the exponential split's groups of a factor's exponent; an index part's width, none where it is no size) and the
// range it found (an index part's, whose low end the build subtracts): a product's with its ends kept as its factors'
// (math::factored_interval, shared with the queries' memory), any other part's as range analysis gives it.
struct Found {
  std::vector<math::ExprId> exprs;
  std::optional<math::Interval> range;
  std::shared_ptr<const math::FactoredInterval> productRange;
  [[nodiscard]] bool hasRange() const { return range.has_value() || productRange != nullptr; }
};

// What a match found: the term its build reads (the one matched or, for the image rule on a diagonal, a respelling the
// match made) and the parts its rule's condition and build name. `found` runs parallel to `positions` where a rule
// names the parts it splits (the exponential split) and to `formulas` where it names its parts (index-map extraction);
// it is empty for a rule that has nothing to carry.
struct Redex {
  TermId term;
  llvm::SmallVector<math::ExprId, 4> formulas;
  llvm::SmallVector<std::uint32_t, 4> positions;
  std::vector<Found> found;
  using ReadRight = llvm::function_ref<mlir::LogicalResult(const declaration::Matrix &, const declaration::Scope &)>;
  // Runs rhs() and hands the right side to `read`, the matched term's operands read as `Operands` says.
  std::function<mlir::LogicalResult(Queries &, const Env &, Operands, ReadRight)> readRight;
  // No value means no refusal. Empty text asks the census to derive the reason.
  std::optional<std::string_view> patternRefusal;
  llvm::SmallVector<const char *, 1> filledWaits;
  bool oneOccurrence = false;
  // What the rule's patterns and conditions read of `term`'s operands to find this redex, in every attempt up to this
  // one (an attempt of an earlier case, or at an earlier position of First, read what it looked at too): the first
  // `readsToFindIt` of the reads its answer made, which its redexes share, so that n redexes cost n, not n².
  std::shared_ptr<const std::vector<OperandRead>> readsOfItsAnswer;
  std::size_t readsToFindIt = 0;
  std::uint32_t operandCount = 0; // of `term`
  // How the caller let the rule read operands; its condition and its right side read them the same way.
  Operands operands = Operands::readAsTheyStand;
  // How the rule used each operand of `term` to find this redex.
  [[nodiscard]] OperandUses operandUses() const;
};

using Matches = mlir::FailureOr<std::vector<Redex>>;

// What a rule found at a term: its redexes, and what its patterns and conditions read of the term's operands in all
// its attempts. Where that answer is not known (reads.notYetNormal), there are no redexes: the rule may apply once
// those operands are normal, so a caller that lists applications takes it as not applying yet.
struct Matched {
  std::vector<Redex> redexes;
  OperandReads reads;
};

// A right side: the term built, and what rhs() read of the matched term's operands. Where it had to read an operand
// that is not yet normal (reads.notYetNormal), no term: its answer is not known.
struct Built {
  std::optional<TermId> term;
  OperandReads reads;
};

// What an application used of each operand: its redex's uses with its right side's.
OperandUses usesOfApplication(const Redex &redex, const Built &built);
// The term of a right side built reading the operands as they stand, where every answer is known: an internal error at
// the matched term otherwise.
mlir::FailureOr<TermId> builtAsTheyStand(const Queries &queries, const Redex &redex, mlir::FailureOr<Built> built);

namespace declaration {
class HeaderTerms;
}

// The view of the subject in which a header is matched.
enum class SubjectOrientation : std::uint8_t { asWritten, transposed };

struct Rule {
  std::string_view name;
  // Every redex at `term`, under the families `env`, where the rule's left side matches, in the strategy's order: the
  // strategy takes the first, the fork check and the random strategies take each, and exploration each without the
  // condition. Everything a right side's soundness needs is checked here, not in the condition. `operands`: how the
  // rule may read the term's operands.
  mlir::FailureOr<Matched> (*findMatches)(Queries &, TermId, const Env &, Operands, SubjectOrientation);
  [[nodiscard]] mlir::FailureOr<Matched> match(Queries &queries, TermId term, const Env &env, Operands operands,
                                               SubjectOrientation orientation = SubjectOrientation::asWritten) const {
    return findMatches(queries, term, env, operands, orientation);
  }
  // The side condition. It holds unconditionally for a rule with no waits().
  mlir::FailureOr<bool> (*condition)(Queries &queries, const Redex &redex, const Env &env);
  // The right side.
  mlir::FailureOr<Built> (*build)(Build &build, const Redex &redex, const Env &env);
  // The overlap census also reports a whole-entry pattern refused by its side condition.
  mlir::FailureOr<Matched> (*inspect)(Queries &queries, TermId term, const Env &env, Operands operands) = nullptr;
  // Where available, the terms that determine the rule and have no waits from an external schedule.
  const declaration::HeaderTerms *(*selfContainedTerms)() = nullptr;
};

// Whether the rule participates in the selected reduction schedule.
bool enabledForReduction(const Rule &rule, const Queries &queries);

#if MARBLE_FAULTS
bool skipsRuleWait(std::string_view rule, std::string_view prerequisite);
bool ruleConditionHolds(std::string_view rule, bool condition);
#else
constexpr bool skipsRuleWait(std::string_view, std::string_view) { return false; }
constexpr bool ruleConditionHolds(std::string_view, bool condition) { return condition; }
#endif

// Every rule available to apply_rule, in compiler.rules() order.
std::span<const Rule *const> rules();
// `rule`'s right side at its first redex at `term`, or, where `scheduled`, at its first redex whose condition holds (as
// couldApplyNow asks); the operands read as they stand; nullopt where there is none.
mlir::FailureOr<std::optional<TermId>> rightSide(Build &build, const Rule &rule, TermId term, const Env &env,
                                                 bool scheduled = false,
                                                 SubjectOrientation orientation = SubjectOrientation::asWritten);
// Whether `rule` could apply to `term` now, its operands read as `operands` says: one of its redexes there meets its
// condition, its waits included; one found only by reading an operand not yet normal counts as one that could apply.
// What a wait asks of the rule it names, and what applies<R> asks.
mlir::FailureOr<bool> couldApplyNow(const Rule &rule, Queries &queries, TermId term, const Env &env, Operands operands,
                                    SubjectOrientation orientation = SubjectOrientation::asWritten);
// `input` as `rule` rewrites it (rightSide), `input` itself where it does not. A comprehension rewritten to a product
// of matrices by a strict map or a diagonal is published as an equivalent of `input` where the current match publishes.
// What rewritten_by writes.
mlir::FailureOr<TermId> composedRightSide(Build &build, const Rule &rule, TermId input, const Env &env, bool scheduled);
// Whether `rule`'s side condition holds at `redex`, with the priority every rule of a comprehension shares: at a
// comprehension directly under a Σ whose own rule applies, none (familyFirst, RuleReads.h). Every caller asks this.
// Where the redex was found reading operands only once normal, a rule it waits for whose answer is not known yet counts
// as one that could apply: the rule waits.
mlir::FailureOr<bool> holds(Queries &queries, const Rule &rule, const Redex &redex, const Env &env);
// Where `rule`'s right side at `redex` comes from: the locations of the terms it matched, the redex
// and its operands, fused with the rule's name. Its build makes its terms there (Terms::At).
mlir::Location matchedAt(const Queries &queries, const Rule &rule, const Redex &redex);
// The rule of that name, or null.
const Rule *rule(std::string_view name);

// One message for each rule header registered for reduction or exploration (ReductionRules.h, ExplorationRules.h) with
// a case that uses a construct the matcher does not read (HeaderRule.h, unreadConstruct); none when it reads them all.
std::vector<std::string> unreadHeaderConstructs();

} // namespace marble::normalize
