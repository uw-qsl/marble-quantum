#pragma once

// The strategy, the one place that knows the rules' order: a term's operands first, then the rules at it. A rule reads
// a term's operands through the framework (readOperand, Declarations/Matching.h), which records per application those
// it read and those it only carried; the trace shows them. Inside a
// comprehension: pinned-sum collapse, inner-sum product, sum sinking, sum lifting, entry sum and distribution,
// exponential split, constant extraction, scale extraction (row, then column), the Kronecker split, index-map
// extraction; a family standing directly over a comprehension is tried with it first, so that the collapse sees its
// pins before anything splits the body. At a matrix operation with normal operands: matrix distribution, sum
// narrowing, selector pushing, identity removal, scale floating, interchange. A rule's right side is normalized in
// turn. Normal forms are memoized by term and the families its indices name, so a term used twice is normalized once.

#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "Build.h"
#include "Equivalence.h"
#include "Order.h"
#include "Rule.h"
#include "Written.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {

class Driver;

// The termination order advises on the program's reduction. Both reductions share the memo and term limit.
enum class ReductionOf : std::uint8_t { program, alternative };

// How a normalization runs (the pass's options, Transforms/Normalize.cpp): the inner-sum product on; the fork check
// (at every term reached, every other rule application taken too and both normal forms compared by ≈,
// a difference an internal error); and the strategy, or with a seed other than 0 the rules applied in a random order,
// of rule and of position, the same for the same seed.
struct Options {
  bool innerSumProduct = true;
  bool forkCheck = false;
  // A rule application that does not lower the termination order (Order.h, a development advisory) is an internal
  // error rather than a counted miss: what the tests of our own programs ask for. Read only in the builds with
  // assertions, the only ones that check the order.
  bool enforceTerminationOrder = false;
  std::uint64_t seed = 0;
  // A check's own allowance of terms (a random order's comparison with the strategy): past it, an internal error of the
  // check. Unset, the program's budget of normalized terms, a refusal.
  std::optional<std::uint64_t> checkTerms;
  // The steps a dev check's meter scope allows (Queries::CheckScope); unset, Queries::checkSteps.
  std::optional<std::uint64_t> checkSteps;
  // The both-ways check: every matrix rule application made before every operand of its term was in
  // normal form (an EarlyApplication) is checked once the normal form is made (Driver::checkEarlyApplications). The
  // normalize pass turns it on in the builds with assertions. The strategy asks the matrix rules at a term only once
  // its operands are normal, so it makes no such application.
  bool earlyApplicationCheck = false;
};

// A matrix rule application made before every operand of its term was in normal form: the rule read an
// operand as it stood (its left side marked written(...)) or carried it to its right side as written. Normalizing the
// term again with its operands first must give the same normal form, up to the names of bound variables
// (checkEarlyApplication).
struct EarlyApplication {
  const Rule *rule = nullptr;
  TermId term;
  Env env;
  TermId normalForm;                             // the term's normal form with the rule applied first
  OperandUses uses;                              // how the application used each operand
  llvm::SmallVector<std::uint32_t, 2> notNormal; // the operands not in normal form when it applied, ascending
  ReductionOf reduction = ReductionOf::program;
};

// The program's result normalized in place: imported as terms, normalized by a driver, exported as operations;
// failure() after a diagnostic at the program (the pass, Transforms/Normalize.cpp). Its work, the pass's statistics:
// the terms made, the operands of every term built (Terms::operandsBuilt), and the steps marble_math's meter counted
// (Context::work_spent: its decisions, canonical forms and ranges), which a build that asks again adds to.
struct Work {
  std::uint64_t terms = 0;
  std::uint64_t operands = 0;
  std::uint64_t mathSteps = 0;
  std::uint64_t orderSteps = 0;  // the dev check's comparisons of the termination order (0 in a release build)
  std::uint64_t orderMisses = 0; // its rule applications that did not lower the order, counted (0 in a release build)
};
mlir::LogicalResult normalizeResult(ProgramOp program, const Options &options, Work &work);

// Where a rule applies: inside a comprehension (its body, or a family standing directly over one), or at a matrix
// operation whose operands are normal.
enum class Level : std::uint8_t { comprehension, matrix };

// The both-ways check of `early`: its term normalized again by a driver of `options` (which asks the rules at a term
// only once its operands are normal) must have the normal form `early` gave, up to the names of bound variables; an
// internal error naming the rule and the operand otherwise.
mlir::LogicalResult checkEarlyApplication(Build &build, const EarlyApplication &early, const Options &options);
// The driver's check of what a rule's reading of a written sum relies on (readOperand): no reduction rule applies at a
// sum. An internal error naming `rule`, which found a redex at the sum `sum`.
mlir::LogicalResult reportRuleAtASum(const Queries &queries, const Rule &rule, TermId sum);

class Driver {
public:
  Driver(Build &build, const Options &options)
      : build_(build), writer_(build), equivalence_(build.queries()), order_(build.queries()), options_(options),
        state_(options.seed), checkTerms_(options.checkTerms) {}

  // t's normal form under the families `env`; failure() after a diagnostic.
  mlir::FailureOr<TermId> normal(TermId t, const Env &env, ReductionOf reduction);
  // t written as it reads (Written.h): the imported program, before normal().
  mlir::FailureOr<TermId> written(TermId t, const Env &env) { return writer_.written(t, env); }
  // The fork check (DriverModes.cpp) at every term normal() reached, the terms its forks reach among them: after the
  // normal form is made, so that the forks' terms and fresh names come after its own, and a build with the check on
  // prints what one with it off does. Not where an action handler skipped an application (a debug counter): that
  // normal form is not the rules', and another order's need not be ≈ to it.
  mlir::LogicalResult checkForks();
  // The both-ways check (checkEarlyApplication) of every early application normal() made, in a check's meter scope of
  // its own, as the fork check: where Options::earlyApplicationCheck is on.
  mlir::LogicalResult checkEarlyApplications();
  // The work of the termination order's comparisons so far.
  [[nodiscard]] std::uint64_t orderSteps() const { return order_.steps(); }
  // The rule applications that did not lower the termination order so far, by rule: counted in the builds with
  // assertions, unless Options::enforceTerminationOrder makes each an error; empty in the others.
  [[nodiscard]] const std::map<std::string, std::uint64_t, std::less<>> &terminationOrderMisses() const {
    return terminationOrderMisses_;
  }
  // Each rule's applications so far, by name (the compile trace's; Report.h, Trace): every application checked, a
  // memoized term's once.
  [[nodiscard]] const std::map<std::string, std::uint64_t, std::less<>> &ruleCounts() const { return ruleCounts_; }

  // The rules of `level` in ReductionRules order, with the inner-sum product when enabled.
  static llvm::ArrayRef<const Rule *> rules(Level level, const Queries &queries);

private:
  Traversal<mlir::FailureOr<TermId>> normalizeTerm(TermId t, const Env &env, ReductionOf reduction);
  // t's normal form by the strategy (Driver.cpp), or by a random order (DriverModes.cpp).
  Traversal<mlir::FailureOr<TermId>> strategyNormal(TermId t, const Env &env, ReductionOf reduction);
  // The normal form of t's operands made normal, `combined`: the family's rules again, then the matrix rules.
  Traversal<mlir::FailureOr<TermId>> combinedNormal(TermId t, TermId combined, const Env &env, ReductionOf reduction);
  Traversal<mlir::FailureOr<TermId>> randomNormal(TermId t, const Env &env, ReductionOf reduction);
  // The first rule of `level`, in order, that applies at t, and its right side normalized; nullopt when none does.
  Traversal<mlir::FailureOr<std::optional<TermId>>> rewrite(Level level, TermId t, const Env &env,
                                                            ReductionOf reduction);
  // A step's checks, `right` the right side of `rule` at `left`: the node limit, and in the builds with assertions
  // the termination order (Order.h), for the program's own reduction.
  mlir::LogicalResult checked(const Rule &rule, TermId left, TermId right, const Env &env, ReductionOf reduction);
  // The termination order at that step, a development advisory: in the builds with assertions a step that does not
  // lower it is counted, or an internal error under Options::enforceTerminationOrder; nothing in the others, and no
  // result reads it in any build.
  mlir::LogicalResult checkTerminationOrder(const Rule &rule, TermId left, TermId right, const Env &env);
  // The fork check at t, whose normal form is `out` (DriverModes.cpp); `own`: t is on the strategy's own path, not a
  // fork's (the overlap census, debug type marble-overlaps, counts those).
  mlir::LogicalResult forkCheck(TermId t, const Env &env, TermId out, bool own, ReductionOf reduction);
  // The next number of the seeded sequence (splitmix64, the same on every platform).
  std::uint64_t draw();

  Build &build_;
  Writer writer_; // every right side written as it reads
  Equivalence equivalence_;
  Order order_; // the termination order, a development advisory: read only in the builds with assertions
  Options options_;
  std::uint64_t state_;
  std::map<ScopedTerm, TermId> memo_;
  std::map<std::string, std::uint64_t, std::less<>> ruleCounts_;
  std::map<std::string, std::uint64_t, std::less<>> terminationOrderMisses_;
  std::set<ScopedTerm> open_; // being normalized: met again, a rule's right side led back to it
  std::vector<std::tuple<TermId, Env, TermId, ReductionOf>> forks_; // term, its families, normal form and purpose
  std::vector<EarlyApplication> early_;                             // checked by checkEarlyApplications
  bool skipped_ = false; // an action handler skipped an application: the normal form is no longer the rules' own
  std::optional<std::uint64_t> checkTerms_; // a check's allowance (Options::checkTerms), and the fork check's
};

} // namespace marble::normalize
