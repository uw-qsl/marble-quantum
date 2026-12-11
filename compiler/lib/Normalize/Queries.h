#pragma once

// The questions the normalization rules' side conditions ask, and nothing else: what a formula reads, its reading of a
// comprehension's row and column (closed, row-only, column-only, mixed), its range, formula equality, whether a
// comprehension is a diagonal or a map, whether a term reads a family's index, and the flattening view of +, @ and ⊗
// (through operands of the same operation, so that no rule depends on a use count). The answers are marble_math's, on
// the program's domain, with a comprehension's variables and the indices of the families around it in scope.

#include <compare>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include "Ordinal.h"
#include "Terms.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Canonical.h"
#include "marble/math/Interval.h"
#include "marble/math/ParityView.h"
#include "marble/math/Sign.h"

namespace marble {
class ProgramOp; // from MarbleOps.h; held here as its operation so that the ops' header stays out of every unit
                 // that reads the queries
} // namespace marble

namespace marble::normalize {

struct Found; // Rule.h: what a match worked out for one part of its redex

namespace declaration {
struct Scope;
struct SavedAnswers;
} // namespace declaration

// A family around a term: its index and the index's shape, and whether the term is a comprehension directly under a Σ,
// which the family's rules read together with it. Only there can pinned-sum collapse take a pin of the index, so weight
// extraction leaves such a pin to it. Under ⊕, selector pushing takes the comprehension, pins included, after the
// comprehension's own rules.
struct Family {
  std::string name;
  ShapeType shape;
  bool direct = false;
  bool sum = true; // a Σ, else a ⊕; a formula binder opened by Queries::opened counts as a Σ
  // Whether the family can come down to the term as the terms stand, so that its rules go before the term's
  // (familyFirst): matrix distribution takes it into each summand, scale floating past a scale whose factor does not
  // name its index, and sum narrowing past a chain's operands that do not read it. It cannot pass another family, nor
  // reach an operand of a chain beside one that reads its index, where a wait would be for a collapse that never comes
  // (Σa. (⟦[a = i]⟧ @ ⟦(a + 1)·[i = j]⟧)). An inner family that goes later (collapsed, sunk or narrowed) brings the
  // outer one nearer only then; until then no wait is owed (a wait only removes applications).
  bool reachable = true;
  // A field added here is one the rules may read: FamilyKey::of keys it too.
};
// The families around a term, outermost first.
using Env = std::vector<Family>;
// A family as a memo key reads it: its index's name, its shape's (uniqued) address, its kind, directness and reach.
struct FamilyKey {
  // The key of a family as the rules read it, every field of it (familyFirst reads a Σ's kind and reach): the key of an
  // answer about a term under the family (its normal form, its irreducibility), made here so that no memo leaves a
  // field out. Example: a term under Σk and under ⊕k with one shape is two questions, its pins left to pinned-sum
  // collapse under the Σ and taken by scale extraction under the ⊕.
  static FamilyKey of(const Family &family) {
    return FamilyKey{.name = family.name,
                     .shape = family.shape.getAsOpaquePointer(),
                     .sum = family.sum,
                     .direct = family.direct,
                     .reachable = family.reachable};
  }

  std::string name;
  const void *shape = nullptr;
  bool sum = false;
  bool direct = false;
  bool reachable = false;
  friend bool operator==(const FamilyKey &, const FamilyKey &) = default;
  // Shapes by std::compare_three_way, the total order on pointers (< on unrelated ones is unspecified).
  friend std::strong_ordering operator<=>(const FamilyKey &a, const FamilyKey &b) {
    if (const std::strong_ordering c = a.name <=> b.name; c != 0) {
      return c;
    }
    if (const std::strong_ordering c = std::compare_three_way{}(a.shape, b.shape); c != 0) {
      return c;
    }
    return std::tie(a.sum, a.direct, a.reachable) <=> std::tie(b.sum, b.direct, b.reachable);
  }
};
// A term under every family around it, as much of them as a rule's condition may read (familyFirst, debts): the key
// under which a term is recorded as irreducible (Applications.h).
struct IrreducibleKey {
  std::uint32_t term = 0;
  std::size_t environment = 0;
  friend bool operator==(const IrreducibleKey &, const IrreducibleKey &) = default;
  friend std::strong_ordering operator<=>(const IrreducibleKey &, const IrreducibleKey &) = default;
};
// The families around each operand of `term`, under `env`. A family term adds its own index innermost, direct where it
// is a Σ over a comprehension; any other term leaves env with its innermost family no longer direct. Each family's
// reach (Family::reachable) is carried through term to the operand. A family's readers among a chain's operands are
// counted once, so that the n operands of a chain cost n, not n².
class OperandEnvs {
public:
  OperandEnvs(Terms &terms, const Term &term, Env env);
  [[nodiscard]] Env at(std::size_t operand) const;

private:
  struct Readers {
    std::size_t count = 0; // the operands that read the family's index
    std::size_t first = 0; // the first of them
  };
  Env base_;                     // the families for every operand, with the reach that does not depend on the operand
  std::vector<Readers> readers_; // for a chain, by family of `env`
};
// The families around one operand (OperandEnvs).
inline Env operandEnv(Terms &terms, const Term &term, const Env &env, std::size_t operand) {
  return OperandEnvs(terms, term, env).at(operand);
}

class Queries {
public:
  // The queries for a program: a marble_math Context of its own on the program's domain, with its tables and consts
  // declared there; failure() after a diagnostic at the program. `innerSumProduct` says whether that rule applies (on
  // by default, and switchable so that its effect can be measured); sum lifting's condition reads it too.
  static mlir::FailureOr<Queries> of(ProgramOp program, Terms &terms, bool innerSumProduct);
  [[nodiscard]] bool innerSumProduct() const { return innerSumProduct_; }

  // The scope of comp's body under `env`: its row and column variables over their shapes, then the families' indices,
  // innermost first (so a name resolves to the nearest binder). Made once for the compile and kept, each scope on the
  // one a variable shorter, so that every question under it is asked under one scope, which the Context registers
  // once (math::Scope); valid while the queries live.
  mlir::FailureOr<std::reference_wrapper<const math::Scope>> scopeOf(const Term &comp, const Env &env);
  // The questions put to marble_math by the questions below, and those answered from the queries' memory instead: the
  // report's work (questionsAskedOfMath, questionsAnsweredFromMemory).
  [[nodiscard]] std::uint64_t questionsAskedOfMath() const { return questionsAskedOfMath_; }
  [[nodiscard]] std::uint64_t questionsAnsweredFromMemory() const { return questionsAnsweredFromMemory_; }
  // e written so that every axis it names is one it reads (reads): e itself where it already is, else e with each
  // unread axis given 0, or its canonical form where it reads none. A rule moves a formula to another comprehension, or
  // renumbers its axes, by what it reads, so a formula still naming an axis that range analysis showed it does not read
  // would mean something else there: (i + [j < N])^2 on Range N moved to the rows' diagonal, where j ranges over the
  // rows; a dead $i.1 renumbered to the old $i.2; [i == j + N] on Range N, which is 0, scaled out with i and j named.
  mlir::FailureOr<math::ExprId> asRead(const Term &comp, const Env &env, math::ExprId e);
  // e's canonical form in comp's scope, written back as a formula: a closed e as it reads.
  mlir::FailureOr<math::ExprId> asCanonical(const Term &comp, const Env &env, math::ExprId e);
  // The product e as its distinct factors' powers, each factor's canonical form in comp's scope where no larger
  // (math::as_powers): a scale's factor as written.
  mlir::FailureOr<math::ExprId> asPowers(const Term &comp, const Env &env, math::ExprId e);

  mlir::FailureOr<math::Reading> reading(const Term &comp, const Env &env, math::ExprId e);
  mlir::FailureOr<std::vector<math::Axis>> reads(const Term &comp, const Env &env, math::ExprId e);
  // A comparison of a single bit with 0 or 1 reads its coordinate where the bit is present. With
  // three or more index values, the bit is also nonlinear as a function of that coordinate.
  struct ReadBitComparison {
    math::Axis axis;
    math::Integer position;
    bool failsOnOdd;
    bool indexIsNonlinear;
  };
  mlir::FailureOr<std::optional<ReadBitComparison>> readBitComparison(const Term &comp, const Env &env, math::ExprId e);
  // The target row component reached by a source axis when projecting formulas to a tuple.
  struct ProjectedAxis {
    math::Axis source;
    std::size_t component;
  };
  // Reuse the support of each source factor on a verified equal-extent, injective map of its axes.
  // The images come from substituting the source axes by their target row components.
  mlir::LogicalResult rememberProjectedReadings(const Term &source, const Term &target, const Env &env,
                                                llvm::ArrayRef<ProjectedAxis> projection,
                                                llvm::ArrayRef<math::ExprId> factors,
                                                llvm::ArrayRef<math::ExprId> images);

  // The exponential split's groups of e, each as its units (math::components; the order's splits count them), the
  // sides being comp's row and column; for a sign (`parity`) e is read through an even modulus, even summands left out.
  mlir::FailureOr<std::vector<std::vector<math::ExprId>>> components(const Term &comp, const Env &env, math::ExprId e,
                                                                     bool unimodular, bool parity, bool bySide = false);
  // e's range, or nullopt where range analysis does not know it or e is no Index up to conj (math::index_up_to_conj).
  mlir::FailureOr<std::optional<math::Interval>> range(const Term &comp, const Env &env, math::ExprId e);
  // A product's range with each end kept as its factors' (math::factored_interval), or null where e is no product
  // whose factors' signs are decided: a shared handle to one copy, so that neither an answer from memory nor a match
  // that carries it copies the factors.
  mlir::FailureOr<std::shared_ptr<const math::FactoredInterval>> productRange(const Term &comp, const Env &env,
                                                                              math::ExprId e);
  // e >= 0 everywhere in comp's scope (nonnegative's true).
  mlir::FailureOr<bool> atLeastZero(const Term &comp, const Env &env, math::ExprId e);
  // Whether e >= 0 everywhere in comp's scope (true), e < 0 everywhere (false), or neither is decided (unknown), for
  // an Index formula up to conj (math::nonneg): a product's from its factors' signs, any other formula's from its
  // range.
  mlir::FailureOr<math::Tri> nonnegative(const Term &comp, const Env &env, math::ExprId e);
  // Whether a matrix type's shapes have constant extents (no parameter). A class of such a shape gets the
  // parameter-free constructions (dense, compression, the fused core) from its matrix, so exploration rules that only
  // regroup its terms (merging, the common scale) are skipped there to save compile time, at some loss where a sum
  // combinator over the terms would be the best result.
  [[nodiscard]] bool parameterFree(MatrixType type);
  // The signed spelling of one comparison, if available in the term's scope.
  mlir::FailureOr<std::optional<math::ExprId>> comparisonSign(const Term &comp, const Env &env, math::ExprId e);
  void enableComparisonSigns() { comparisonSignsEnabled_ = true; }
  [[nodiscard]] bool comparisonSignsEnabled() const { return comparisonSignsEnabled_; }
  // Whether e is even at every point of comp's scope (math::even): a summand no sign's exponent reads.
  mlir::FailureOr<bool> even(const Term &comp, const Env &env, math::ExprId e);
  // e's canonical form in comp's scope (the constructions' questions about sizes, bounds and steps).
  mlir::FailureOr<math::PolyId> canonicalIn(const Term &comp, const Env &env, math::ExprId e);
  // p >= 0 everywhere in comp's scope, decided by the decider (nonneg's true).
  mlir::FailureOr<math::Tri> nonnegative(const Term &comp, const Env &env, math::PolyId p);
  mlir::FailureOr<bool> decidedNonnegative(const Term &comp, const Env &env, math::PolyId p);
  // Whether e's value is 0 everywhere in comp's scope: its canonical form there is the number 0 (math::canonical_zero),
  // never judged by its spelling. The one question for a rule's closed group and a class's zero weight.
  mlir::FailureOr<bool> valueIsZero(const Term &comp, const Env &env, math::ExprId e);
  // Formula equality.
  mlir::FailureOr<bool> equal(const Term &comp, const Env &env, math::ExprId a, math::ExprId b);
  // e's summands, as written and up to distributivity.
  mlir::FailureOr<std::vector<math::ExprId>> summands(math::ExprId e);
  // The same value's additive reading, even when normalization keeps a complement in one bracket.
  mlir::FailureOr<std::vector<math::ExprId>> additiveSummands(math::ExprId e);
  mlir::FailureOr<std::vector<math::ExprId>> distributedSummands(math::ExprId e);
  // e's factors as written (math::compact_factors): the view every rule that reads a product part by part starts from.
  mlir::FailureOr<std::vector<math::ExprId>> writtenFactors(math::ExprId e);
  // An index part's extent (RuleReads.h: extent, which `find` works out) in comp's scope: a question about the part and
  // the scope alone, so every comprehension that holds the part shares one answer.
  mlir::FailureOr<Found> indexPartExtent(const Term &comp, const Env &env, math::ExprId part,
                                         llvm::function_ref<mlir::FailureOr<Found>()> find);
  // e's factors in comp's scope. A bracket comparing values over several axes is read by the tuple law as one
  // pin per axis ([x = y] is [x.1 = y.1]·[x.2 = y.2]), so that each axis is seen alone. Each factor is written as it
  // reads (asRead), and an equation is solved for an axis it determines ([i + j = c] read [i = c − j]: isolatedPin). A
  // factor written 1 is dropped; one that only reads as 1 stays, closed, for constant extraction.
  // With `solved` false the equations stay as they read, unsolved: a split's output renames a factor and gives an axis
  // it does not read 0, both of which the order's counts keep, while solving would move terms across the equation.
  mlir::FailureOr<std::vector<math::ExprId>> factors(const Term &comp, const Env &env, math::ExprId e,
                                                     bool solved = true);
  // The axes of the variable `name` in comp's scope (its row, its column, a family's index; the innermost binds it),
  // or nullopt for a name nothing there binds.
  static std::optional<std::size_t> axesOf(const Term &comp, const Env &env, llvm::StringRef name);
  // Component j (1-based) of e, a value over `axes` axes: a variable's own component, a tuple's item, else the
  // projection; e itself over one axis.
  mlir::FailureOr<math::ExprId> component(math::ExprId e, std::uint32_t j, std::size_t axes);

  // An axis of a variable as a formula names it: its number, or every axis (the whole variable over several).
  struct Slot {
    bool whole = false;
    std::uint32_t axis = 0;
    friend bool operator==(const Slot &, const Slot &) = default;
  };
  // A pin [v = image] of the variable `name` over `axes` axes, in either order: the axis it pins and the other side.
  struct Pin {
    Slot slot;
    math::ExprId image;
  };
  [[nodiscard]] std::optional<Pin> pinOn(math::ExprId f, llvm::StringRef name, std::size_t axes) const;

  // Whether comp is a diagonal ⟦u·[x = y]⟧ on equal shapes: a pin [x.k = y.k] for every axis among its factors, and
  // each other factor reading one side at most (under the pins the two sides are one).
  mlir::FailureOr<bool> isDiagonal(const Term &comp, const Env &env);
  // A diagonal's weight: its factors other than the pins [x.k = y.k], each reading one side at most; nullopt where comp
  // is not a diagonal (what the diagonal constructions load).
  mlir::FailureOr<std::optional<std::vector<math::ExprId>>> diagonalWeight(const Term &comp, const Env &env);
  // Whether t is the identity in any of its forms: one comprehension on equal shapes that pins each axis to its partner
  // and has no other factor (⟦[x = y]⟧ on any shape, ⟦1⟧ on Unit), or a ⊗ of identities, which includes
  // Build::identity's normal form.
  mlir::FailureOr<bool> isIdentity(TermId t, const Env &env);
  // Whether a comprehension is an unweighted identity, including equality expressed by complementary guards.
  mlir::FailureOr<bool> isIdentityOnSupport(TermId t, const Env &env);
  // ⟦[A = y]⟧, a pin [A_k = y.k] for every column axis and no other factor, each A_k reading the row only; or its
  // mirror ⟦[x = A]⟧.
  mlir::FailureOr<bool> isMap(const Term &comp, const Env &env) { return map(comp, env, Images::otherOrClosed); }
  // A map whose images each read the other side, none closed: the measure's piece (Measure.h).
  mlir::FailureOr<bool> isStrictMap(const Term &comp, const Env &env) { return map(comp, env, Images::other); }

  // A development check can build a fixed number of terms beyond the program's own normal form.
  // The marble_math steps a dev check may take (checkSteps), in a meter scope of its own: the larger of the program's
  // work budget and the default, never charged to the program, so a program near its work budget is refused alike in
  // a build with the checks and one without.
  [[nodiscard]] std::uint64_t checkSteps() const { return 10'000'000; }
  [[nodiscard]] std::uint64_t checkAllowance() const {
    const std::uint64_t made = terms_->size();
    const std::uint64_t allowed = kDevelopmentCheckTerms;
    return allowed > UINT64_MAX - made ? UINT64_MAX : made + allowed;
  }

  // A name no variable of the program has, `base` and a number, reserved for a rule's new variable.
  std::string fresh(const std::string &base);
  // The name of a question's `position`-th new variable of `base`, fresh when first asked and the same ever after (as
  // a binder's probe is kept by depth): variables a question names apart only from each other (a register's renamed
  // components, DiagonalRegisterRead.cpp) then read alike in every question, so that what two questions make alike is
  // one formula, its answers found once.
  const std::string &freshAt(const std::string &base, std::size_t position);
  // e's binder, a formula Σ or Π, opened for asking about its body: the body with the bound variable replaced by a
  // probe (a name reserved for questions, never built into a term), and `env` extended with the probe over the binder's
  // shape. Each depth has its own probe, since a binder opened inside another's body must be named apart: one name for
  // both would read the inner variable as the outer's (giving, for one, a magnitude 0 for a nonzero sum).
  struct Opened {
    math::ExprId body;
    Env env;
    [[nodiscard]] const std::string &probe() const { return env.back().name; }
  };
  mlir::FailureOr<Opened> opened(math::ExprId binder, const Env &env);
  [[nodiscard]] const std::string &probe() const { return probes_.front(); } // the outermost
  [[nodiscard]] bool isProbe(llvm::StringRef name) const { return llvm::is_contained(probes_, name); }

  // Whether t reads the index `name` of a family around it.
  bool termReads(TermId t, llvm::StringRef name) { return terms_->indices(t).contains(name.str()); }
  // Whether no rule rewrites a term anywhere under its families (Applications.h's irreducible), where known: the driver
  // records the normal forms it reaches and the checks look them up.
  [[nodiscard]] IrreducibleKey irreducibleKey(TermId term, const Env &env);
  // The families `env`, interned: equal environments, one number (0 for none).
  [[nodiscard]] std::size_t environmentKey(const Env &env);
  [[nodiscard]] std::size_t environmentPrefixes() const { return environmentPrefixes_.size(); }
  [[nodiscard]] std::optional<bool> knownIrreducible(const IrreducibleKey &key) const {
    const auto found = irreducibles_.find(key);
    return found == irreducibles_.end() ? std::nullopt : std::optional(found->second);
  }
  void recordIrreducible(IrreducibleKey key, bool irreducible) { irreducibles_.try_emplace(key, irreducible); }
  // The first or the last operand of an add, a matmul or a kron, through operands of the same operation: the boundary
  // a rule at a parent reads, never the interior (its operands are normal), so a chain shared k deep costs k.
  TermId boundary(TermId t, bool last);

  [[nodiscard]] math::Context &context() const { return *ctx_; }
  // A memo's new entry, kept for the rest of the pass: its key, its value and the map's links (kMemoEntryWords), and
  // `more` words it holds besides, paid for as storage the compilation keeps (math::Context::keep_storage).
  static constexpr std::uint64_t kMemoEntryWords = 10;
  void keepMemoEntry(std::uint64_t more = 0) const { ctx_->keep_storage(kMemoEntryWords + more); }
  // A shape's extents as polynomials of the Context, computed once per shape: a scope is made for every factor of a
  // product each time, and recomputing its sizes' canonical forms would dominate asRead's cost.
  mlir::FailureOr<std::vector<math::PolyId>> extents(ShapeType shape);
  [[nodiscard]] math::Formulas &formulas() const { return dialect_->formulas(); }
  [[nodiscard]] MarbleDialect &dialect() const { return *dialect_; }
  [[nodiscard]] Terms &terms() const { return *terms_; }
  [[nodiscard]] ProgramOp program() const;

  // A marble_math answer: its value, or failure() after a diagnostic at the program. An optional scope keeps
  // returned budget refusals, including those from a nested decision whose meter has already gone away.
  template <class T> mlir::FailureOr<T> answered(std::expected<T, math::Error> answer) {
    if (!answer.has_value()) { // at the term being normalized, or the terms a rule matched (Terms::here)
      if (math::implementation_fault(answer.error().code)) {
        return reportInternalError(terms_->here(), "normalizing the term", answer.error());
      }
      if (check_ && answer.error().code == math::ErrorCode::budget_exceeded) {
        check_->noteBudgetRefusal(answer.error());
      } else if (!checkCut()) {
        terms_->writeRefusal(answer.error().message);
      }
      return mlir::failure();
    }
    return *std::move(answer);
  }

  // Runs marble_math work, while it lives, in a meter scope of its own (math::MeterScope of `kind`), whose refusal ends
  // what runs in it rather than the compilation. It serves a dev check (DriverModes.cpp: the termination order's
  // comparison, the fork check), which is then inconclusive so that a release build, which runs no check, compiles the
  // same programs; a recipe (a candidate's work in Selector::optional, the certificate's witnesses); and one size's
  // work (its prices in Selector::atSize, its lowering in lower::lower, past which that size declines), which every
  // build does.
  class CheckScope {
  public:
    CheckScope(Queries &queries, math::ScopeKind kind, std::uint64_t steps)
        : queries_(queries), scope_(queries.context(), kind, steps), previous_(queries.check_),
          previousAnswers_(queries.declarationAnswersInCheck_) {
      enter(kind);
    }
    CheckScope(Queries &queries, math::MeterAllowance &allowance)
        : queries_(queries), scope_(queries.context(), allowance), previous_(queries.check_),
          previousAnswers_(queries.declarationAnswersInCheck_) {
      enter(allowance.kind());
    }
    ~CheckScope() {
      queries_.check_ = previous_;
      queries_.declarationAnswersInCheck_ = previousAnswers_;
    }
    CheckScope(const CheckScope &) = delete;
    CheckScope &operator=(const CheckScope &) = delete;
    CheckScope(CheckScope &&) = delete;
    CheckScope &operator=(CheckScope &&) = delete;
    // The check stopped by its own steps, and its refusal; `pastBudget` where that refusal is a budget's, the only one
    // a scope keeps to itself (an internal error is the compilation's: MeterScope).
    [[nodiscard]] bool cut() const { return refusal().has_value(); }
    [[nodiscard]] bool pastBudget() const { return cut() && refusal()->code == math::ErrorCode::budget_exceeded; }
    [[nodiscard]] const std::optional<math::Error> &refusal() const {
      const auto &metered = scope_.refusal();
      return !returnedRefusal_ || (metered && math::implementation_fault(metered->code)) ? metered : returnedRefusal_;
    }

  private:
    friend class Queries;
    void noteBudgetRefusal(const math::Error &error);
    Queries &queries_;
    math::MeterScope scope_;
    void enter(math::ScopeKind kind) {
      queries_.check_ = this;
      if (kind == math::ScopeKind::check) {
        queries_.declarationAnswersInCheck_ = &answers_;
      }
    }
    CheckScope *previous_;
    std::shared_ptr<declaration::SavedAnswers> answers_;
    std::shared_ptr<declaration::SavedAnswers> *previousAnswers_;
    std::optional<math::Error> returnedRefusal_;
  };
  // Discards diagnostics caused by running out of budget in optional work. A reported compiler fault
  // passes through every enclosing scope and takes precedence over a budget cut in that scope.
  //
  // An attempt (an exploration rule or a construction tried at one term: the kinds attempt and independent_attempt)
  // only adds or declines. An error that is neither a budget's nor the compiler's, raised while it runs, is its own: a
  // question its header asks that has no answer at this term (parity of a coordinate of two axes, say). The scope
  // takes that error as the attempt's decline, written to the trace (-debug-only=marble-normalize), and nothing reaches
  // the compilation's errors; a compiler fault, a header's own included (reportHeaderFault), still passes on. Example:
  // a diagonal header whose pattern is [row == column] * (-1)^parity(row), tried on the diagonal the entry loader
  // writes with its rows' and columns' registers joined into one coordinate of two axes, declines there, and the entry
  // loader's other offers stand.
  class OptionalWorkScope : public CheckScope {
  public:
    OptionalWorkScope(Queries &queries, math::MeterAllowance &allowance);
    ~OptionalWorkScope();
    OptionalWorkScope(const OptionalWorkScope &) = delete;
    OptionalWorkScope &operator=(const OptionalWorkScope &) = delete;
    OptionalWorkScope(OptionalWorkScope &&) = delete;
    OptionalWorkScope &operator=(OptionalWorkScope &&) = delete;
    [[nodiscard]] bool reportedFault() const { return reportedFault_; }
    [[nodiscard]] mlir::LogicalResult checkFault(mlir::Location where, std::string_view operation) const;
    // An attempt, as above.
    [[nodiscard]] bool attempt() const { return attempt_; }

  private:
    bool reportedFault_ = false;
    bool attempt_;
    const Terms &terms_; // whose refusals the attempt keeps while it runs
    mlir::ScopedDiagnosticHandler diagnostics_;
  };
  [[nodiscard]] bool checkCut() const { return check_ && check_->cut(); }
  // Optional work, such as a candidate or an exploration rule side, runs in its own allowance.
  // A budget refusal ends the work and gives its reason in cut, while compiler faults reach the caller.
  template <class Body>
  mlir::LogicalResult optionalWork(math::MeterAllowance &allowance, Body &&body, std::optional<math::Error> &cut) {
    const OptionalWorkScope scope(*this, allowance);
    const mlir::LogicalResult result = scope.cut() ? mlir::failure() : std::forward<Body>(body)();
    if (mlir::failed(scope.checkFault(terms_->here(), "checking optional work"))) {
      return mlir::failure();
    }
    if (scope.pastBudget()) {
      cut = *scope.refusal();
      return mlir::success();
    }
    // An attempt that failed for any other reason than a budget or a fault declines: no match, and nothing reported.
    return scope.attempt() ? mlir::success() : result;
  }

private:
  friend struct declaration::Scope;
  std::shared_ptr<declaration::SavedAnswers> declarationAnswers_;
  // A development advisory can read completed compilation answers. Any further answers belong to that check.
  std::shared_ptr<declaration::SavedAnswers> *declarationAnswersInCheck_ = nullptr;

  // What a map's images may read: the other side only, or that or nothing.
  enum class Images : bool { other, otherOrClosed };
  mlir::FailureOr<bool> map(const Term &comp, const Env &env, Images images);
  Queries(ProgramOp program, math::Context *ctx, MarbleDialect *dialect, Terms *terms);

  mlir::FailureOr<bool> diagonal(const Term &comp, const Env &env, bool weighted);
  // diagonalWeight, computed.
  mlir::FailureOr<std::optional<std::vector<math::ExprId>>> diagonalWeightOf(const Term &comp, const Env &env);

  mlir::Operation *program_;           // the ProgramOp's operation
  std::unique_ptr<math::Context> own_; // the program's own Context, which ctx_ points to except under a fault
  math::Context *ctx_;
  MarbleDialect *dialect_;
  Terms *terms_;
  std::set<std::string> taken_;         // every variable name the program binds, and those made since
  llvm::StringMap<std::uint64_t> next_; // each fresh name's base: the number it last took
  std::vector<std::string> probes_;     // by depth
  // freshAt's names, by base, then position
  llvm::StringMap<std::vector<std::string>> freshAt_;
  llvm::DenseMap<ShapeType, std::vector<math::PolyId>> extents_;
  // What a variable of a term's scope is to the term: its row or its column (a comprehension's), or the index of a
  // family around it. The answers the queries remember read the term's row and column by name (reading, components,
  // the solved factors, asRead), so a scope says which of its variables they are: ⟦i, j⟧ and a sum under Σi Σj over the
  // same shapes have one math::Scope but two scopes here, and two keys. A term that is no comprehension has no row or
  // column (its names are empty), and its answers read nothing else of it.
  enum class ScopeVariable : std::uint8_t { row, column, familyIndex };
  // scopeOf's scopes, each made once: the empty scope first, then each as a scope made before and one variable more,
  // by that scope, the variable's name, its shape (its uniqued address) and what it is to the term. In a deque, so that
  // a scope handed out stays where it is. A key's name is the text the scope's own variable holds, which lives as long
  // as the queries, so a question looks its scope up without copying a name.
  using ScopeExtension = std::tuple<std::size_t, llvm::StringRef, const void *, ScopeVariable>;
  llvm::DenseMap<ScopeExtension, std::size_t> scopeExtensions_;
  std::deque<math::Scope> scopes_ = std::deque<math::Scope>(1);
  // The scope scopes_[scope] with `name` over `shape` after its variables, `variable` to the term: its index in
  // scopes_.
  mlir::FailureOr<std::size_t> extendedScope(std::size_t scope, llvm::StringRef name, ShapeType shape,
                                             ScopeVariable variable);
  // asRead and factors, computed (what the queries remember).
  mlir::FailureOr<math::ExprId> asReadOf(const Term &comp, const Env &env, math::ExprId e);
  mlir::FailureOr<std::vector<math::ExprId>> factorsOf(const Term &comp, const Env &env, math::ExprId e, bool solved);
  // Whether the pin [x = image] of `axis` holds at some point of comp's scope at every size the scope allows (a point
  // whose image is decided to lie in the axis's range): factorsOf reads the other factors at a pin only there.
  mlir::FailureOr<bool> pinHoldsSomewhere(const Term &comp, const Env &env, const math::Axis &axis, math::ExprId image);
  mlir::FailureOr<bool> pinHoldsAtAWitness(const Term &comp, const Env &env, const math::Axis &axis,
                                           math::ExprId image);
  // A view of a formula that reads nothing else (its summands, its factors as written), which `read` works out: one
  // answer for the formula, wherever it stands.
  enum class FormulaView : std::uint8_t { summands, additiveSummands, distributedSummands, writtenFactors };
  using ViewedFormula = std::pair<std::uint32_t, std::uint8_t>; // a formula and a view
  mlir::FailureOr<std::vector<math::ExprId>>
  viewed(math::ExprId e, FormulaView view,
         llvm::function_ref<std::expected<std::vector<math::ExprId>, math::Error>()> read);
  // scopeOf's scope as its index in scopes_: the key of every answer the queries remember.
  enum class CoordinateOrder : std::uint8_t { asWritten, interchangeable };
  mlir::FailureOr<std::uint32_t> scopeIndexOf(const Term &comp, const Env &env,
                                              CoordinateOrder order = CoordinateOrder::asWritten);

  // The queries' memory: each answer of a pure question (one that reads only the program's Context, the scope, the
  // formulas and its arguments) once per scope, formula and arguments, so that the copies of an entry that share a
  // factor ask about it once. Only answers are remembered: never a refusal, an answer given past a refusal or with a
  // decision stopped at its limit (it depends on the budget). A dev check neither reads nor writes the memory and its
  // questions are not counted, so that its outcome and the program's counts are those of a build without checks.
  template <class Key, class Value, class Ask>
  mlir::FailureOr<Value> remembered(llvm::DenseMap<Key, Value> &memory, const Key &key, Ask &&ask);
  // A marble_math answer to one of those questions (answered), counted.
  template <class T> mlir::FailureOr<T> askedOfMath(std::expected<T, math::Error> answer) {
    questionsAskedOfMath_ += math::development_check_running() ? 0 : 1; // a dev check's questions are its own
    return answered(std::move(answer));
  }
  using ScopedFormula = std::pair<std::uint32_t, std::uint32_t>;              // a scope and a formula
  using ScopedPair = std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>; // a scope and two formulas
  using ScopedFlags = std::tuple<std::uint32_t, std::uint32_t, unsigned>;     // a scope, a formula and switches
  // Formula support before the coordinate's extent is supplied, and widths by canonical extent.
  llvm::DenseMap<std::uint32_t, std::optional<math::CoordinateBitTest>> coordinateBitTests_;
  llvm::DenseMap<std::uint32_t, std::optional<math::PolyId>> extentWidths_;
  llvm::DenseMap<ScopedFormula, std::vector<math::Axis>> readsMemory_;
  llvm::DenseMap<ScopedFormula, math::Reading> readingMemory_;
  llvm::DenseMap<ScopedFormula, std::optional<math::Interval>> rangeMemory_;
  llvm::DenseMap<ScopedFormula, std::shared_ptr<const math::FactoredInterval>> productRangeMemory_;
  llvm::DenseMap<ScopedFormula, bool> evenMemory_;
  llvm::DenseMap<ScopedFormula, std::optional<math::ExprId>> comparisonSignMemory_;
  bool comparisonSignsEnabled_ = false;
  llvm::DenseMap<ScopedFormula, math::PolyId> canonicalMemory_;
  llvm::DenseMap<ScopedFormula, math::Tri> nonnegativeMemory_; // by polynomial, not formula
  llvm::DenseMap<ScopedFormula, math::Tri> signMemory_;        // by formula
  llvm::DenseMap<ScopedFormula, bool> zeroMemory_;
  llvm::DenseMap<ScopedFormula, math::ExprId> asReadMemory_;
  llvm::DenseMap<ScopedFormula, math::ExprId> asCanonicalMemory_;
  llvm::DenseMap<ScopedFormula, math::ExprId> asPowersMemory_;
  llvm::DenseMap<ScopedPair, bool> equalMemory_;
  llvm::DenseMap<ScopedFlags, std::vector<math::ExprId>> factorsMemory_;
  llvm::DenseMap<ScopedFlags, bool> pinHoldsMemory_; // by the pin's image and its axis (side and component)
  llvm::DenseMap<ViewedFormula, std::vector<math::ExprId>> viewMemory_;
  llvm::DenseMap<ScopedFormula, std::shared_ptr<const Found>> extentMemory_;
  llvm::DenseMap<ScopedFlags, std::vector<std::vector<math::ExprId>>> componentsMemory_;
  std::uint64_t questionsAskedOfMath_ = 0;
  std::uint64_t questionsAnsweredFromMemory_ = 0;
  CheckScope *check_ = nullptr; // the innermost optional scope
  bool innerSumProduct_ = true;

  // A nonempty environment is one family appended to its interned prefix, for example Σx around Σy.
  std::map<std::pair<std::size_t, FamilyKey>, std::size_t> environmentPrefixes_;
  std::map<IrreducibleKey, bool> irreducibles_;
  // diagonalWeight's answers, by the comprehension's body, type and variables and its interned environment: every
  // construction that reads a piece asks whether it is a diagonal, and the answer reads nothing else. Kept outside the
  // dev checks only, so that a build with them spends what one without does.
  using ComprehensionKey = std::tuple<std::uint32_t, const void *, std::string, std::string, std::size_t>;
  std::map<ComprehensionKey, std::optional<std::vector<math::ExprId>>> diagonalWeights_;
};

template <class Key, class Value, class Ask>
mlir::FailureOr<Value> Queries::remembered(llvm::DenseMap<Key, Value> &memory, const Key &key, Ask &&ask) {
  if (math::development_check_running()) { // a dev check's question: asked as a build without the checks would,
                                           // uncounted
    return std::forward<Ask>(ask)();
  }
  if (const auto found = memory.find(key); found != memory.end()) {
    ++questionsAnsweredFromMemory_;
    return found->second;
  }
  const std::uint64_t undecided = ctx_->undecided();
  mlir::FailureOr<Value> answer = std::forward<Ask>(ask)();
  if (mlir::succeeded(answer) && !ctx_->meter_refused() && ctx_->undecided() == undecided) {
    memory.try_emplace(key, *answer);
  }
  return answer;
}

} // namespace marble::normalize
