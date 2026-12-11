#pragma once

// Formulas written as they read. In every formula a rule writes, and in the imported program, each maximal closed
// subformula that names an axis or a family's index it does not read, and each closed bracket, is written as its
// canonical form ("closed": it reads no axis, though it may read a family's index). A scale's factor is written as its
// distinct factors' powers, each in its canonical form where that is no larger, its literals folded, and a scale whose
// factor folds to one becomes its operand. This keeps index parts and measures out of subformulas that cancel, and
// keeps a term from naming an index it does not read: ⊕a. ⟦(a − j + j)·[i ≤ j]⟧ is ⊕a. ⟦a·[i ≤ j]⟧,
// Σa. ⟦(−1)^a·(−1)^a⟧ is Σa. ⟦1⟧, [1 == 1] is 1, and (−1·(−1)^1)·A is A. Sound by formula equality: a canonical form
// equals its formula on the scope.
//
// A complemented bracket is written as the one bracket it equals (math::complement_as_one_bracket): 1 − [i ≤ j] and
// [not i ≤ j] are [j < i], as the front end writes i > j, and 1 − [i = j] and [i ≠ j] are [not i = j]. Every spelling
// of one condition is then one formula, which every rule reads alike: distribution never splits 1 − [c] into a sum that
// [not c] would not be (bracket complement offers that split as an alternative), and a bound reads a bracket as at
// most 1.
//
// A bracket's copies in an entry's product are one bracket ([c]·[c] is [c]: a bracket is 0 or 1).
//
// An entry's factors are written as powers, as a scale's factor is: its product region, the graph below the entry
// through products, quotients and negations, read once from its top (math::written_factors) before anything else
// reads the entry, whose reading would multiply copies out, and once more when its operands are written. Equal sums are
// one power, x·x^2 being x^3 for a sum x that reads at most one of the comprehension's sides and no binder's variable,
// so that a value written as k copies (a definition's square, nested) is one factor, as its power is, and scale split
// never cuts its copies one at a time, each partial expansion i^a·(i + 1)^m a class of its own (32 copies of
// i + 1 took 385,186 steps, (i + 1)^32 about 2,000). A sum read on both sides keeps its copies, which distribution
// multiplies out (its route: (i − j)^2 as a power has none); every other factor stays as written, copies too. Sound by
// the ring's laws.
//
// A divisor's power of a base proved nonzero on the scope cancels against the product's, x^a / x^b being x^(a − b), 1
// or 1 / x^(b − a), as math's meadow reduces x^a·inv(x)^b where x ≠ 0 (Meadow.cpp): [i = j]·2·(i + 1)^K / (i + 1)^K
// is [i = j]·2, as [i = j]·2·((i + 1)^K / (i + 1)^K) was by its closed quotient's canonical form. Nonzero is proved
// by range analysis of the base alone, never by expanding its power; a base that may be 0 keeps its quotient, since
// x^a / x^b at x = 0 is 0 (s / 0 = 0). Brackets and numbers are left to the rules that read them.
//
// Only the entry's region: an operation's argument (a phase's exponent, a sign's, an exponential's) is read by the
// rules that read that operation, as it stands. The side cut multiplies a phase's product of sums out by sides and
// writes its rest, (x + 1)·(x + 1) + −1, for its own next reading; written (x + 1)^2 + −1 there, the cut would cut
// again. as_powers likewise reads a scale's factor's products and leaves its operations' arguments alone.

#include <map>
#include <string>

#include "Build.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {

class Writer {
public:
  explicit Writer(Build &build) : build_(build) {}

  // t under the families `env` with every comprehension's body and every scale's factor written as it reads; each term
  // under the same families once, so that a rule's right side costs what it made.
  mlir::FailureOr<TermId> written(TermId t, const Env &env);

private:
  Traversal<mlir::FailureOr<TermId>> writeTerm(TermId t, const Env &env);
  // e, a formula of comp's (a scale's factor: of a comprehension of no axis), written as it reads.
  mlir::FailureOr<math::ExprId> formula(const Term &comp, const Env &env, math::ExprId e);
  // Whether e, closed, names a variable it does not read: comp's row or column, or a family's index of `env`.
  mlir::FailureOr<bool> namesUnread(const Term &comp, const Env &env, math::ExprId e);
  // The entry e (comp's body, or a scale's factor) written as powers where that changes it (the header's): its product
  // region read once and rewritten with its grouped factors taken out and their powers after it, every other factor as
  // it stands; nullopt where nothing groups or cancels. The entry's sort is kept.
  mlir::FailureOr<std::optional<math::ExprId>> asPowers(const Term &comp, const Env &env, math::ExprId e);
  // Whether e ≠ 0 at every point of comp's scope by range analysis: its range's low end at least 1, or its high end at
  // most −1. False for a formula range analysis does not bound (a scalar), or one that reads a binder's variable.
  mlir::FailureOr<bool> provedNonzero(const Term &comp, const Env &env, math::ExprId e);
  // Whether factors equal to e stand as one power: e a sum that reads at most one of comp's sides and no binder's
  // variable. A sum read on both sides is distribution's to multiply out; any other factor is no sum to cut.
  mlir::FailureOr<bool> groupable(const Term &comp, const Env &env, math::ExprId e);

  // Remembers what `key` was written as, a memo entry the compilation pays for (Queries::keepMemoEntry).
  void remember(ScopedTerm key, TermId written);

  Build &build_;
  std::map<ScopedTerm, TermId> done_;
  std::string unitRow_, unitCol_; // the variables of the comprehension of no axis a scale's factor is asked about in
};

} // namespace marble::normalize
