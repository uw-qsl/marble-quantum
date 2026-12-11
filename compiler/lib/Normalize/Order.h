#pragma once

// The termination order: one well-founded order on terms, closed under contexts, meant to decrease at every rule
// application, so that normalization terminates (every reduction rule decreases a measure of program size).
// It is a development advisory, kept by hand and wrong for some terms (tests/ledger/termination_order_misses.tsv):
//   - checked only in the builds with assertions (every preset but release), and there only on the program's own
//     reduction: the --marble-normalize pass, and saturate::seed until the exploration rules run
//     (Driver::stopCheckingTerminationOrder);
//   - never read at run time: a build without assertions never computes it, the check is its only reader in the
//     others, and no result depends on it (no normal form, circuit, α, frontier or rule count; only a report's work
//     counters, steps and held, can move by the check's own side effects in a build with assertions);
//   - a rule application that does not lower it is counted (the pass's statistic order-misses, a line of the trace),
//     and an internal error only under --marble-normalize's enforce-termination-order, which our tests ask for.
// What stops a loop in every build is two guards: a rule's right side that leads back to its left side
// (Driver::normal) and the budget of normalized terms (Driver::checked).
// A term's value [t] under the families E around it is an ordinal below ε0 (Ordinal.h), and t ≻ u where [t] > [u]:
//   [A₁ + ⋯ + A_n] = Σ[A_i] + 2(n − 1);  [A₁ @ ⋯ @ A_n] = Π[A_i];  [A₁ ⊗ ⋯ ⊗ A_n] = Π([A_i] + 1) − 1;
//   [s·A] = [A] + 1;  [Σx. A] = [A]² + 2[A];  [⊕x. A] = ω^[A];
//   [c] = 3 for a comprehension settled in E, which no rule rewrites where it stands or where a family's rules can
//   bring it, and ω^(ω^α) for any other, α its measure (Measure.h) read as ω⁹·m₁ + ⋯ + m₁₀.
// Each operation is strictly monotone in each operand at values of 3 or more, and a comprehension's value depends only
// on it and the families around it, so a rule that decreases its redex decreases every term holding it.

#include <map>
#include <optional>
#include <string>
#include <tuple>

#include "Build.h"
#include "Ordinal.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {

class Order {
public:
  explicit Order(Queries &queries) : queries_(queries) {}

  // Whether [right] < [left] under `env`, so that the step from left to right decreases the order; nullopt where the
  // comparison ran past the dev checks' allowance, which makes it inconclusive rather than a failure.
  mlir::FailureOr<std::optional<bool>> decreases(TermId left, TermId right, const Env &env);
  // [t] under `env`.
  mlir::FailureOr<Ordinal> value(TermId t, const Env &env);
  // Whether comp is settled under `env`: no rule rewrites it where it stands or where a family's rules can bring it.
  mlir::FailureOr<bool> settled(TermId comp, const Env &env);
  // The work spent so far: every comparison's steps (terms read, monomials reduced, one step per limb of a number
  // built), plus the nodes visited while building values to check a subtraction's precondition.
  [[nodiscard]] std::uint64_t steps() const { return steps_ + pool_.stats().finiteVisits; }
  // A value as text, cut off after `nodes` terms, for the trace and the error of a failed decrease.
  std::string text(const Ordinal &value, std::uint64_t nodes) { return pool_.text(value, nodes); }

private:
  Traversal<mlir::FailureOr<Ordinal>> readValue(TermId t, const Env &env);
  mlir::FailureOr<Ordinal> weight(TermId comp, const Env &env);
  // Memoized by the term under the families it names, plus the number of ⊕s around it: each ⊕ merges it either way.
  using Key = std::pair<ScopedTerm, std::uint64_t>;
  [[nodiscard]] Key key(TermId t, const Env &env) const;

  Queries &queries_;
  Ordinals pool_;           // the values' nodes, shared between values
  std::uint64_t steps_ = 0; // the work of the comparisons so far (Ordinals::Compared::steps)
  std::map<Key, Ordinal> values_;
  std::map<Key, bool> settled_;
};

} // namespace marble::normalize
