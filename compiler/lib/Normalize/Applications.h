#pragma once

// Every rule application at a term: the fork check takes each one besides the strategy's and compares the normal
// forms, and the random strategies choose among them. An application is a rule, one of its redexes, and where it
// applies: at the term, or at the comprehension a family stands directly over, which the strategy reads with it.

#include <string>
#include <vector>

#include "Rule.h"
#include "Written.h"

namespace marble::normalize {

struct Application {
  const Rule *rule = nullptr;
  Redex redex;
  bool body = false; // at the family's comprehension, under the family
};

// The applications at t under `env` whose side conditions hold, in the strategy's order (Driver::order): at a
// comprehension, its rules; at a family directly over one, the comprehension's rules at the family, then at the
// comprehension, then the matrix rules at the family; at any other term, the matrix rules. Each rule at each of its
// redexes; the inner-sum product only where it is on. A matrix rule reads an operand only once it is normal
// (Operands::readOnceNormal): where it must read one that is not, it does not apply yet; one that only carries an
// operand applies with the operand as it stands.
mlir::FailureOr<std::vector<Application>> applications(Queries &queries, TermId t, const Env &env);

// Whether no rule applies to t, nor to any term under it, under the families `env`: what a matrix rule needs of an
// operand it reads (readOperand). Memoized in the queries (Queries::knownIrreducible), where the driver also records
// its normal forms.
mlir::FailureOr<bool> irreducible(Queries &queries, TermId t, const Env &env);

// t with `a` made: its right side, written as it reads; for an application at the body, the family over it. nullopt
// where its right side must read an operand not yet normal: it does not apply yet.
mlir::FailureOr<std::optional<TermId>> applied(Build &build, Writer &writer, const Application &a, TermId t,
                                               const Env &env);

// "the rule `name` at its positions 0, 2", and "in the family's comprehension" for one at the body.
mlir::FailureOr<std::string> described(Queries &queries, const Application &a, TermId term, const Env &env);

} // namespace marble::normalize
