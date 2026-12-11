#pragma once

// The census of the sides normalization drops, read by tools/overlap_census.py. Normalization is confluent because
// its priorities are side conditions: a rule that would apply waits while an earlier one does, so the other order of
// a pair is never taken. This lists, at one term, what there is to take besides the strategy's choice, so that the
// corpora can be scanned for where each dropped side occurs.

#include <string>
#include <vector>

#include "Applications.h"

namespace marble::normalize {

// One line for each rule whose left side matches t but whose side condition does not hold ("wait: RULE | why | t"; why
// names the priority that holds it back, from RuleList.h's predicates), and for each application beside the first
// ("overlap: FIRST | the rule ... | t"). `all` is applications(t).
mlir::FailureOr<std::vector<std::string>> census(Queries &queries, TermId t, const Env &env,
                                                 const std::vector<Application> &all);

} // namespace marble::normalize
