#pragma once

// A sum node's summands with its nested sums flattened, read through the e-graph (Select's block terms read a block
// matrix's sum this way). A sum DAG whose sums share children, X = Y + Y with Y = Z + Z and so on, has 2^depth summands
// as a list, so each distinct summand is given once with its multiplicity, the number of paths to it, and each class
// is read once. Linear in the classes and nodes reached.

#include <cstdint>
#include <optional>
#include <vector>

#include "llvm/ADT/STLFunctionalExtras.h"

#include "Saturate/EGraph.h"
#include "marble/math/Integer.h"

namespace marble::saturate {

// A summand `copies` times: copies·k; `term`, the operand it was first met as (a term of k's class).
struct Summand {
  ClassId k;
  math::Integer copies;
  normalize::TermId term;
};

// What a class is to the reading: one summand as it stands, or a sum to read through its + nodes.
enum class ReadAs : std::uint8_t { whole, open };

struct Flattened {
  std::vector<Summand> summands; // each class once, in the order first met depth first
  bool decomposed = true;        // false where a summand of e is c itself (a cycle at the top)
  bool cyclic = false;           // a + node passed over for a cycle, at the top or below
};

// The summands of node e of class c. A class is read through its first + node none of whose children is on the way
// down (a cycle); a class with no such node, or read `whole`, is one summand. `read` is called once per class met; its
// nullopt stops the reading (after a diagnostic), and this function then returns nullopt too. A reader can
// supply a predicate that admits only sum members it can use.
std::optional<Flattened> flattenSum(const EGraph &graph, ClassId c, const ENode &e,
                                    llvm::function_ref<std::optional<ReadAs>(ClassId)> read,
                                    llvm::function_ref<std::optional<bool>(const ENode &)> mayOpen = {});

} // namespace marble::saturate
