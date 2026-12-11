#pragma once

// What the passes do to one program, for the entry points (Entry.h) as for the passes: the domain cut (--marble-cut,
// Cut.cpp), the rules' names and one rule applied (--marble-apply-rule, Normalize.cpp).

#include <cstdint>
#include <expected>
#include <string>
#include <utility>
#include <vector>

#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Integer.h"

namespace marble {

// The program's domain with each target's least size as its parameter's minimum; the message where a target names no
// parameter of the program or is refused by the domain.
std::expected<void, std::string> cutDomain(ProgramOp program,
                                           llvm::ArrayRef<std::pair<std::string, math::Integer>> targets);

// The normalization rules' names, in the table's order (lib/Normalize/Rule.h).
std::vector<std::string> normalizationRules();
// `rule` once at each term `program`'s result reaches, add, matmul and kron flattened after; how many terms it
// rewrote. failure() after a diagnostic. `occurrence` is the zero-based index of the match at each term.
mlir::FailureOr<std::uint64_t> applyRule(ProgramOp program, llvm::StringRef rule, std::size_t occurrence = 0);

} // namespace marble
