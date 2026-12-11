#pragma once

// Entry points that act on a program's result outside the strategy, walking its terms as the driver does: apply one
// rule wherever it matches, check that no rule applies (a normal form), and check that every comprehension is a piece.

#include <cstdint>
#include <string>
#include <string_view>

#include "llvm/ADT/STLFunctionalExtras.h"

#include "Queries.h"
#include "marble/Dialect/Marble/MarbleOps.h"

namespace marble::normalize {

// A short description of a term for diagnostics: its kind, and its formula where it has one.
std::string described(const Queries &queries, const Term &term);

// Imports the program's result as terms, sets up the queries over them (the inner-sum product as given) and runs `fn`
// on the queries, the root term and the return op; failure() after a diagnostic.
mlir::LogicalResult onResult(ProgramOp program, bool innerSumProduct,
                             llvm::function_ref<mlir::LogicalResult(Queries &, TermId, ReturnOp)> fn);

// Visits every term reachable from t under `env`, operands first, each term under the same families once, until a
// visit fails.
mlir::LogicalResult eachTerm(Terms &terms, TermId t, const Env &env,
                             llvm::function_ref<mlir::LogicalResult(const Term &, TermId, const Env &)> visit);

// Applies the indexed occurrence of `rule` at each term, operands first. Returns the number of applications,
// or failure() after a diagnostic. The first occurrence has index zero. Scheduling is only for normalization.
mlir::FailureOr<std::uint64_t> applyRule(ProgramOp program, std::string_view rule, std::size_t occurrence = 0);

// Checks that the result is a normal form: failure() after a diagnostic naming the first rule, in the strategy's order,
// that applies to a term the result reaches (the inner-sum product only where it is on).
mlir::LogicalResult verifyNormal(ProgramOp program, bool innerSumProduct);

// Checks that each comprehension the result reaches is one of the pieces: a diagonal, a map or its mirror, or one that
// reads its row and column only through bare axes. Each that is not gets a remark naming the side condition that kept
// index-map extraction from it (such as a part's range being unknown); one that no failed condition explains is an
// error.
mlir::LogicalResult checkPieces(ProgramOp program);

} // namespace marble::normalize
