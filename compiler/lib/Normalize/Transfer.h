#pragma once

// Moving a program's terms into the graph of Terms and back (Terms.h): they are imported from the operations the
// program's result reads and exported as operations, each term once, in the region of the innermost binder whose index
// it reads (the program's body for one that reads none) and before the binder that uses it, so that every value is
// defined before its uses.

#include <cstdint>

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "Terms.h"

namespace marble {
class ProgramOp; // MarbleOps.h
} // namespace marble

namespace marble::normalize {

// Renames each comprehension's row and column apart from every family's variable in `program`, in place, before its
// result is imported. The rules and the order read a family's index by name, and a rule can bring a comprehension
// under a family it did not stand in ((Σ_i X) @ C → Σ_i (X @ C)), where a row named i would read as the family's
// index. Every name a rule makes is fresh (Queries::fresh), so the normal form stays named apart.
mlir::LogicalResult renameApart(ProgramOp program);

// The term `value` denotes; failure() after a diagnostic on an operation normalization does not take (an adjoint or a
// transpose left: normalization runs after --marble-unfold).
mlir::FailureOr<TermId> importTerm(Terms &terms, mlir::Value value);

// How a Kronecker product is written whose factors a rule's writer kept in groups for sharing
// (Term::keepsKroneckerGroups). A normal form is written by the factors, its ⊗ flat and its sharing invisible
// (worked example AW9 (a)), so that it reads back as the same normal form; one rule's right side may be shown as its
// writer made it, each shared group one value, so that the writer's sharing can be seen.
enum class KroneckerGroups : std::uint8_t { byTheirFactors, asWritten };

// t as operations in `program`'s body (before its return) and in the regions of the binders made for it.
mlir::Value exportTerm(Terms &terms, TermId t, ProgramOp program, KroneckerGroups groups);

} // namespace marble::normalize
