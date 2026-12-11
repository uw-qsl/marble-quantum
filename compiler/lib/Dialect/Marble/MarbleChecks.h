#pragma once

// The checks the verifiers share (MarbleVerify.cpp): what a formula may read, names and table entries
// (MarbleChecks.cpp), and sizes and shapes compared on the program's domain (MarbleShapes.cpp). Each emits its
// diagnostic at the operation it is given; each that reads the program's domain is given its Context, which the
// program's own walk over its terms holds (ProgramOp::verifyRegions), so that no term walks up to its program.

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/StringMap.h"

#include "marble/Dialect/Marble/MarbleOps.h"

namespace marble::detail {

// What a formula reads: its free variables, with their paths, its parameters, and the consts and tables it names.
// Reading it visits each of its nodes once, each a visit of verification (MarbleDialect::verificationVisits).
struct Reads {
  struct Variable {
    std::string name;
    std::vector<std::uint32_t> path;
  };
  struct Name {
    std::string name;
    math::FormulaOp op; // constant, lookup or scalar_lookup
    std::size_t arity = 0;
  };
  std::vector<Variable> variables;
  std::vector<std::string> params;
  std::vector<Name> names;
};
Reads readsOf(MarbleDialect &dialect, math::ExprId root);

// The Context of `program`'s domain; null after a diagnostic at `op`.
math::Context *contextOf(mlir::Operation *op, ProgramOp program);

// Each parameter in `params` is one the program's domain, `ctx`'s, names (the front end names every parameter, 0 the
// least).
mlir::LogicalResult checkParams(mlir::Operation *op, const math::Context &ctx, const std::vector<std::string> &params,
                                std::string_view what);

// The variables a formula may read: each name a comprehension or a binder around it binds, with the axes of the shape
// it ranges over. No binder binds a name another around it binds (the verifiers refuse it), so a name has one.
using Bound = llvm::StringMap<std::size_t>;

// `e`, a formula of `op` named `what`: every free variable bound in `bound`, named with no path over one axis and by
// one component over several; every parameter one of `ctx`'s domain.
mlir::LogicalResult checkFormula(mlir::Operation *op, const math::Context &ctx, math::ExprId e, const Bound &bound,
                                 std::string_view what);

// Every @name `e` reads, a const or a table of its sort and arity declared in `program`, `op`'s: the collection builds
// the program's table of symbols once (a lookup in the program itself walks its body).
mlir::LogicalResult checkNames(mlir::Operation *op, ProgramOp program, math::ExprId e,
                               mlir::SymbolTableCollection &symbols, std::string_view what);

// An index or a scalar formula attribute's formula (a table's entry).
math::ExprId formulaOf(mlir::Attribute attr);

// A binder's, a const's or a table's name: an identifier.
mlir::LogicalResult checkName(mlir::Operation *op, llvm::StringRef name, std::string_view what);

// Sizes read only the program's parameters (m ::= n | p | m + m | m · m | c ^ m), `ctx`'s domain's.
mlir::LogicalResult checkSizes(mlir::Operation *op, const math::Context &ctx, ShapeType shape);
mlir::LogicalResult checkSizes(mlir::Operation *op, const math::Context &ctx, MatrixType type);

// Where sizes are introduced (a comprehension's type, a binder's shape, a table's): each also not below 1 everywhere
// on the domain. The domain is the box of the parameters' minima, which holds the program's, so a size below 1 at
// some points of the box may be at least 1 on the program's domain.
mlir::LogicalResult checkIntroducedSizes(mlir::Operation *op, math::Context &ctx, ShapeType shape);

// A table's entries: as many as its indices, each of its sort and reading no variable and no table; a const only in a
// scalar table.
mlir::LogicalResult checkEntries(TableOp table, math::Context &ctx);

// Whether two shapes are one: their sizes equal formulas on the program's domain. nullopt after a diagnostic, when a
// budget refuses the comparison.
std::optional<bool> sameShape(mlir::Operation *op, math::Context &ctx, ShapeType a, ShapeType b);
std::optional<bool> sameType(mlir::Operation *op, math::Context &ctx, MatrixType a, MatrixType b);

ShapeType concatenated(mlir::MLIRContext *context, llvm::ArrayRef<ShapeType> shapes);

// Every term of `program`'s body checked against the program around it (MarbleTerms.cpp): its sizes and types on the
// domain, the variables its formulas read and the names its binders take against the binders around it, and the
// consts and tables it names; in one walk that keeps the binders open, run when the program is verified on leaving it.
mlir::LogicalResult checkTerms(ProgramOp program);

} // namespace marble::detail
