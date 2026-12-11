#pragma once

// The custom syntax the dialect's attributes, types and operations share (MarbleAttrs.cpp, MarbleTypes.cpp,
// MarbleOps.cpp): quoted formulas and lists of sizes. Internal to the dialect's library.

#include <optional>
#include <vector>

#include "mlir/IR/DialectImplementation.h"

#include "marble/math/Formula.h"

namespace marble {

// A quoted formula of `sort`, read as written into the dialect's formulas under its budget, with no domain: the reader
// of formula attributes, sizes and table entries. An index formula is a scalar one too, embedded (the embedding lemma);
// a tuple is neither. nullopt after a diagnostic naming `what`, at the offending byte where it can.
std::optional<math::ExprId> parseFormula(mlir::AsmParser &parser, math::Sort sort, llvm::StringRef what);

// ["size", ...]: a shape's sizes, each an index formula's text, read as written into the dialect's formulas; nullopt
// after a diagnostic. And printed so.
std::optional<std::vector<math::ExprId>> parseSizes(mlir::AsmParser &parser);
void printSizes(mlir::AsmPrinter &printer, mlir::MLIRContext *context, llvm::ArrayRef<math::ExprId> sizes);

} // namespace marble
