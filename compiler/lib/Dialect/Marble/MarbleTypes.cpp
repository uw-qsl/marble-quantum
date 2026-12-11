// The types !marble.shape and !marble.matrix. A shape is a list of sizes, index formulas stored as written and
// printed as their text in quotes: !marble.shape<["N", "2 ^ n"]>, !marble.matrix<["N"], ["N", "3"]>.

#include "marble/Dialect/Marble/MarbleTypes.h"

#include <string>

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "MarbleSyntax.h"

namespace marble {

std::optional<std::vector<math::ExprId>> parseSizes(mlir::AsmParser &parser) {
  std::vector<math::ExprId> sizes;
  const auto one = [&]() -> mlir::ParseResult {
    const std::optional<math::ExprId> size = parseFormula(parser, math::Sort::index, "a size");
    if (!size.has_value()) {
      return mlir::failure();
    }
    sizes.push_back(*size);
    return mlir::success();
  };
  if (mlir::failed(parser.parseCommaSeparatedList(mlir::AsmParser::Delimiter::Square, one))) {
    return std::nullopt;
  }
  return sizes;
}

void printSizes(mlir::AsmPrinter &printer, mlir::MLIRContext *context, llvm::ArrayRef<math::ExprId> sizes) {
  const MarbleDialect &dialect = MarbleDialect::of(context);
  printer << '[';
  llvm::interleaveComma(sizes, printer, [&](math::ExprId size) {
    printer.printString(dialect.text(size)); // past the text budget, a marker no reader accepts
  });
  printer << ']';
}

mlir::Type ShapeType::parse(mlir::AsmParser &parser) {
  if (mlir::failed(parser.parseLess())) {
    return {};
  }
  const std::optional<std::vector<math::ExprId>> sizes = parseSizes(parser);
  if (!sizes.has_value() || mlir::failed(parser.parseGreater())) {
    return {};
  }
  return ShapeType::get(parser.getContext(), *sizes);
}

void ShapeType::print(mlir::AsmPrinter &printer) const {
  printer << '<';
  printSizes(printer, getContext(), getSizes());
  printer << '>';
}

mlir::Type MatrixType::parse(mlir::AsmParser &parser) {
  if (mlir::failed(parser.parseLess())) {
    return {};
  }
  const std::optional<std::vector<math::ExprId>> rows = parseSizes(parser);
  if (!rows.has_value() || mlir::failed(parser.parseComma())) {
    return {};
  }
  const std::optional<std::vector<math::ExprId>> cols = parseSizes(parser);
  if (!cols.has_value() || mlir::failed(parser.parseGreater())) {
    return {};
  }
  return MatrixType::get(parser.getContext(), ShapeType::get(parser.getContext(), *rows),
                         ShapeType::get(parser.getContext(), *cols));
}

void MatrixType::print(mlir::AsmPrinter &printer) const {
  printer << '<';
  printSizes(printer, getContext(), getRows().getSizes());
  printer << ", ";
  printSizes(printer, getContext(), getCols().getSizes());
  printer << '>';
}

} // namespace marble

#define GET_TYPEDEF_CLASSES
#include "marble/Dialect/Marble/MarbleTypes.cpp.inc"

namespace marble {

void MarbleDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "marble/Dialect/Marble/MarbleTypes.cpp.inc"
      >();
}

} // namespace marble
