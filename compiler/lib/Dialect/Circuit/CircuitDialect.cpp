#include "marble/Dialect/Circuit/CircuitDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/DialectRegistry.h"
#include "llvm/ADT/TypeSwitch.h"

#include "marble/Dialect/Circuit/CircuitAttrs.h"
#include "marble/Dialect/Circuit/CircuitOps.h"
#include "marble/Dialect/Circuit/CircuitTypes.h"

#include "marble/Dialect/Circuit/CircuitDialect.cpp.inc"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#define GET_TYPEDEF_CLASSES
#include "marble/Dialect/Circuit/CircuitTypes.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "marble/Dialect/Circuit/CircuitAttrs.cpp.inc"
#pragma clang diagnostic pop

namespace marble {
namespace circuit {

void CircuitDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "marble/Dialect/Circuit/CircuitOps.cpp.inc"
      >();
  registerAttributes();
  registerTypes();
}

void CircuitDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "marble/Dialect/Circuit/CircuitTypes.cpp.inc"
      >();
}

void CircuitDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "marble/Dialect/Circuit/CircuitAttrs.cpp.inc"
      >();
}

std::string AngleAttr::text() const { return MarbleDialect::of(getContext()).exact().text(getId()); }

mlir::FailureOr<AngleAttr> parseAngle(mlir::AsmParser &parser, llvm::StringRef text) {
  math::ExactExprs &exact = MarbleDialect::of(parser.getContext()).exact();
  const std::expected<math::XId, math::Error> id = exact.parse(text);
  if (!id.has_value()) {
    return parser.emitError(parser.getCurrentLocation()) << "an angle's text: " << id.error().message;
  }
  if (!exact.closed(*id) || exact.is_real(*id) != math::Truth::yes) {
    return parser.emitError(parser.getCurrentLocation()) << "an angle is a real constant, not " << text;
  }
  return AngleAttr::get(parser.getContext(), *id);
}

// #circuit.angle<"2 * arccos(1/3)">: the expression's text, read through the builders.
mlir::Attribute AngleAttr::parse(mlir::AsmParser &parser, mlir::Type) {
  std::string text;
  if (mlir::failed(parser.parseLess()) || mlir::failed(parser.parseString(&text)) ||
      mlir::failed(parser.parseGreater())) {
    return {};
  }
  const std::optional<AngleAttr> angle = parseAngle(parser, text);
  return angle.has_value() ? *angle : AngleAttr();
}

void AngleAttr::print(mlir::AsmPrinter &printer) const {
  printer << '<';
  printer.printString(text());
  printer << '>';
}

} // namespace circuit

void registerCircuitDialect(mlir::DialectRegistry &registry) {
  registerMarbleDialect(registry);
  registry.insert<circuit::CircuitDialect>();
}

} // namespace marble
