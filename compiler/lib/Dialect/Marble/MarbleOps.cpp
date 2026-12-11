#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/CheckForCompilationStop.h"

#include "mlir/IR/Builders.h"

#include "MarbleSyntax.h"

namespace marble {
namespace {

mlir::ParseResult parseCheckParseStop(mlir::OpAsmParser &parser, mlir::MLIRContext *context) {
  const math::CompilationStop *stop = math::compilation_stop_of_this_thread();
  if (stop == nullptr || !stop->requested()) {
    return mlir::success();
  }
  const math::Context &account = MarbleDialect::of(context).math();
  if (const auto checked = math::check_for_compilation_stop(account); !checked) {
    return reportInternalError(parser.getEncodedSourceLoc(parser.getNameLoc()), "reading the operation",
                               checked.error());
  }
  return mlir::success();
}

void printCheckParseStop(mlir::OpAsmPrinter &, mlir::Operation *, mlir::MLIRContext *) {}

} // namespace
} // namespace marble

// Two warnings fire in mlir-tblgen's operation definitions, disabled for this include alone: -Wshadow
// (setPropertiesFromAttr declares `auto attr` inside a function whose parameter is `attr`) and -Wunused-parameter
// (builders and property helpers that ignore `odsBuilder` or `ctx`).
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wunused-parameter"
#define GET_OP_CLASSES
#include "marble/Dialect/Marble/MarbleOps.cpp.inc"
#pragma clang diagnostic pop

namespace marble {
namespace {

// A binder's text, as the format `$var : $shape $body attr-dict : type($result)` writes it. MLIR's parser resolves a
// forward reference made before a region that is not isolated to a definition inside it (only the verifier later
// rejects the dominance), so a failure after the body, such as `marble.yield %7` before a sum whose body defines %7
// followed by a malformed type, would destroy the body with that use alive: an assertion in Operation::~Operation
// with assertions on, a dangling use without. So once the body exists, any failure first drops the uses of every
// definition in it.
template <class Op> mlir::ParseResult parseBinder(mlir::OpAsmParser &parser, mlir::OperationState &result) {
  MARBLE_CHECK_OK(parseCheckParseStop(parser, parser.getContext()));
  mlir::StringAttr var;
  mlir::TypeAttr shape;
  const mlir::Type none = parser.getBuilder().getType<mlir::NoneType>();
  if (parser.parseCustomAttributeWithFallback(var, none) || parser.parseColon() ||
      parser.parseCustomAttributeWithFallback(shape, none)) {
    return mlir::failure();
  }
  auto &properties = result.getOrAddProperties<typename Op::Properties>();
  properties.var = var;
  properties.shape = shape;
  auto body = std::make_unique<mlir::Region>();
  const auto fail = [&] {
    body->walk([](mlir::Operation *op) { op->dropAllUses(); });
    return mlir::failure();
  };
  if (parser.parseRegion(*body)) {
    return fail();
  }
  if (body->empty()) {
    body->emplaceBlock();
  }
  const llvm::SMLoc loc = parser.getCurrentLocation();
  if (parser.parseOptionalAttrDict(result.attributes) ||
      mlir::failed(Op::verifyInherentAttrs(result.name, result.attributes, [&] {
        return parser.emitError(loc) << "'" << result.name.getStringRef() << "' op ";
      }))) {
    return fail();
  }
  MatrixType type;
  if (parser.parseColon() || parser.parseCustomTypeWithFallback(type)) {
    return fail();
  }
  result.addRegion(std::move(body));
  result.addTypes(type);
  return mlir::success();
}

template <class Op> void printBinder(Op op, mlir::OpAsmPrinter &printer) {
  printer << ' ';
  printer.printAttributeWithoutType(op.getVarAttr());
  printer << " : ";
  printer.printAttributeWithoutType(op.getShapeAttr());
  printer << ' ';
  printer.printRegion(op.getBody());
  printer.printOptionalAttrDict(op->getAttrs(), {"var", "shape"});
  printer << " : ";
  printer.printStrippedAttrOrType(op.getResult().getType());
}

} // namespace

mlir::ParseResult SumOp::parse(mlir::OpAsmParser &parser, mlir::OperationState &result) {
  return parseBinder<SumOp>(parser, result);
}
void SumOp::print(mlir::OpAsmPrinter &printer) { printBinder(*this, printer); }
mlir::ParseResult DsumOp::parse(mlir::OpAsmParser &parser, mlir::OperationState &result) {
  return parseBinder<DsumOp>(parser, result);
}
void DsumOp::print(mlir::OpAsmPrinter &printer) { printBinder(*this, printer); }

// marble.table @vel : index ["3"] = ["1", "-1", "0"], or @w : scalar ["3"] = ["0.5", "1", "im"]: the sort, the
// shape's sizes, and the entries, each a formula's text of the table's sort.
mlir::ParseResult TableOp::parse(mlir::OpAsmParser &parser, mlir::OperationState &result) {
  MARBLE_CHECK_OK(parseCheckParseStop(parser, parser.getContext()));
  mlir::StringAttr name;
  if (mlir::failed(parser.parseSymbolName(name, getSymNameAttrName(result.name), result.attributes)) ||
      mlir::failed(parser.parseColon())) {
    return mlir::failure();
  }
  llvm::StringRef sort;
  const llvm::SMLoc at = parser.getCurrentLocation();
  MARBLE_CHECK_OK(parser.parseKeyword(&sort));
  if (sort != "index" && sort != "scalar") {
    return parser.emitError(at) << "a table is index or scalar, not " << sort;
  }
  if (sort == "scalar") {
    result.addAttribute(getScalarAttrName(result.name), parser.getBuilder().getUnitAttr());
  }
  const std::optional<std::vector<math::ExprId>> sizes = parseSizes(parser);
  if (!sizes.has_value()) {
    return mlir::failure();
  }
  result.addAttribute(getShapeAttrName(result.name), mlir::TypeAttr::get(ShapeType::get(parser.getContext(), *sizes)));
  llvm::SmallVector<mlir::Attribute> entries;
  if (mlir::succeeded(parser.parseOptionalEqual())) {
    const auto one = [&]() -> mlir::ParseResult {
      const std::optional<math::ExprId> e =
          parseFormula(parser, sort == "index" ? math::Sort::index : math::Sort::scalar, "a table's entry");
      if (!e.has_value()) {
        return mlir::failure();
      }
      if (sort == "index") {
        entries.push_back(IndexAttr::get(parser.getContext(), *e));
      } else {
        entries.push_back(ScalarAttr::get(parser.getContext(), *e));
      }
      return mlir::success();
    };
    MARBLE_CHECK_OK(parser.parseCommaSeparatedList(mlir::AsmParser::Delimiter::Square, one));
  }
  result.addAttribute(getEntriesAttrName(result.name), parser.getBuilder().getArrayAttr(entries));
  return parser.parseOptionalAttrDict(result.attributes);
}

void TableOp::print(mlir::OpAsmPrinter &printer) {
  printer << ' ';
  printer.printSymbolName(getSymName());
  printer << " : " << (getScalar() ? "scalar" : "index") << ' ';
  printSizes(printer, getContext(), getShape().getSizes());
  if (!getEntries().empty()) {
    printer << " = [";
    llvm::interleaveComma(getEntries(), printer, [&](mlir::Attribute entry) {
      printer.printString(mlir::isa<IndexAttr>(entry) ? mlir::cast<IndexAttr>(entry).text()
                                                      : mlir::cast<ScalarAttr>(entry).text());
    });
    printer << ']';
  }
  printer.printOptionalAttrDict((*this)->getAttrs(),
                                {getSymNameAttrName(), getScalarAttrName(), getShapeAttrName(), getEntriesAttrName()});
}

mlir::LogicalResult SmokeOp::verify() {
  if (getCountAttr().getInt() < 0) {
    return emitOpError("count must be nonnegative, got ") << getCountAttr().getInt();
  }
  return mlir::success();
}

} // namespace marble
