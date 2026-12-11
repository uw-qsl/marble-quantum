// The attributes #marble.index and #marble.scalar (formulas stored as written) and #marble.int, #marble.rat and
// #marble.poly. Each prints and parses through its text form, and every rejection by a reader is a diagnostic at the
// attribute's location.

#include "marble/Dialect/Marble/MarbleAttrs.h"

#include <format>
#include <string_view>

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "MarbleSyntax.h"
#include "marble/math/Faults.h"

namespace marble {
namespace {

enum class ValueKind : std::uint8_t { integer, rational, polynomial };

std::string_view mnemonic(ValueKind kind) {
  switch (kind) {
  case ValueKind::integer:
    return "#marble.int";
  case ValueKind::rational:
    return "#marble.rat";
  case ValueKind::polynomial:
    return "#marble.poly";
  }
  return "#marble"; // a value that is no enumerator
}

// The location of byte `offset` of the string whose opening quote is at `quote`, when the string has no escapes,
// so its text is the source between the quotes; otherwise the quote's location.
llvm::SMLoc inside(llvm::SMLoc quote, std::string_view text, std::optional<std::uint32_t> offset) {
  if (!offset.has_value() || std::string_view(quote.getPointer() + 1, text.size()) != text) {
    return quote;
  }
  return llvm::SMLoc::getFromPointer(quote.getPointer() + 1 + *offset);
}

// <"text">: the value of the text, read on the dialect's domain, of the given kind; nullopt after a diagnostic.
std::optional<math::PolyId> parseValue(mlir::AsmParser &parser, ValueKind kind, std::string *spelling) {
  MarbleDialect *dialect = &MarbleDialect::of(parser.getContext());
  if (parser.getContext()->isMultithreadingEnabled()) {
    parser.emitError(parser.getCurrentLocation())
        << mnemonic(kind) << ": marble_math's Context is single-threaded; disable MLIR's multithreading";
    return std::nullopt;
  }
  if (mlir::failed(parser.parseLess())) {
    return std::nullopt;
  }
  const llvm::SMLoc quote = parser.getCurrentLocation();
  if (mlir::failed(parser.parseString(spelling)) || mlir::failed(parser.parseGreater())) {
    return std::nullopt;
  }
  const std::expected<math::PolyId, math::Error> value = dialect->read(*spelling);
  if (!value.has_value()) {
    parser.emitError(inside(quote, *spelling, value.error().offset)) << mnemonic(kind) << ": " << value.error().message;
    return std::nullopt;
  }
  const std::optional<math::Rational> constant = dialect->math().constant_value(*value);
  const bool fits = kind == ValueKind::polynomial ||
                    (constant.has_value() && (kind == ValueKind::rational || constant->is_integer()));
  if (!fits) {
    parser.emitError(quote) << mnemonic(kind) << " needs "
                            << (kind == ValueKind::integer ? "an integer" : "a rational number") << ", not "
                            << dialect->math().text(*value);
    return std::nullopt;
  }
  return *value;
}

template <class Attr> mlir::Attribute parseAttr(mlir::AsmParser &parser, ValueKind kind) {
  std::string spelling;
  const std::optional<math::PolyId> id = parseValue(parser, kind, &spelling);
  if (!id.has_value()) {
    return {};
  }
#if MARBLE_FAULTS
  if (math::fault_on(math::Fault::attr_key)) {
    return Attr::Base::get(parser.getContext(), *id, llvm::StringRef(spelling));
  }
#endif
  return Attr::get(parser.getContext(), *id);
}

std::string textOf(mlir::Attribute attr, math::PolyId id) {
  MarbleDialect &dialect = MarbleDialect::of(attr.getContext());
  return dialect.math().text(id);
}

// <"text">: a formula attribute of `sort`; null after a diagnostic.
template <class Attr> mlir::Attribute parseFormulaAttr(mlir::AsmParser &parser, math::Sort sort) {
  if (mlir::failed(parser.parseLess())) {
    return {};
  }
  const std::optional<math::ExprId> e =
      parseFormula(parser, sort, sort == math::Sort::index ? "#marble.index" : "#marble.scalar");
  if (!e.has_value() || mlir::failed(parser.parseGreater())) {
    return {};
  }
  return Attr::get(parser.getContext(), *e);
}

// The formula's text, or past the dialect's text budget the marker that no reader takes: the attribute
// printer cannot fail. The entry points refuse such a formula before printing, at its operation (Entry.cpp).
std::string formulaText(mlir::Attribute attr, math::ExprId e) { return MarbleDialect::of(attr.getContext()).text(e); }

} // namespace

std::optional<math::ExprId> parseFormula(mlir::AsmParser &parser, math::Sort sort, llvm::StringRef what) {
  MarbleDialect &dialect = MarbleDialect::of(parser.getContext());
  const llvm::SMLoc quote = parser.getCurrentLocation();
  std::string text;
  if (mlir::failed(parser.parseString(&text))) {
    return std::nullopt;
  }
  const std::expected<math::ExprId, math::Error> e = math::parse_formula(dialect.formulas(), text, dialect.getBudget());
  if (!e.has_value()) {
    parser.emitError(inside(quote, text, e.error().offset)) << what << ": " << e.error().message;
    return std::nullopt;
  }
  const math::Sort read = math::sort(dialect.formulas(), *e);
  if (sort == math::Sort::index ? read != math::Sort::index : read == math::Sort::tuple) {
    parser.emitError(quote) << what << ": " << text << " is not "
                            << (sort == math::Sort::index ? "an index" : "a scalar") << " formula";
    return std::nullopt;
  }
  return *e;
}

} // namespace marble

#define GET_ATTRDEF_CLASSES
#include "marble/Dialect/Marble/MarbleAttrs.cpp.inc"

namespace marble {

void MarbleDialect::registerAttributes() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "marble/Dialect/Marble/MarbleAttrs.cpp.inc"
      >();
}

} // namespace marble
