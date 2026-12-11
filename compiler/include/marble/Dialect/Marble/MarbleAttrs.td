#ifndef MARBLE_DIALECT_MARBLE_MARBLEATTRS_TD
#define MARBLE_DIALECT_MARBLE_MARBLEATTRS_TD

include "mlir/IR/AttrTypeBase.td"
include "marble/Dialect/Marble/MarbleDialect.td"

// A value of marble_math held as an attribute, keyed by the value's id in the dialect's Context (values are
// hash-consed, so equal values are one attribute) and printed and parsed through its text form. `spelling` is empty
// except in the faults build with the fault attr-key on, which also keys the attribute by the text it was read from.
class Marble_ValueAttr<string name, string attrMnemonic, string kind, string summaryText>
    : AttrDef<Marble_Dialect, name> {
  let mnemonic = attrMnemonic;
  let summary = summaryText;
  let parameters = (ins "::marble::math::PolyId":$id,
                        StringRefParameter<"the text it was read from, under the fault attr-key", "\"\"">:$spelling);
  let hasCustomAssemblyFormat = 1;
  let skipDefaultBuilders = 1;
  let builders = [
    AttrBuilder<(ins "::marble::math::PolyId":$id), [{
      return $_get($_ctxt, id, ::llvm::StringRef());
    }]>
  ];
  let extraClassDeclaration = [{
    // The value's text form, as printed.
    [[nodiscard]] std::string text() const;
  }];
  let extraClassDefinition = [{
    std::string $cppClass::text() const { return textOf(*this, getId()); }
    void $cppClass::print(::mlir::AsmPrinter &printer) const {
      printer << '<';
      printer.printString(text());
      printer << '>';
    }
    ::mlir::Attribute $cppClass::parse(::mlir::AsmParser &parser, ::mlir::Type) {
      return parseAttr<$cppClass>(parser, ValueKind::}] # kind # [{);
    }
  }];
}

// A formula of the program, stored as written in the dialect's formulas: an index formula says where, a
// scalar formula what. Read with no domain, keyed by its tree, so one formula text is one
// attribute; printed in the program syntax (Formula.h's text form).
class Marble_FormulaAttr<string name, string attrMnemonic, string sortName, string summaryText>
    : AttrDef<Marble_Dialect, name> {
  let mnemonic = attrMnemonic;
  let summary = summaryText;
  let parameters = (ins "::marble::math::ExprId":$id);
  let hasCustomAssemblyFormat = 1;
  let extraClassDeclaration = [{
    [[nodiscard]] std::string text() const;
  }];
  let extraClassDefinition = [{
    std::string $cppClass::text() const { return formulaText(*this, getId()); }
    void $cppClass::print(::mlir::AsmPrinter &printer) const {
      printer << '<';
      printer.printString(text());
      printer << '>';
    }
    ::mlir::Attribute $cppClass::parse(::mlir::AsmParser &parser, ::mlir::Type) {
      return parseFormulaAttr<$cppClass>(parser, ::marble::math::Sort::}] # sortName # [{);
    }
  }];
}

def Marble_IndexAttr : Marble_FormulaAttr<"Index", "index", "index", "an index formula">;
def Marble_ScalarAttr : Marble_FormulaAttr<"Scalar", "scalar", "scalar", "a scalar formula">;

def Marble_IntAttr : Marble_ValueAttr<"Int", "int", "integer", "an integer of marble_math">;
def Marble_RatAttr : Marble_ValueAttr<"Rat", "rat", "rational", "a rational of marble_math">;
def Marble_PolyAttr : Marble_ValueAttr<"Poly", "poly", "polynomial", "a polynomial of marble_math">;

#endif  // MARBLE_DIALECT_MARBLE_MARBLEATTRS_TD
