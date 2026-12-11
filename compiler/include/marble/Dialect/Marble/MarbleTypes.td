#ifndef MARBLE_DIALECT_MARBLE_MARBLETYPES_TD
#define MARBLE_DIALECT_MARBLE_MARBLETYPES_TD

include "mlir/IR/AttrTypeBase.td"
include "marble/Dialect/Marble/MarbleDialect.td"

class Marble_Type<string name, string typeMnemonic> : TypeDef<Marble_Dialect, name> {
  let mnemonic = typeMnemonic;
  let hasCustomAssemblyFormat = 1;
}

// A shape: a flat list of axes, each a size, an index formula in parameters, stored as written in
// the dialect's formulas. !marble.shape<["N", "3"]> is Range N × Range 3; Unit is !marble.shape<[]>.
def Marble_ShapeType : Marble_Type<"Shape", "shape"> {
  let summary = "a flat list of axes, each a size";
  let parameters = (ins ArrayRefParameter<"::marble::math::ExprId", "the axes' sizes">:$sizes);
}

// A matrix term's type: its rows' shape and its columns'. !marble.matrix<["N"], ["N", "2"]>.
def Marble_MatrixType : Marble_Type<"Matrix", "matrix"> {
  let summary = "a matrix indexed by two shapes";
  let parameters = (ins Marble_ShapeType:$rows, Marble_ShapeType:$cols);
}

#endif  // MARBLE_DIALECT_MARBLE_MARBLETYPES_TD
