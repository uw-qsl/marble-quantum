#ifndef MARBLE_DIALECT_MARBLE_MARBLEOPS_TD
#define MARBLE_DIALECT_MARBLE_MARBLEOPS_TD

include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "marble/Dialect/Marble/MarbleDialect.td"
include "marble/Dialect/Marble/MarbleAttrs.td"
include "marble/Dialect/Marble/MarbleTypes.td"

// The entry point pays for the source before parsing it. The empty literal suppresses the space before the
// checkpoint's empty printer, leaving the operation's printed assembly unchanged.
class CheckedAssembly<string format> {
  string value = "`` custom<CheckParseStop>(\"$_ctxt\") " # format;
}

def Marble_SmokeOp : Marble_Op<"smoke"> {
  let summary = "a placeholder operation that proves the dialect's setup";
  let arguments = (ins I64Attr:$count);
  let assemblyFormat = CheckedAssembly<"$count attr-dict">.value;
  let hasVerifier = 1;
}

// ---- The program: its domain, its consts and tables, and its result term.

def Marble_ProgramOp : Marble_Op<"program", [SymbolTable, IsolatedFromAbove, SingleBlock, NoRegionArguments,
                                             HasParent<"::mlir::ModuleOp">]> {
  let summary = "a program: its parameters' minima, its consts and tables, and the term it denotes";
  let description = [{
    The domain is the parameters' minima ("N >= 1, n >= 2"), read when a question needs it, never by the parser. The
    body holds the consts and tables, then the terms, and ends with marble.return of the result.
  }];
  let arguments = (ins StrAttr:$domain);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = CheckedAssembly<"$domain attr-dict-with-keyword $body">.value;
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def Marble_ConstOp : Marble_Op<"const", [Symbol, HasParent<"ProgramOp">]> {
  let summary = "a const of the program, a scalar named @a in formulas";
  let arguments = (ins SymbolNameAttr:$sym_name);
  let assemblyFormat = CheckedAssembly<"$sym_name attr-dict">.value;
  let hasVerifier = 1;
}

def Marble_TableOp : Marble_Op<"table", [Symbol, HasParent<"ProgramOp">,
                                         DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "a table of the program: @t[...] for an index table, @u{...} for a scalar one";
  let description = [{
    A table lists its entries in the order of its indices: index formulas in parameters for an index table,
    scalar formulas (literals) for a scalar one.
  }];
  let arguments = (ins SymbolNameAttr:$sym_name, UnitAttr:$scalar, TypeAttrOf<Marble_ShapeType>:$shape,
                       TypedArrayAttrBase<AnyAttrOf<[Marble_IndexAttr, Marble_ScalarAttr]>, "formulas">:$entries);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def Marble_ReturnOp : Marble_Op<"return", [Terminator, HasParent<"ProgramOp">]> {
  let summary = "the program's result term";
  let arguments = (ins Marble_MatrixType:$value);
  let assemblyFormat = CheckedAssembly<"$value attr-dict `:` type($value)">.value;
}

// ---- Matrix terms: pure, one result each.

class Marble_TermOp<string mnemonic, list<Trait> traits = []> : Marble_Op<mnemonic, !listconcat(traits, [Pure])> {
  let results = (outs Marble_MatrixType:$result);
}

def Marble_CompOp : Marble_TermOp<"comp"> {
  let summary = "a comprehension ⟦ s | x : σ, y : τ ⟧, one scalar formula for every entry";
  let description = [{
    $row ranges over the result's row shape and $col over its column shape; the body reads them as $row and $col, or
    by component ($x.1) over a shape of several axes.
  }];
  let arguments = (ins StrAttr:$row, StrAttr:$col, Marble_ScalarAttr:$body);
  let assemblyFormat = CheckedAssembly<"$row `,` $col ` ` `(` $body `)` attr-dict `:` type($result)">.value;
  let hasVerifier = 1;
}

class Marble_VariadicOp<string mnemonic> : Marble_TermOp<mnemonic> {
  let arguments = (ins Variadic<Marble_MatrixType>:$operands);
  let assemblyFormat = CheckedAssembly<"$operands attr-dict `:` functional-type($operands, $result)">.value;
  let hasVerifier = 1;
}

def Marble_AddOp : Marble_VariadicOp<"add"> { let summary = "M + M + ..., flattened"; }
def Marble_MatmulOp : Marble_VariadicOp<"matmul"> { let summary = "M @ M @ ..., flattened"; }
def Marble_KronOp : Marble_VariadicOp<"kron"> { let summary = "M ⊗ M ⊗ ..., flattened"; }

class Marble_BinderOp<string mnemonic> : Marble_TermOp<mnemonic, [SingleBlock, NoRegionArguments]> {
  let arguments = (ins StrAttr:$var, TypeAttrOf<Marble_ShapeType>:$shape);
  let regions = (region SizedRegion<1>:$body);
  // "$var `:` $shape $body attr-dict `:` type($result)", by hand (MarbleOps.cpp): a failure after the body drops the
  // uses of its definitions, which MLIR's parser may have given to a forward reference outside it
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasRegionVerifier = 1;  // its body holds only marble operations; its type, its body's, the program checks
}

def Marble_SumOp : Marble_BinderOp<"sum"> { let summary = "Σ x : σ. M"; }
def Marble_DsumOp : Marble_BinderOp<"dsum"> {
  let summary = "⊕ t : σ. M, a defined form kept by name";
}

def Marble_YieldOp : Marble_Op<"yield", [Terminator, ParentOneOf<["SumOp", "DsumOp"]>]> {
  let summary = "the body's term of a sum or a dsum";
  let arguments = (ins Marble_MatrixType:$value);
  let assemblyFormat = CheckedAssembly<"$value attr-dict `:` type($value)">.value;
}

def Marble_ScaleOp : Marble_TermOp<"scale", [AllTypesMatch<["operand", "result"]>]> {
  let summary = "s · M, a defined form kept by name";
  let arguments = (ins Marble_ScalarAttr:$factor, Marble_MatrixType:$operand);
  let assemblyFormat = CheckedAssembly<"` ` `(` $factor `)` $operand attr-dict `:` type($result)">.value;
  let hasVerifier = 1;
}

class Marble_SwapOp<string mnemonic> : Marble_TermOp<mnemonic> {
  let arguments = (ins Marble_MatrixType:$operand);
  let assemblyFormat = CheckedAssembly<"$operand attr-dict `:` type($operand) `->` type($result)">.value;
  let hasVerifier = 1;
}

def Marble_AdjointOp : Marble_SwapOp<"adjoint"> { let summary = "M†, a defined form"; }
def Marble_TransposeOp : Marble_SwapOp<"transpose"> { let summary = "Mᵀ, a defined form"; }

#endif  // MARBLE_DIALECT_MARBLE_MARBLEOPS_TD
