#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h" // a program's parent (HasParent<ModuleOp>)
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "marble/Dialect/Marble/MarbleAttrs.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleTypes.h"

// mlir-tblgen's operand-segment helpers declare a parameter `odsOperandsSize` they don't use: the only warning that
// fires in generated code, disabled for this include alone.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#define GET_OP_CLASSES
#include "marble/Dialect/Marble/MarbleOps.h.inc"
#pragma clang diagnostic pop
