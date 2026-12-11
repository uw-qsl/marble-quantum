#pragma once

// The forms and kinds of the arithmetic verbs that the step list does not carry itself (arithmetic, gates under
// controls). A form is one general shape of a verb; a kind is the gadget it becomes, priced by its lemma and written
// by its call.
//
//   add(q, constant, modulus, padded)            modular constant add, the flag held when padded
//   add(q, p, modulus, padded)                   modular register add (inverse: subtract), the flag held when padded
//   add(q, p, table, steps)                      a table of constants added by p's value: lookup, each value (folded
//   add(q, p, table, modulus, padded, steps)     or chained), equal values grouped into subcubes, each bit
//   subtract(q, p)                               q -= p
//   multiply(q, odd) / multiply(q, unit, modulus) q *= odd (mod 2^w) / q *= unit (mod M)
//   copy(constant, q)                            q ^= constant: X on the one bits
//
// A flag the modular gadgets return when the padding reaches them is held until the enclosing fresh-qubit scope
// closes, where it is postselected with that scope's other qubits.

#include <span>

#include "Construct/StepList.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::construct::steps {

// The kinds (operand layouts in StepFormsArithmeticMaps.cpp).
extern const StepKind addConstantModulus, addRegisterModulusKind, subtractRegister, multiplyOddKind, multiplyUnitKind,
    copyConstant, addTable;

// The forms, listed one line each in the arithmetic-maps block of the one table of verb forms (StepVerbs.cpp).
bool acceptsAddRegisterModulus(const StepBuilder &builder, Term node);
bool acceptsAddTable(const StepBuilder &builder, Term node);
bool acceptsAssign(const StepBuilder &builder, Term node);
bool acceptsSubtract(const StepBuilder &builder, Term node);
bool acceptsMultiplyOdd(const StepBuilder &builder, Term node);
bool acceptsMultiplyUnit(const StepBuilder &builder, Term node);
bool acceptsCopyConstant(const StepBuilder &builder, Term node);
mlir::LogicalResult emitAddRegisterModulus(StepBuilder &builder, Term node);
mlir::LogicalResult emitAddTable(StepBuilder &builder, Term node);
mlir::LogicalResult emitAssign(StepBuilder &builder, Term node);
mlir::LogicalResult emitSubtract(StepBuilder &builder, Term node);
mlir::LogicalResult emitMultiplyOdd(StepBuilder &builder, Term node);
mlir::LogicalResult emitMultiplyUnit(StepBuilder &builder, Term node);
mlir::LogicalResult emitCopyConstant(StepBuilder &builder, Term node);

// The groups a table of equal values is added in: its nonzero values grouped by value in the order of each value's
// first index; a group that is exactly a subcube of the register's 2^bits values is one add under the literals of the
// bits its members share, any other group one add per member under all `bits` literals (the register's value = u).
struct GroupedAdd {
  math::Integer value;
  std::vector<std::pair<unsigned, bool>> literals; // the register's bit and the value it holds there
  friend bool operator==(const GroupedAdd &, const GroupedAdd &) = default;
};
std::vector<GroupedAdd> equalValueGroups(std::span<const math::Integer> values, unsigned bits);

} // namespace marble::construct::steps
