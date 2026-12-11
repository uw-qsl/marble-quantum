#pragma once

#include <string>

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/Hashing.h"

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/math/Formula.h"
#include "marble/math/Ids.h"

namespace marble::math {
// A value's or a formula's id as an attribute or type parameter: ids are canonical because values and formulas are
// hash-consed.
template <class Tag>::llvm::hash_code hash_value(Id<Tag> id) { return ::llvm::hash_value(id.value()); }
} // namespace marble::math

#define GET_ATTRDEF_CLASSES
#include "marble/Dialect/Marble/MarbleAttrs.h.inc"
