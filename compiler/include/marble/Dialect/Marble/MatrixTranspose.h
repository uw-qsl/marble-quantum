#pragma once

#include "marble/Dialect/Marble/MarbleTypes.h"

namespace marble {

inline MatrixType transposedType(MatrixType type) {
  return MatrixType::get(type.getContext(), type.getCols(), type.getRows());
}

} // namespace marble
