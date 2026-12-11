#pragma once

// Connected components of a matrix's bipartite support graph. Columns in different components
// stay orthogonal after any rows are deleted. Each block lists its columns in original pivot order.
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <cstddef>
#include <expected>
#include <vector>

#include "marble/math/Error.h"

namespace marble::math {

class Context;

struct MatrixSupport {
  [[nodiscard]] static std::expected<MatrixSupport, Error>
  read(const Context &ctx, std::size_t rows, std::size_t cols,
       llvm::function_ref<bool(std::size_t, std::size_t)> nonzero);
  std::vector<llvm::SmallVector<std::size_t, 4>> rowColumns;
  std::vector<std::size_t> columnBlock;
  std::vector<std::vector<std::size_t>> blocks;
};

} // namespace marble::math
