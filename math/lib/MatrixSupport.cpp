#include "marble/math/MatrixSupport.h"

#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/Context.h"

namespace marble::math {

std::expected<MatrixSupport, Error> MatrixSupport::read(const Context &ctx, std::size_t rows, std::size_t cols,
                                                        llvm::function_ref<bool(std::size_t, std::size_t)> nonzero) {
  MatrixSupport support;
  support.rowColumns.resize(rows);
  support.columnBlock.assign(cols, cols);
  std::vector<llvm::SmallVector<std::size_t, 4>> columnRows(cols);
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
      if (nonzero(r, c)) {
        support.rowColumns[r].push_back(c);
        columnRows[c].push_back(r);
      }
    }
  }
  std::vector<bool> seenRows(rows);
  for (std::size_t c = 0; c < cols; ++c) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
    if (support.columnBlock[c] != cols) {
      continue;
    }
    const std::size_t block = support.blocks.size();
    support.blocks.emplace_back();
    llvm::SmallVector<std::size_t> pending{c};
    support.columnBlock[c] = block;
    while (!pending.empty()) {
      const std::size_t column = pending.pop_back_val();
      for (const std::size_t row : columnRows[column]) {
        MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
        if (seenRows[row]) {
          continue;
        }
        seenRows[row] = true;
        for (const std::size_t neighbor : support.rowColumns[row]) {
          MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
          if (support.columnBlock[neighbor] == cols) {
            support.columnBlock[neighbor] = block;
            pending.push_back(neighbor);
          }
        }
      }
    }
  }
  // Keep original column order inside each component so the separate LDLᵀ factorizations use the original pivots.
  for (std::size_t c = 0; c < cols; ++c) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
    support.blocks[support.columnBlock[c]].push_back(c);
  }
  return support;
}

} // namespace marble::math
