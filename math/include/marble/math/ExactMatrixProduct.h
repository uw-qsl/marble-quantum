#pragma once

#include "marble/math/ExactExpr.h"

namespace marble::math {

// Each inner vector is a row. For example, [[i, 1]] times [[i], [1]] is [[0]].
using ExpressionMatrix = std::vector<std::vector<XId>>;

// Ordinary matrix multiplication over one expression arena, sharing equal rows, columns and symbolic dot products.
std::expected<ExpressionMatrix, Error> matrix_product(ExactExprs &expressions, const ExpressionMatrix &left,
                                                      const ExpressionMatrix &right);

} // namespace marble::math
