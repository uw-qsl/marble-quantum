#include "marble/math/ExactMatrixProduct.h"
#include "marble/math/CheckForCompilationStop.h"

#include <algorithm>

#include "Cost.h"
#include "marble/math/ExactValueQueries.h"
#include "marble/math/Hash.h"
#include "marble/math/Sorting.h"
#include "marble/math/Vectors.h"

namespace marble::math {
namespace {

struct ExpressionListHash {
  using is_avalanching = void;
  std::uint64_t operator()(const std::vector<XId> &entries) const noexcept {
    std::uint64_t hash = entries.size();
    for (const XId entry : entries) {
      hash = hash_mix(hash, entry.value);
    }
    return hash;
  }
};

template <class T> using ByEntries = ankerl::unordered_dense::map<std::vector<XId>, T, ExpressionListHash>;

struct ProductOperand {
  std::vector<XId> entries;
  std::vector<std::size_t> nonzero;
  // Present for dense vectors of folded rationals. Their dot product uses rational arithmetic directly.
  std::vector<Rational> denseRationals;
};

struct DistinctVectors {
  std::vector<ProductOperand> vectors;
  std::vector<std::size_t> positions;
};

DistinctVectors distinct_vectors(const ExactExprs &expressions, const ExpressionMatrix &rows, XId zero) {
  ByEntries<std::size_t> seen;
  DistinctVectors result;
  for (const auto &row : rows) {
    const auto [found, inserted] = seen.try_emplace(row, result.vectors.size());
    result.positions.push_back(found->second);
    if (!inserted) {
      continue;
    }
    ProductOperand operand{.entries = row};
    for (std::size_t i = 0; i < row.size(); ++i) {
      if (row[i] != zero) {
        operand.nonzero.push_back(i);
      }
    }
    if (operand.nonzero.size() == row.size()) {
      for (const XId entry : row) {
        if (auto number = expressions.rational(entry)) {
          operand.denseRationals.push_back(*std::move(number));
        } else {
          operand.denseRationals.clear();
          break;
        }
      }
    }
    result.vectors.push_back(std::move(operand));
  }
  return result;
}

struct MatrixArithmetic {
  ExactExprs &expressions;
  XId zero;
  ankerl::unordered_dense::map<std::pair<std::uint32_t, std::uint32_t>, XId> products;
  ByEntries<XId> sums;

  std::expected<XId, Error> dot(const ProductOperand &row, const ProductOperand &column) {
    if (!row.denseRationals.empty() && !column.denseRationals.empty()) {
      MARBLE_TRY(value, inner_product(expressions.context(), row.denseRationals, column.denseRationals,
                                      "a rational matrix product"));
      return expressions.number(value);
    }
    const auto &indices = row.nonzero.size() <= column.nonzero.size() ? row.nonzero : column.nonzero;
    MARBLE_RETURN_IF_ERROR(expressions.context().spend_ops(SaturatingCount(indices.size()) * detail::kVectorEntryOps,
                                                           "a matrix dot product"));
    std::vector<XId> terms;
    for (const std::size_t index : indices) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(expressions.context()));
      const XId left = row.entries[index];
      const XId right = column.entries[index];
      if (left == zero || right == zero) {
        continue;
      }
      auto [entry, inserted] = products.try_emplace(std::minmax(left.value, right.value));
      if (inserted) {
        entry->second = expressions.mul(left, right);
        if (const auto &failure = expression_refusal(expressions)) {
          return std::unexpected(*failure);
        }
      }
      terms.push_back(entry->second);
    }
    if (terms.empty()) {
      return zero;
    }
    if (terms.size() == 1) {
      return terms.front();
    }
    MARBLE_RETURN_IF_ERROR(
        expressions.context().spend_ops(detail::sort_ops(terms.size(), 0), "sorting matrix summands"));
    marble::sort(terms);
    auto [entry, inserted] = sums.try_emplace(std::move(terms));
    if (inserted) {
      entry->second = expressions.add(entry->first);
    }
    return entry->second;
  }
};

} // namespace

std::expected<ExpressionMatrix, Error> matrix_product(ExactExprs &expressions, const ExpressionMatrix &left,
                                                      const ExpressionMatrix &right) {
  if (left.empty() || right.empty() || right.front().empty() ||
      !std::ranges::all_of(left, [&](const auto &row) { return row.size() == right.size(); }) ||
      !std::ranges::all_of(right, [&](const auto &row) { return row.size() == right.front().size(); })) {
    return fail(ErrorCode::misuse, "matrix product needs rectangular matrices with matching inner dimensions");
  }
  const std::size_t width = right.front().size();
  const auto entries = SaturatingCount(left.size()) * right.size() + SaturatingCount(width) * right.size() +
                       SaturatingCount(left.size()) * width;
  MARBLE_RETURN_IF_ERROR(expressions.context().spend_ops(entries * detail::kVectorEntryOps, "matrix product entries"));
  ExpressionMatrix columns(width, std::vector<XId>(right.size()));
  for (std::size_t k = 0; k < right.size(); ++k) {
    for (std::size_t j = 0; j < width; ++j) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(expressions.context()));
      columns[j][k] = right[k][j];
    }
  }
  MatrixArithmetic arithmetic{.expressions = expressions, .zero = expressions.number(Rational(0))};
  const auto leftRows = distinct_vectors(expressions, left, arithmetic.zero);
  const auto rightColumns = distinct_vectors(expressions, columns, arithmetic.zero);
  ExpressionMatrix rows;
  for (const auto &row : leftRows.vectors) {
    std::vector<XId> distinct;
    for (const auto &column : rightColumns.vectors) {
      MARBLE_TRY(entry, arithmetic.dot(row, column));
      if (const auto &failure = expression_refusal(expressions)) {
        return std::unexpected(*failure);
      }
      distinct.push_back(entry);
    }
    auto &expanded = rows.emplace_back();
    for (const std::size_t column : rightColumns.positions) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(expressions.context()));
      expanded.push_back(distinct[column]);
    }
  }
  ExpressionMatrix result;
  for (const std::size_t row : leftRows.positions) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(expressions.context()));
    result.push_back(rows[row]);
  }
  return result;
}

} // namespace marble::math
