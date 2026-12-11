#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// A bitwise comparison with zero holds if and only if it holds at every bit.
struct BitwiseBrackets : Rule<"bitwise brackets"> {
  Each<Formula> bitwiseValue{is_bitwise_and_xor_of(row, column)};
  Each<Formula> zero{does_not_read(any_index), is_zero()};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const {
    return entry_comprehension(product_over(bitwiseValue, bracket(bitwiseValue == zero)) * rest);
  }
  [[nodiscard]] Matrix rhs() const {
    const Index bit{Range(log2(row.range().size()))};
    return entry_comprehension(
        product_over(bitwiseValue, product_over(bit, bracket(substitute(bitwiseValue, row, (row >> bit) & 1, column,
                                                                        (column >> bit) & 1) == 0))) *
        rest);
  }
  [[nodiscard]] Condition when() const {
    return bitwiseValue.size() >= 1 && row.axes().size() == 1 && column.axes().size() == 1 &&
           row.range().size() == column.range().size() && log2(row.range().size()) >= 1;
  }
};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::BitwiseBrackets;
} // namespace marble::normalize
