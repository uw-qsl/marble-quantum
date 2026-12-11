#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// The shared guard: a square matrix on one axis.
[[nodiscard]] inline Condition windows_apply_to() {
  return row.axes().size() == 1 && column.axes().size() == 1 && row.range().size() == column.range().size();
}

// The cyclic shift by `shift` on Range(size), written on its own indices.
[[nodiscard]] inline Matrix shift_map(Formula shift, Index size) {
  const Index source{Range(size)};
  const Index target{Range(size)};
  return entry_comprehension(
      if_(shift == 0, bracket(source == target),
          if_(shift < 0, bracket(source == mod(target - shift, size)), bracket(mod(source + shift, size) == target))),
      source, target);
}

// A periodic stencil as the sum of its shift maps, each scaled by its coefficient.
struct WindowsAsShiftMaps : Case {
  Each<Formula> shift;
  Each<Formula> coefficient;

  [[nodiscard]] Pattern lhs() const {
    return entry_comprehension(sum_over(shift, coefficient * bracket(column == mod(row + shift, row.range().size()))));
  }
  [[nodiscard]] Matrix rhs() const {
    const Index size = row.range().size();
    return sum_over(shift, coefficient * shift_map(shift, size));
  }
  [[nodiscard]] Condition when() const { return windows_apply_to() && shift.size() >= 1; }
};

// A periodic stencil as small blocks of `width` points placed along the grid: gather each window, apply the core to
// it, scatter it back.
struct WindowsAsAWindowProduct : Case {
  Each<Formula> shift;
  Each<Formula> coefficient;
  Matched<Index> width{one_of(2, 4, 8)};

  [[nodiscard]] Pattern lhs() const {
    return entry_comprehension(sum_over(shift, coefficient * bracket(column == mod(row + shift, row.range().size()))));
  }
  [[nodiscard]] Matrix rhs() const {
    const Index size = row.range().size();
    const Index from{Range(width)};
    const Index to{Range(width)};
    const Matrix core = entry_comprehension(
        sum_over(shift, exact_value(coefficient / (width - abs(shift))) *
                            if_(shift < 0, bracket(from == to - shift), bracket(to == from + shift))),
        from, to);
    const Condition balanced = product_over(shift, bracket(2 * shift > -width && 2 * shift < width)) == 1 &&
                               sum_over(shift, bracket(shift == 0)) >= 1 &&
                               sum_over(coefficient, bracket(coefficient > 0)) >= 1 &&
                               sum_over(coefficient, bracket(coefficient < 0)) >= 1;
    const Index node{Range(size)};
    const Index start{Range(size)};
    const Index offset{Range(width)};
    const Matrix gather = entry_comprehension(bracket(node == mod(start + offset, size)), node, pair(start, offset));
    const Matrix scatter = entry_comprehension(bracket(node == mod(start + offset, size)), pair(start, offset), node);
    return gather * kronecker(identity(row.range()), if_(balanced, reduced(core), core)) * scatter;
  }
  [[nodiscard]] Condition when() const {
    return windows_apply_to() && shift.size() >= 2 &&
           product_over(shift, bracket(shift > -width && shift < width)) == 1;
  }
};

struct Windows : Rule<"windows", Cases<WindowsAsShiftMaps, WindowsAsAWindowProduct>> {};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::Windows;
} // namespace marble::saturate::exploration
