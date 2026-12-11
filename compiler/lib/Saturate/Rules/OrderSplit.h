#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// Σ_k Σ_l B(k, l) = Σ_k B(k, k) + Σ_k Σ_l [k < l]·(B(k, l) + B(l, k)), k and l over one range, where B is a product
// whose factors each read at most one of k and l, some k and some l: Σ_k Σ_l x_k·x_l is also tried as
// Σ_k x_k² + Σ_{k<l} 2·x_k·x_l.
[[nodiscard]] inline Matrix diagonal_and_ordered_pairs(Index k, Index l, Matrix body) {
  return sum_over(k, substitute(body, l, k)) + sum_over(k, sum_over(l, bracket(k < l) * (body + exchange(body, k, l))));
}

[[nodiscard]] inline Condition splits_in_order(Index k, Index l, Formula scale, const Each<Matrix> &factor) {
  return k.axes().size() == 1 && l.range() == k.range() && !contains(scale, bracket(k < l)) &&
         sum_over(factor, bracket(reads(factor, k))) >= 1 && sum_over(factor, bracket(reads(factor, l))) >= 1;
}

struct OrderSplitOfProduct : Case {
  Matched<Index> k;
  Matched<Index> l;
  Each<Formula> scale;
  Each<Matrix> factor{does_not_read(k) || does_not_read(l)};
  Matched<Matrix> body{matches(scale * product_over(factor, factor))};

  [[nodiscard]] Pattern lhs() const { return sum_over(k, sum_over(l, body)); }
  [[nodiscard]] Matrix rhs() const { return diagonal_and_ordered_pairs(k, l, body); }
  [[nodiscard]] Condition when() const { return splits_in_order(k, l, scale, factor); }
};

struct OrderSplitOfKroneckerProduct : Case {
  Matched<Index> k;
  Matched<Index> l;
  Each<Formula> scale;
  Each<Matrix> factor{does_not_read(k) || does_not_read(l)};
  Matched<Matrix> body{matches(scale * kronecker_over(factor, factor))};

  [[nodiscard]] Pattern lhs() const { return sum_over(k, sum_over(l, body)); }
  [[nodiscard]] Matrix rhs() const { return diagonal_and_ordered_pairs(k, l, body); }
  [[nodiscard]] Condition when() const { return splits_in_order(k, l, scale, factor); }
};

struct OrderSplit : Rule<"order split", Cases<OrderSplitOfProduct, OrderSplitOfKroneckerProduct>> {};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::OrderSplit;
} // namespace marble::saturate::exploration
