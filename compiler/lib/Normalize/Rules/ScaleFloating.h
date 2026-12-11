#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/MatrixDistribution.h"
#include "Normalize/Rules/SumNarrowing.h"

namespace marble::declaration {

struct ScaleFloatingOutOfProduct : Case {
  Each<Matrix> factor;

  [[nodiscard]] Pattern lhs() const { return product_over(factor, factor); }
  [[nodiscard]] Matrix rhs() const {
    const Each<Formula> scale = scale_factors(factor);
    const Each<Matrix> body = without_scales(factor);
    return as_written(product_over(scale, scale) * product_over(body, body));
  }
  [[nodiscard]] Condition when() const { return has_scales_and_no_sum_factors(factor); }
};

struct ScaleFloatingOutOfKroneckerProduct : Case {
  Each<Matrix> factor;

  [[nodiscard]] Pattern lhs() const { return kronecker_over(factor, factor); }
  [[nodiscard]] Matrix rhs() const {
    const Each<Formula> scale = scale_factors(factor);
    const Each<Matrix> body = without_scales(factor);
    return as_written(product_over(scale, scale) * kronecker_over(body, body));
  }
  [[nodiscard]] Condition when() const { return has_scales_and_no_sum_factors(factor); }
};

struct ScaleFloatingOutOfScale : Case {
  Matched<Formula> outer;
  Matched<Formula> inner;
  Matched<Matrix> body;

  [[nodiscard]] Pattern lhs() const { return outer * (inner * body); }
  [[nodiscard]] Matrix rhs() const { return as_written((outer * inner) * body); }
  [[nodiscard]] Condition when() const { return true; }
};

struct ScaleFloatingOutOfSum : Case {
  Matched<Index> index;
  Matched<Formula> scale{does_not_read(index)};
  Matched<Matrix> body;

  [[nodiscard]] Pattern lhs() const { return sum_over(index, scale * body); }
  [[nodiscard]] Matrix rhs() const { return as_written(scale * sum_over(index, body)); }
  [[nodiscard]] Condition when() const { return true; }
};

struct ScaleFloatingOutOfDirectSum : Case {
  Matched<Index> index;
  Matched<Formula> scale{does_not_read(index)};
  Matched<Matrix> body;

  [[nodiscard]] Pattern lhs() const { return direct_sum_over(index, scale * body); }
  [[nodiscard]] Matrix rhs() const { return as_written(scale * direct_sum_over(index, body)); }
  [[nodiscard]] Condition when() const { return true; }
};

struct ScaleFloating : Rule<"scale floating",
                            Cases<ScaleFloatingOutOfProduct, ScaleFloatingOutOfKroneckerProduct,
                                  ScaleFloatingOutOfScale, ScaleFloatingOutOfSum, ScaleFloatingOutOfDirectSum>,
                            WaitsFor<MatrixDistribution, SumNarrowing>> {};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::ScaleFloating;
} // namespace marble::normalize
