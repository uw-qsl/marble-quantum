#pragma once

#include "Normalize/Terms.h"
#include "marble/math/ExactEval.h"
#include "marble/math/ExactMatrixProduct.h"

#include <gtest/gtest.h>

namespace marble::normalize::testing {

// Evaluate each term as written, outside the e-graph that claims the terms are equal.
std::expected<math::ExpressionMatrix, math::Error> ruleValue(const Terms &terms, TermId term, math::ExactExprs &exact,
                                                             const math::Names &names);

::testing::AssertionResult sameRuleValue(const Terms &terms, TermId left, TermId right, math::ExactExprs &exact,
                                         const math::Names &names);

} // namespace marble::normalize::testing
