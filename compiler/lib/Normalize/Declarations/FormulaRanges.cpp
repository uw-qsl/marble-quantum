#include "Normalize/Declarations/Matching.h"

namespace marble::normalize::declaration {

FormulaCondition proves(const RangeCondition &condition) {
  return FormulaCondition([condition] {
    if (!condition.index) {
      return static_cast<bool>(proves(condition.value >= condition.low)) && proves(condition.value < condition.high);
    }
    const auto predicate = bracket(condition);
    return static_cast<bool>(proves(predicate == 1));
  });
}

} // namespace marble::normalize::declaration
