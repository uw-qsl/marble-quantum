#pragma once

#include "marble/math/Interval.h"

namespace marble::construct {

// A complete entry or a multiplicative weight is read by value. Conjugation fixes every integer,
// including a compound Index. Keep the stored sorts inside operations such as powers.
inline math::ExprId entryValue(const math::Formulas &formulas, math::ExprId entry) {
  const auto &written = math::node(formulas, entry);
  if (written.op == math::FormulaOp::conj && math::integral(formulas, written.args.front())) {
    return written.args.front();
  }
  return entry;
}

} // namespace marble::construct
