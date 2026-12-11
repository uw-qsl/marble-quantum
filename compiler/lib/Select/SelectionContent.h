#pragma once

#include <compare>

#include "Realization.h"

namespace marble::select {

// The order of two candidates that tie on every price: an operation and its circuit data before its operands in order.
// Its operands can be shared or stored independently without changing the result.
//
// A candidate's types, exact values and formulas are kept as they are, not written out: a type's text grows with a
// product's factors, a value's with all it shares. Two candidates are ordered at their first difference in the order
// they are written, a plain field or one of those. Those are compared by identity, and only the first two that differ
// are ordered: values by their forms (marble_math's order_by_forms), formulas and types by their texts. So comparing
// two candidates reads each thing they keep once, and writes out at most the two formulas or types it stops at. The
// text budget enters only there: two different formulas past it are told apart by their sizes alone. What is read of
// a candidate is kept on it (Realization::localContent), so it is read once however often the candidate is compared,
// and is freed with it. The comparer keeps nothing: it is made where it is used.
class SelectionContent {
public:
  SelectionContent(math::ExactExprs &exact, const normalize::Terms &terms) : exact_(exact), terms_(terms) {}

  // The callers keep the compared realizations and their parts alive throughout the comparison.
  [[nodiscard]] std::strong_ordering compare(const Realization &left, const Realization &right) const;

private:
  [[nodiscard]] const LocalContent &localContent(const Realization &realization) const;
  [[nodiscard]] std::strong_ordering compareLocal(const LocalContent &left, const LocalContent &right) const;
  [[nodiscard]] std::strong_ordering compareKept(const LocalContent::Kept &left, const LocalContent::Kept &right) const;
  // Charges the comparer's own work to the meter in force. A refusal stays on the meter, and once it has refused
  // nothing more is charged: a charge would only build the refusal again, and the order is finished all the same,
  // since a caller that sorts by it needs one order throughout.
  void charge(math::SaturatingCount ops) const;

  math::ExactExprs &exact_;
  const normalize::Terms &terms_;
};

} // namespace marble::select
