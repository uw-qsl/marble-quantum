#pragma once

#include <cstdint>

#include "marble/math/Context.h"

namespace marble::math {

// The answers a cut made that were read back since the compilation began (an enclosure kept for the rest of a request:
// its reader is under that cut too), counted by the math library's readers.
std::uint64_t cuts_read(const Context &ctx);

// Whether a budget cut short any answer worked out while it lives: a decision that stopped at its work limit
// (Context::undecided counts each stop, at the recipe's own limits or at the smaller ones the meter around it left), a
// refusal of the meter in force, or an answer a cut made read back (cuts_read). An answer worked out under a cut is the
// budget's, not the question's, and depends on what was asked before it: no memo keeps it as the question's answer, so
// the question asked again with room may be decided. A refusal of another budget (one value's nodes, the degree) is the
// question's own and is kept. Example: is_zero(√(3 + 2√2) − (1 + √2)) asked in a candidate with one step left is
// unknown; asked again outside it, yes.
class BudgetCuts {
public:
  explicit BudgetCuts(const Context &ctx)
      : ctx_(ctx), stops_(ctx.undecided()), read_(cuts_read(ctx)), refused_before_(ctx.meter_refused()) {}
  // The cut as an error for callers that need a decision to proceed.
  [[nodiscard]] std::optional<Error> refusal() const;

  // Whether a cut was seen since the scope began.
  [[nodiscard]] bool seen() const {
    return refused_before_ || ctx_.meter_refused() || ctx_.undecided() != stops_ || cuts_read(ctx_) != read_;
  }

private:
  const Context &ctx_;
  std::uint64_t stops_;
  std::uint64_t read_;
  bool refused_before_;
};

} // namespace marble::math
