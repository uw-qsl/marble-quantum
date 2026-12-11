#pragma once

#include "marble/math/Error.h"
#include <map>
#include <string>

namespace marble::math {

class Context;

// Collect the Budget fields that stopped a scoped calculation, including its nested decisions and a refusal
// inherited from its caller. For example, a size can enter certification with the shared held budget exhausted.
class BudgetStops {
public:
  struct Cause {
    BudgetRemedy remedy;
    std::string alarm;
    [[nodiscard]] std::string advice() const { return alarm.empty() ? remedy.advice() : alarm; }
  };
  using Causes = std::map<std::string, Cause>;
  BudgetStops(const Context &ctx, Causes &causes);
  ~BudgetStops();
  BudgetStops(const BudgetStops &) = delete;
  BudgetStops &operator=(const BudgetStops &) = delete;

  // A budget refusal returned to an optional caller, with no active meter left to record it.
  static void note(const Context &ctx, const Error &error);

private:
  friend class MeterScope;
  // A budget's stop, `resource` the one it names (its callers read it from the error).
  void record(const Error &error, const Resource &resource) const;
  const Context &ctx_;
  Causes &causes_;
  BudgetStops *previous_;
};

} // namespace marble::math
