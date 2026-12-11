#pragma once

// The measure build's census (marble/math/Measure.h): the compiler's count and the steps of each stage
// of one compilation, a stage ended where the pipeline passes to the next, into the report's `measured`
// (MeasuredStage). In every other build it records nothing and costs nothing.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "marble/compiler/Report.h"
#include "marble/math/Context.h"
#include "marble/math/Measure.h"

namespace marble::compile {

class StageMeasure {
public:
  // Stages are counted from now, their steps on `context`'s meter.
  explicit StageMeasure(const math::Context &context) : context_(context) {
    if constexpr (math::kCompilerCounts) {
      count_ = math::compiler_count();
      steps_ = context_.work_spent();
    }
  }

  // Ends the stage that began at the last end, or at the construction, as `stage`, in `stages`.
  void end(std::string_view stage, std::vector<compiler::MeasuredStage> &stages) {
    if constexpr (math::kCompilerCounts) {
      const std::uint64_t count = math::compiler_count();
      const std::uint64_t steps = context_.work_spent();
      stages.push_back({.stage = std::string(stage), .count = count - count_, .steps = steps - steps_});
      count_ = count;
      steps_ = steps;
    }
  }

private:
  const math::Context &context_;
  std::uint64_t count_ = 0;
  std::uint64_t steps_ = 0;
};

} // namespace marble::compile
