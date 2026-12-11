// The memory net's rules and the schedule of its readings of the freed blocks (MemoryNet.h).

#include "MemoryNet.h"

#include <algorithm>

#include "llvm/Support/MathExtras.h"

#include "marble/math/CompilationStop.h"

namespace marble {

MemoryNet::MemoryNet(std::uint64_t mayUse)
    : mayUse_(mayUse), margin_(mayUse - math::memory_net_limit(mayUse)), limit_(math::memory_net_limit(mayUse)) {}

MemoryNet::Rule MemoryNet::rule(std::uint64_t holds, llvm::function_ref<std::uint64_t()> freedStillHeld,
                                bool answered) {
  if ((asked_ && answered) || holds < limit_) {
    return Rule::none; // answered: the compilation is returning; and the memory in use is at most the memory held
  }
  ++readingsAtLimit_;
  if (holds < holdsMark_ && readingsAtLimit_ < nextTimedReading_) {
    return Rule::none;
  }
  inUse_ = holds - std::min(holds, freedStillHeld());
  // Half the way left to the whole allowance, at least a byte; past the whole, the net's margin.
  const std::uint64_t step = holds < mayUse_ ? std::max<std::uint64_t>((mayUse_ - holds) / 2, 1) : margin_;
  holdsMark_ = std::max(holdsMark_, llvm::SaturatingAdd(holds, step));
  nextTimedReading_ = 2 * readingsAtLimit_;
  if (inUse_ < limit_) {
    return Rule::none;
  }
  if (asked_) {
    return Rule::end;
  }
  asked_ = true;
  // From here the limit is where the process ends, and its readings are scheduled afresh.
  limit_ = inUse_ < mayUse_ ? mayUse_ : llvm::SaturatingAdd(inUse_, margin_);
  readingsAtLimit_ = 0;
  nextTimedReading_ = 1;
  holdsMark_ = 0;
  return Rule::stop;
}

} // namespace marble
