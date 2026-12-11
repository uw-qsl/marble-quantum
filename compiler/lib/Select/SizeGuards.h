#pragma once

#include <cstddef>
#include <cstdint>

#include "marble/math/Context.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::select {

// Each target owns a cumulative certificate allowance.
class SizeGuards {
public:
  SizeGuards(std::uint64_t certificate, std::size_t sizes)
      : certificate_(sizes, math::MeterAllowance(math::ScopeKind::certificate, certificate)) {}
  [[nodiscard]] math::MeterAllowance &certificate(std::size_t size) { return certificate_[size]; }

private:
  llvm::SmallVector<math::MeterAllowance> certificate_;
};

} // namespace marble::select
