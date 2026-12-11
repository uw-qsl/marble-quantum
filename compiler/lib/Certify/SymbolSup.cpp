#include "Certify/SymbolSup.h"

#include "marble/Transforms/Faults.h"

namespace marble::certify {

std::optional<math::Rational> supremumSquared(const math::Stencil &stencil, std::uint64_t bits,
                                              const math::ExactExprs &x) {
  auto bounds = math::symbol_supremum_bounds(x, stencil, bits);
  if (!bounds) {
    return std::nullopt;
  }
  if (compilerFault(CompilerFault::ball_wrong_end)) {
    return bounds->first == bounds->second ? math::Rational(0) : std::move(bounds->first);
  }
  return std::move(bounds->second);
}

} // namespace marble::certify
