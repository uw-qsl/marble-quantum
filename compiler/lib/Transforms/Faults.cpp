#include "marble/Transforms/Faults.h"

#if MARBLE_FAULTS

#include <cstdlib>
#include <optional>
#include <string_view>

namespace marble {
namespace {

// The fault named by MARBLE_COMPILER_FAULT, read once. An unknown name turns on no fault.
std::optional<CompilerFault> fromEnvironment() {
  const char *value = std::getenv("MARBLE_COMPILER_FAULT"); // NOLINT(concurrency-mt-unsafe): read once
  if (value == nullptr) {
    return std::nullopt;
  }
  const std::string_view name = value;
#define MARBLE_FAULT_POINT(id, text, ...)                                                                              \
  if (name == (text)) {                                                                                                \
    return CompilerFault::id;                                                                                          \
  }
#include "marble/Transforms/Faults.def"
#undef MARBLE_FAULT_POINT
  return std::nullopt;
}

} // namespace

bool compilerFault(CompilerFault fault) {
  static const std::optional<CompilerFault> active = fromEnvironment();
  return active == fault;
}

} // namespace marble

#endif
