#include "marble/math/Faults.h"

#if MARBLE_FAULTS

#include <cstdlib>
#include <optional>
#include <string_view>

namespace marble::math {
namespace {

// The fault named by MARBLE_MATH_FAULT, read once. An unknown name turns on no fault.
std::optional<Fault> fault_from_environment() {
  const char *value = std::getenv("MARBLE_MATH_FAULT"); // NOLINT(concurrency-mt-unsafe): read once, single-threaded
  if (value == nullptr) {
    return std::nullopt;
  }
  const std::string_view name = value;
#define MARBLE_FAULT_POINT(id, text)                                                                                   \
  if (name == (text)) {                                                                                                \
    return Fault::id;                                                                                                  \
  }
#include "marble/math/Faults.def"
#undef MARBLE_FAULT_POINT
  return std::nullopt;
}

const std::optional<Fault> &active() {
  static const std::optional<Fault> fault = fault_from_environment();
  return fault;
}

} // namespace

bool fault_on(Fault fault) { return active() == fault; }

std::optional<std::string_view> active_fault() {
  const auto &fault = active();
  if (!fault.has_value()) {
    return std::nullopt;
  }
  switch (*fault) {
#define MARBLE_FAULT_POINT(id, text)                                                                                   \
  case Fault::id:                                                                                                      \
    return text;
#include "marble/math/Faults.def"
#undef MARBLE_FAULT_POINT
  }
  return std::nullopt; // a value outside the enumerators
}

} // namespace marble::math

#endif
