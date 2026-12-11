#include "marble/math/Version.h"

#include <format>

#include <flint/flint.h>

namespace marble::math {

std::string_view release_version() { return MARBLE_VERSION; }

std::string version() { return std::format("{} (FLINT {})", release_version(), FLINT_VERSION); }

} // namespace marble::math
