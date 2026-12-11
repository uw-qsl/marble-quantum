#pragma once

#include <string>
#include <string_view>

namespace marble::math {

// The MARBLE release shared by the library and compiler.
std::string_view release_version();

// The library's version and the FLINT release it was built with, e.g. "0.1.0 (FLINT 3.6.0)".
std::string version();

} // namespace marble::math
