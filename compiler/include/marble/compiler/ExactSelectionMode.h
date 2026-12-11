#pragma once

#include <cstdint>

namespace marble::compiler {

// Development comparisons over the construction offers made by the ordinary selector.
enum class ExactSelection : std::uint8_t { off, forward, reverse, shuffle, everyCandidateConsidered };

} // namespace marble::compiler
