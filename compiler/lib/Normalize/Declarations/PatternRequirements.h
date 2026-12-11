#pragma once

#include <algorithm>
#include <optional>
#include <span>
#include <string_view>

namespace marble::declaration::detail {

// The caller supplies one answer per several-term placeholder with requirements, for the same term.
[[nodiscard]] constexpr std::optional<std::string_view> requirementOverlap(std::span<const bool> acceptsTerm) {
  if (std::ranges::count(acceptsTerm, true) > 1) {
    return "make the requirements disjoint";
  }
  return std::nullopt;
}

} // namespace marble::declaration::detail
