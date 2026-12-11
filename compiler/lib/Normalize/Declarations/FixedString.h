#pragma once

#include <algorithm>
#include <array>
#include <string_view>
#include <type_traits>

namespace marble::detail {
template <std::size_t Size> struct FixedString {
  std::array<char, Size> text{};
  template <class Characters>
    requires(std::extent_v<Characters> == Size)
  consteval FixedString(const Characters &name) {
    std::ranges::copy(name, text.begin());
  }

  [[nodiscard]] constexpr std::string_view view() const { return {text.data(), text.size() - 1}; }
};

template <class Characters> FixedString(const Characters &) -> FixedString<std::extent_v<Characters>>;
} // namespace marble::detail
