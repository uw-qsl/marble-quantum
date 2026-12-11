#pragma once

namespace marble::declaration {

// Rule dependencies, for example WaitsFor<EntrySum, Distribution>.
template <class... Rules> struct WaitsFor {};

namespace detail {

template <class> inline constexpr bool isWaitOption = false;
template <class... Rules> inline constexpr bool isWaitOption<WaitsFor<Rules...>> = true;

} // namespace detail
} // namespace marble::declaration
