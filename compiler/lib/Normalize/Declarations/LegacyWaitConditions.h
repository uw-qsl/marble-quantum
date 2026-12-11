#pragma once

#include "Normalize/Declarations/LegacyRuleShape.h"

namespace marble::normalize::declaration {

template <class... Conditions> struct Or {};
template <class Condition, auto... Placeholders> struct WhenFilled {
  static constexpr char key = 0;
};

namespace detail {

template <class Owner, auto Member>
concept WaitPlaceholder = std::is_member_object_pointer_v<decltype(Member)> && requires(const Owner &rule) {
  { rule.*Member } -> PatternSide;
} && (Member != nullptr);

template <class Condition> struct WaitShape {
  template <class Owner> static consteval bool check() {
    if constexpr (NamedRule<Condition>) {
      return true;
    } else {
      return rejectDeclaration<Owner, "name a rule in waits_for.">();
    }
  }
};

template <class... Conditions> struct WaitShape<Or<Conditions...>> {
  template <class Owner> static consteval bool check() {
    return (WaitShape<Conditions>::template check<Owner>() && ...);
  }
};

template <class Condition, auto... Placeholders> struct WaitShape<WhenFilled<Condition, Placeholders...>> {
  template <class Owner> static consteval bool check() {
    if constexpr (sizeof...(Placeholders) == 0) {
      return rejectDeclaration<Owner, "name at least one placeholder in WhenFilled.">();
    } else if constexpr (!(WaitPlaceholder<Owner, Placeholders> && ...)) {
      return rejectDeclaration<Owner, "name placeholders of this rule in WhenFilled.">();
    } else {
      return WaitShape<Condition>::template check<Owner>();
    }
  }
};

template <class Owner> consteval bool checkWaits() {
  if constexpr (requires { typename Owner::waits_for; }) {
    return WaitShape<typename Owner::waits_for>::template check<Owner>();
  }
  return true;
}

} // namespace detail
} // namespace marble::normalize::declaration
