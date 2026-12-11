#pragma once

// The errors the certificate's algebra meets: a refusal (out of a
// resource, or an undecided answer) leaves a candidate unbuilt, and the compilation goes on; any other error is the
// compiler's own, kept here to be reported as a diagnostic, and the candidate is unbuilt too.

#include <expected>
#include <optional>
#include <utility>

#include "marble/math/Error.h"

namespace marble::certify {

// Whether `error` is a refusal: out of a resource (budget_exceeded) or undecided (domain).
[[nodiscard]] inline bool isRefusal(const math::Error &error) {
  return error.code == math::ErrorCode::budget_exceeded || error.code == math::ErrorCode::domain;
}

class Failures {
public:
  // The value, or none after noting the error (unless it is a refusal).
  template <class T> std::optional<T> keep(std::expected<T, math::Error> result) {
    if (result) {
      return std::move(*result);
    }
    note(result.error());
    return std::nullopt;
  }
  void note(const math::Error &error) {
    if (!isRefusal(error) && !first_) {
      first_ = error;
    }
  }
  // The first error that was no refusal.
  [[nodiscard]] const std::optional<math::Error> &first() const { return first_; }

private:
  std::optional<math::Error> first_;
};

} // namespace marble::certify
