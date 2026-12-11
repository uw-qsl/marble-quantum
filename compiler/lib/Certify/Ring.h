#pragma once

// Polynomial arithmetic in a Context whose errors are kept in the Failures (Failures.h): each operation is the value,
// or none after a refusal (nothing noted) or any other error (noted). Every ring operation of the certificate goes
// through it, so that no error is swallowed as a decline.

#include <optional>

#include "Certify/Failures.h"
#include "marble/math/Context.h"

namespace marble::certify {

class Ring {
public:
  Ring(math::Context &ctx, Failures &failures) : ctx_(ctx), failures_(failures) {}

  [[nodiscard]] std::optional<math::PolyId> add(math::PolyId a, math::PolyId b) const {
    return failures_.keep(ctx_.add(a, b));
  }
  [[nodiscard]] std::optional<math::PolyId> sub(math::PolyId a, math::PolyId b) const {
    return failures_.keep(ctx_.sub(a, b));
  }
  [[nodiscard]] std::optional<math::PolyId> mul(math::PolyId a, math::PolyId b) const {
    return failures_.keep(ctx_.mul(a, b));
  }
  [[nodiscard]] std::optional<math::PolyId> neg(math::PolyId a) const { return failures_.keep(ctx_.neg(a)); }
  [[nodiscard]] std::optional<math::PolyId> scale(math::PolyId a, const math::Rational &factor) const {
    return failures_.keep(ctx_.scale(a, factor));
  }
  [[nodiscard]] std::optional<math::PolyId> pow(math::PolyId a, std::uint32_t k) const {
    return failures_.keep(ctx_.pow(a, k));
  }
  [[nodiscard]] std::optional<math::PolyId> compactPower(math::PolyId base, std::uint32_t exponent) const;
  [[nodiscard]] math::Context &context() const { return ctx_; }

private:
  math::Context &ctx_;
  Failures &failures_;
};

} // namespace marble::certify
