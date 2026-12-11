#pragma once

// ComplexBall: a complex number's enclosure, a value type over arb's complex ball (a RealBall for each part), at the
// working precision each operation is given. Every operation's result contains the exact result of the exact operands
// the balls contain, so a ranking read from balls compares values certainly, or not at all.

#include <optional>

#include <flint/acb.h>

#include "marble/math/RealBall.h"

namespace marble::math {

class ComplexBall {
public:
  ComplexBall() { acb_init(value_); } // exactly 0
  ~ComplexBall() { acb_clear(value_); }
  ComplexBall(const ComplexBall &other) : ComplexBall() { acb_set(value_, other.value_); }
  ComplexBall(ComplexBall &&other) noexcept : ComplexBall() { acb_swap(value_, other.value_); }
  ComplexBall &operator=(const ComplexBall &other) {
    acb_set(value_, other.value_);
    return *this;
  }
  ComplexBall &operator=(ComplexBall &&other) noexcept {
    acb_swap(value_, other.value_);
    return *this;
  }
  // re + i·im, the parts' balls as they are.
  ComplexBall(const RealBall &re, const RealBall &im) : ComplexBall() {
    arb_set(acb_realref(value_), re.raw());
    arb_set(acb_imagref(value_), im.raw());
  }
  // A ball that holds every complex number: no ranking reads anything from it.
  static ComplexBall indeterminate() {
    ComplexBall out;
    acb_indeterminate(out.value_);
    return out;
  }

  [[nodiscard]] ComplexBall add(const ComplexBall &o, long bits) const {
    ComplexBall out;
    acb_add(out.value_, value_, o.value_, bits);
    return out;
  }
  [[nodiscard]] ComplexBall mul(const ComplexBall &o, long bits) const {
    ComplexBall out;
    acb_mul(out.value_, value_, o.value_, bits);
    return out;
  }
  [[nodiscard]] ComplexBall conj() const {
    ComplexBall out;
    acb_conj(out.value_, value_);
    return out;
  }
  // The ball over a real ball; nullopt where r holds 0.
  [[nodiscard]] std::optional<ComplexBall> div(const RealBall &r, long bits) const {
    if (arb_contains_zero(r.raw()) != 0) {
      return std::nullopt;
    }
    ComplexBall out;
    acb_div_arb(out.value_, value_, r.raw(), bits);
    return out;
  }
  // |z|², enclosed.
  [[nodiscard]] RealBall norm_squared(long bits) const {
    RealBall out;
    arb_t imaginary;
    arb_init(imaginary);
    arb_sqr(out.raw(), acb_realref(value_), bits);
    arb_sqr(imaginary, acb_imagref(value_), bits);
    arb_add(out.raw(), out.raw(), imaginary, bits);
    arb_clear(imaginary);
    return out;
  }
  // The ball's centre, exactly, as a ball of no radius: a point chosen inside, never a claim about the value.
  [[nodiscard]] ComplexBall centre() const {
    ComplexBall out;
    acb_get_mid(out.value_, value_);
    return out;
  }
  // Whether the ball is exactly 0 (both parts of no radius about 0).
  [[nodiscard]] bool is_exactly_zero() const { return acb_is_zero(value_) != 0; }
  [[nodiscard]] RealBall real() const {
    RealBall out;
    arb_set(out.raw(), acb_realref(value_));
    return out;
  }
  [[nodiscard]] RealBall imag() const {
    RealBall out;
    arb_set(out.raw(), acb_imagref(value_));
    return out;
  }

  [[nodiscard]] acb_srcptr raw() const { return value_; }
  acb_ptr raw() { return value_; }

private:
  acb_t value_;
};

} // namespace marble::math
