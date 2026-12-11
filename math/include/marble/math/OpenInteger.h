#pragma once

// A count at one size, whatever its length: its digits where they are few, else the closed expression that keeps its
// long powers open (ExactExprs::pow_open). A circuit of 27^(3n) gates at n = 2^100 has a count, the power, though no
// one can write its digits; with it selection orders that circuit against the others as it orders any two. Example: 5
// is its digits; 3 + 2·27^384 is the expression.
//
// OpenIntegers is their arithmetic at one size. Two written counts are added, multiplied and compared as integers,
// with no expression made. A count kept open is added and multiplied as an expression (ExactExprs::add, mul_open: a
// power's exponent changes, its digits are never made) and compared by its enclosure first (ExactExprs::less).

#include <optional>
#include <span>

#include "marble/math/ExactExpr.h"

namespace marble::math {

class OpenInteger {
public:
  OpenInteger() = default; // 0
  // NOLINTNEXTLINE(google-explicit-constructor,hicpp-explicit-conversions): an integer is a count written out
  OpenInteger(Integer digits) : digits_(std::move(digits)) {}
  // Its digits, or null where it is kept open.
  [[nodiscard]] const Integer *written() const { return open_ == XId{} ? &digits_ : nullptr; }
  // The number 0. A count kept open is never 0: an expression that folded to a number is written (OpenIntegers::of).
  [[nodiscard]] bool is_zero() const { return open_ == XId{} && digits_.is_zero(); }
  // The same value twice by its form: equal digits, or one expression. Two open counts that differ in form may still
  // be equal in value (OpenIntegers::less decides).
  friend bool operator==(const OpenInteger &, const OpenInteger &) = default;

private:
  friend class OpenIntegers;
  Integer digits_{0};
  XId open_{}; // a closed expression that folded to no number; none where the count is written
};

class OpenIntegers {
public:
  explicit OpenIntegers(ExactExprs &exprs) : x_(exprs) {}

  // The count a closed expression is: its digits where it folded to an integer, else the expression. A value that is
  // a number but no integer, or no expression at all (the meter refused the work that makes it), fails.
  OpenInteger of(XId closed);
  // As an expression: a written count's number.
  XId expression(const OpenInteger &a);

  OpenInteger sum(const OpenInteger &a, const OpenInteger &b);
  OpenInteger difference(const OpenInteger &a, const OpenInteger &b);
  OpenInteger product(const OpenInteger &a, const OpenInteger &b);
  // The larger of the two; where neither is proved it, their maximum as an expression.
  OpenInteger larger(const OpenInteger &a, const OpenInteger &b);
  // a < b. Unknown only between counts kept open that no enclosure and no exact form tells apart.
  Truth less(const OpenInteger &a, const OpenInteger &b);
  // The count as text: its digits, or its expression.
  std::string text(const OpenInteger &a);

  // The sum and the product of many: the written ones as integers, the open ones as one sum or one product with
  // them (a term at a time would rebuild the expression for each: quadratic in their number).
  OpenInteger sum(std::span<const OpenInteger> terms);
  OpenInteger product(std::span<const OpenInteger> factors);
  // Whether a = b, where it is decided: equal digits, one expression, or ExactExprs::equals.
  Truth equal(const OpenInteger &a, const OpenInteger &b);
  // floor(a / m), and a mod m = a − m·floor(a / m), where the floor is decided from the forms (floor((2^K − 1)/2^K) is
  // 0 at any K); none where it is not. By s / 0 = 0, a div 0 is 0 and a mod 0 is a.
  std::optional<OpenInteger> quotient(const OpenInteger &a, const OpenInteger &m);
  std::optional<OpenInteger> remainder(const OpenInteger &a, const OpenInteger &m);

  // The first failure of an operation here, whose result was the placeholder 0: what read that 0 is no value.
  [[nodiscard]] const std::optional<Error> &failure() const { return failure_; }
  void fail(Error cause) {
    if (!failure_.has_value()) {
      failure_ = std::move(cause);
    }
  }

private:
  ExactExprs &x_;
  std::optional<Error> failure_;
};

} // namespace marble::math
