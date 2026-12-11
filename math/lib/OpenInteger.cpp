#include "marble/math/OpenInteger.h"

#include <array>
#include <vector>

namespace marble::math {

OpenInteger OpenIntegers::of(XId closed) {
  if (closed == XId{}) { // no expression was made: the meter refused its work
    const std::optional<Error> &refusal = x_.context().meter_refusal();
    fail(refusal.has_value() ? *refusal
                             : Error{.code = ErrorCode::internal, .message = "a count at a size has no expression"});
    return {};
  }
  if (const std::optional<Rational> number = x_.rational(closed)) {
    if (!number->is_integer()) {
      fail(Error{.code = ErrorCode::internal, .message = "a count that is not an integer at the point"});
      return {};
    }
    return {number->numerator()};
  }
  OpenInteger out;
  out.open_ = closed;
  return out;
}

XId OpenIntegers::expression(const OpenInteger &a) {
  return a.open_ == XId{} ? x_.number(Rational(a.digits_)) : a.open_;
}

OpenInteger OpenIntegers::sum(const OpenInteger &a, const OpenInteger &b) {
  if (a.open_ == XId{} && b.open_ == XId{}) {
    return {a.digits_ + b.digits_};
  }
  return of(x_.add(expression(a), expression(b)));
}

OpenInteger OpenIntegers::difference(const OpenInteger &a, const OpenInteger &b) {
  if (a.open_ == XId{} && b.open_ == XId{}) {
    return {a.digits_ - b.digits_};
  }
  return of(x_.sub(expression(a), expression(b)));
}

OpenInteger OpenIntegers::product(const OpenInteger &a, const OpenInteger &b) {
  if (a.open_ == XId{} && b.open_ == XId{}) {
    return {a.digits_ * b.digits_};
  }
  // a written 0 or 1 beside an open count needs no expression
  for (const auto &[one, other] : {std::pair{&a, &b}, std::pair{&b, &a}}) {
    if (one->open_ == XId{} && one->digits_.is_zero()) {
      return {};
    }
    if (one->open_ == XId{} && one->digits_ == Integer(1)) {
      return *other;
    }
  }
  // A written count times an open one is the open one's multiple (ExactExprs::mul folds the number into its terms'
  // numbers, as a sum of the count with itself does: one form for one value). Two open counts are multiplied with
  // their powers kept open (mul_open: 2^K times 2^K is 2^(2K), never the digits a product within the bits budget has).
  const bool multiple = a.open_ == XId{} || b.open_ == XId{};
  const std::array factors{expression(a), expression(b)};
  // through a sum, so that a number times a sum is the sum of its terms' multiples
  const std::array terms{multiple ? x_.mul(factors) : x_.mul_open(factors)};
  return of(x_.add(terms));
}

Truth OpenIntegers::less(const OpenInteger &a, const OpenInteger &b) {
  if (a.open_ == XId{} && b.open_ == XId{}) {
    return a.digits_ < b.digits_ ? Truth::yes : Truth::no;
  }
  if (a.open_ == b.open_) {
    return Truth::no;
  }
  return x_.less(expression(a), expression(b));
}

OpenInteger OpenIntegers::sum(std::span<const OpenInteger> terms) {
  Integer digits(0);
  std::vector<XId> open;
  for (const OpenInteger &term : terms) {
    if (term.open_ == XId{}) {
      digits += term.digits_;
    } else {
      open.push_back(term.open_);
    }
  }
  if (open.empty()) {
    return {std::move(digits)};
  }
  open.push_back(x_.number(Rational(digits)));
  return of(x_.add(open));
}

OpenInteger OpenIntegers::product(std::span<const OpenInteger> factors) {
  Integer digits(1);
  std::vector<XId> open;
  for (const OpenInteger &factor : factors) {
    if (factor.open_ == XId{}) {
      digits *= factor.digits_;
    } else {
      open.push_back(factor.open_);
    }
  }
  if (open.empty() || digits.is_zero()) {
    return {std::move(digits)};
  }
  // through of(): an expression the meter refused to make is no count, and the failure is kept
  const OpenInteger all = of(open.size() == 1 ? open.front() : x_.mul_open(open));
  return product(OpenInteger(std::move(digits)), all);
}

Truth OpenIntegers::equal(const OpenInteger &a, const OpenInteger &b) {
  if (a.open_ == XId{} && b.open_ == XId{}) {
    return a.digits_ == b.digits_ ? Truth::yes : Truth::no;
  }
  if (a.open_ == b.open_) {
    return Truth::yes;
  }
  return x_.equals(expression(a), expression(b));
}

std::optional<OpenInteger> OpenIntegers::quotient(const OpenInteger &a, const OpenInteger &m) {
  const std::optional<Integer> floor = x_.floor_of(x_.quotient(expression(a), expression(m)));
  return floor.has_value() ? std::optional(OpenInteger(*floor)) : std::nullopt;
}

std::optional<OpenInteger> OpenIntegers::remainder(const OpenInteger &a, const OpenInteger &m) {
  const std::optional<OpenInteger> q = quotient(a, m);
  return q.has_value() ? std::optional(difference(a, product(m, *q))) : std::nullopt;
}

OpenInteger OpenIntegers::larger(const OpenInteger &a, const OpenInteger &b) {
  switch (less(a, b)) {
  case Truth::yes:
    return b;
  case Truth::no:
    return a;
  case Truth::unknown:
    break;
  }
  return of(x_.max(expression(a), expression(b)));
}

std::string OpenIntegers::text(const OpenInteger &a) { return a.open_ == XId{} ? a.digits_.text() : x_.text(a.open_); }

} // namespace marble::math
