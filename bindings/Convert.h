#pragma once

// Conversions between marble_math's values and Python's: int <-> Integer and
// fractions.Fraction <-> Rational, exactly; and the policy for errors: misuse raises ValueError, a broken invariant
// raises RuntimeError, and every other error (budget_exceeded, parse, domain) is returned as an Error value.

#include <expected>
#include <utility>

#include <nanobind/nanobind.h>
// Every binding source sees the same type casters (a caster missing from one translation unit is an ODR violation,
// and makes nanobind treat the type as an unregistered class there).
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::bindings {

namespace nb = nanobind;

math::Integer to_integer(nb::handle value); // a Python int (or an object with __index__)
nb::object from_integer(const math::Integer &value);
math::Rational to_rational(nb::handle value); // an int or a fractions.Fraction
nb::object from_rational(const math::Rational &value);

// Raises for misuse and internal errors; otherwise returns the error as a value.
nb::object error_value(const math::Error &error);

// The value, converted by `convert`, or the error as error_value gives it.
template <class T, class F> nb::object result(std::expected<T, math::Error> value, F &&convert) {
  if (!value.has_value()) {
    return error_value(value.error());
  }
  return convert(*std::move(value));
}

// Raises when an operation that returns a plain value met a broken invariant (Context::internal_error).
void check_internal(const math::Context &ctx);

} // namespace marble::bindings
