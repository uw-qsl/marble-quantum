#include "Convert.h"

#include <string>

#include <flint/fmpz.h>

namespace marble::bindings {

math::Integer to_integer(nb::handle value) {
  const nb::object index = nb::module_::import_("operator").attr("index")(value); // raises TypeError for non-ints
  const auto integer = nb::borrow<nb::int_>(index);
  int overflow = 0;
  const long long small = PyLong_AsLongLongAndOverflow(integer.ptr(), &overflow);
  if (overflow == 0 && !(small == -1 && PyErr_Occurred() != nullptr)) {
    return math::Integer(static_cast<std::int64_t>(small));
  }
  PyErr_Clear();
  // A large int crosses by its hex digits: exact at any size, and free of Python's limit on decimal string length.
  const auto hex = nb::cast<std::string>(nb::module_::import_("builtins").attr("format")(integer, "x"));
  const bool negative = hex.starts_with('-');
  math::Integer out;
  if (fmpz_set_str(out.raw(), hex.c_str() + (negative ? 1 : 0), 16) != 0) {
    throw nb::value_error("an int whose hex digits FLINT does not read");
  }
  if (negative) {
    fmpz_neg(out.raw(), out.raw());
  }
  return out;
}

nb::object from_integer(const math::Integer &value) {
  if (const std::optional<std::int64_t> small = value.as_int64_safe_to_add()) { // else its hex digits, exact
    return nb::int_(static_cast<long long>(*small));
  }
  // Hex digits, because Python parses them at any length but refuses decimal strings past 4300 digits.
  char *hex = fmpz_get_str(nullptr, 16, value.raw());
  nb::object out = nb::module_::import_("builtins").attr("int")(hex, 16);
  flint_free(hex);
  return out;
}

math::Rational to_rational(nb::handle value) {
  if (nb::isinstance<nb::int_>(value) || nb::hasattr(value, "__index__")) {
    return math::Rational(to_integer(value));
  }
  const nb::object fraction = nb::module_::import_("fractions").attr("Fraction");
  if (!nb::isinstance(value, fraction)) {
    throw nb::type_error("expected an int or a fractions.Fraction");
  }
  const std::expected<math::Rational, math::Error> out =
      math::Rational::fraction(to_integer(value.attr("numerator")), to_integer(value.attr("denominator")));
  if (!out.has_value()) { // a Fraction's subclass can say its denominator is 0
    throw nb::value_error(out.error().message.c_str());
  }
  return *out;
}

nb::object from_rational(const math::Rational &value) {
  return nb::module_::import_("fractions")
      .attr("Fraction")(from_integer(value.numerator()), from_integer(value.denominator()));
}

nb::object error_value(const math::Error &error) {
  switch (error.code) {
  case math::ErrorCode::misuse:
    throw nb::value_error(error.message.c_str());
  case math::ErrorCode::internal:
    throw std::runtime_error("marble_math internal error: " + error.message);
  case math::ErrorCode::budget_exceeded:
  case math::ErrorCode::parse:
  case math::ErrorCode::domain:
    return nb::cast(error, nb::rv_policy::copy);
  }
  throw std::runtime_error("marble_math: an unknown error code");
}

void check_internal(const math::Context &ctx) {
  if (ctx.internal_error().has_value()) {
    throw std::runtime_error("marble_math internal error: " + ctx.internal_error()->message);
  }
}

} // namespace marble::bindings
