// marble_quantum._native.math: numbers, the denotation's Index operations, errors and budgets.

#include <cstdint>
#include <format>

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string_view.h>

#include "Convert.h"
#include "Math.h"
#include "marble/math/BudgetKnobs.h"
#include "marble/math/BudgetMessages.h"
#include "marble/math/Denotation.h"

namespace marble::bindings {
namespace {

using math::Integer;

// An operation of the denotation on Python ints, returning an int or, over the budget, an Error.
template <class F> nb::object checked_integer(F &&operation) {
  return result(operation(), [](const Integer &value) { return from_integer(value); });
}

} // namespace

void bind_numbers(nb::module_ &m) {
  nb::enum_<math::ErrorCode>(m, "ErrorCode")
      .value("budget_exceeded", math::ErrorCode::budget_exceeded)
      .value("parse", math::ErrorCode::parse)
      .value("domain", math::ErrorCode::domain)
      .value("misuse", math::ErrorCode::misuse)
      .value("internal", math::ErrorCode::internal);

  nb::class_<math::Error>(m, "Error", "A failure returned as a value: budget_exceeded, parse or domain")
      .def_ro("code", &math::Error::code)
      .def_ro("message", &math::Error::message)
      .def_ro("offset", &math::Error::offset)
      .def_prop_ro(
          "kind",
          [](const math::Error &e) -> std::optional<std::string> {
            const std::optional<math::RefusalKind> kind = e.kind();
            return kind.has_value() ? std::optional(std::string(math::name(*kind))) : std::nullopt;
          },
          "A refusal's kind: 'out of a resource', 'undecided' or 'outside a target'; None for any other error")
      .def_prop_ro(
          "resource",
          [](const math::Error &e) -> std::optional<std::string> {
            const std::optional<math::Resource> &resource = e.resource();
            return resource.has_value() ? std::optional(resource->name) : std::nullopt;
          },
          "For a refusal out of a resource, its name: a Budget entry or a fixed cap")
      .def_prop_ro(
          "used",
          [](const math::Error &e) -> std::optional<std::uint64_t> {
            const std::optional<math::Resource> &resource = e.resource();
            return resource.has_value() ? resource->used : std::nullopt;
          },
          "The amount of the resource the operation needed, where it is known")
      .def_prop_ro(
          "allowed",
          [](const math::Error &e) -> std::optional<std::uint64_t> {
            const std::optional<math::Resource> &resource = e.resource();
            return resource.has_value() ? std::optional(resource->allowed) : std::nullopt;
          },
          "The amount of the resource allowed")
      .def_prop_ro(
          "site", [](const math::Error &e) { return std::string(e.site()); },
          "A refusal's site, its row in tests/ledger/refusal_sites.tsv")
      .def("__repr__", [](const math::Error &e) {
        return "Error(" + std::string(math::name(e.code)) + ", " +
               nb::cast<std::string>(nb::repr(nb::str(e.message.c_str()))) + ")";
      });

  m.def("_use_python_budget_messages", &math::use_python_budget_messages);
  m.def("budget_maximum", &math::budget_maximum, nb::arg("field"));
  m.def(
      "budget_advice",
      [](std::string_view field, std::uint64_t allowed, const std::optional<std::string> &need) {
        return math::BudgetRemedy::forSetting(field, allowed, need.value_or("")).advice();
      },
      nb::arg("field"), nb::arg("allowed"), nb::arg("need"));
  nb::class_<math::Budget> budget(m, "Budget", "The limits of one compilation");
  const auto assign = [](math::Budget &limits, const math::BudgetKnob &field, std::string_view text,
                         std::string_view prefix) {
    if (const auto set = math::set_budget_knob(limits, field, text); !set) {
      throw nb::value_error(std::format("{}{}", prefix, set.error()).c_str());
    }
  };
  const auto integerText = [](nb::handle value) {
    return PyIndex_Check(value.ptr()) != 0 ? to_integer(value).text() : std::string{};
  };
  const auto findField = [](std::string_view name) -> const math::BudgetKnob & {
    if (const math::BudgetKnob *field = math::find_budget_knob(name)) {
      return *field;
    }
    if (const auto removed = math::removed_budget_option(name); !removed.empty()) {
      throw nb::type_error(removed.c_str());
    }
    throw nb::type_error(std::format("unknown Budget field '{}'", name).c_str());
  };
  budget.def("__init__", [assign, integerText, findField](math::Budget *self, const nb::kwargs &values) {
    math::Budget limits;
    for (const auto &[key, value] : values) {
      const auto &field = findField(nb::cast<std::string_view>(key));
      assign(limits, field, integerText(value), "Budget.");
    }
    new (self) math::Budget(limits);
  });
  m.def("_set_budget_option", [assign, findField](math::Budget &limits, std::string_view name, std::string_view text) {
    assign(limits, findField(name), text, "--budget ");
  });
  m.def("_removed_budget_option", &math::removed_budget_option);
  m.def("budget_knobs", [] {
    nb::list fields;
    for (const math::BudgetKnob &field : math::budgetKnobs)
      fields.append(nb::make_tuple(field.name, field.initial, field.maximum, field.unit, field.outcome));
    return fields;
  });
  for (const auto &field : math::budgetKnobs)
    budget.def_prop_rw(
        field.name, [field](const math::Budget &limits) { return field.value(limits); },
        [assign, field, integerText](math::Budget &limits, nb::handle value) {
          assign(limits, field, integerText(value), "Budget.");
        });

  nb::class_<Integer>(m, "Integer", "An element of Z (FLINT's fmpz)")
      .def("__init__", [](Integer *self, nb::handle value) { new (self) Integer(to_integer(value)); })
      .def("__int__", [](const Integer &a) { return from_integer(a); })
      .def("__index__", [](const Integer &a) { return from_integer(a); })
      .def("__str__", &Integer::text)
      .def("__repr__", [](const Integer &a) { return "Integer(" + a.text() + ")"; })
      .def("__eq__", [](const Integer &a, const Integer &b) { return a == b; })
      .def("__hash__", [](const Integer &a) { return nb::hash(from_integer(a)); })
      .def("to_double", &Integer::to_double);

  nb::class_<math::Rational>(m, "Rational", "An element of Q (FLINT's fmpq), reduced")
      .def("__init__", [](math::Rational *self, nb::handle value) { new (self) math::Rational(to_rational(value)); })
      .def("as_fraction", [](const math::Rational &a) { return from_rational(a); })
      .def("__str__", &math::Rational::text)
      .def("__repr__", [](const math::Rational &a) { return "Rational(" + a.text() + ")"; })
      .def("__eq__", [](const math::Rational &a, const math::Rational &b) { return a == b; })
      .def("__hash__", [](const math::Rational &a) { return nb::hash(from_rational(a)); })
      .def("to_double", &math::Rational::to_double);

  m.def(
      "prime_factors",
      [](nb::handle value, const math::Budget &budget) {
        return result(math::prime_factors(to_integer(value), budget), [](const std::vector<math::PrimePower> &factors) {
          nb::list out;
          for (const math::PrimePower &f : factors) {
            out.append(nb::make_tuple(from_integer(f.prime), f.exponent));
          }
          return nb::object(out);
        });
      },
      nb::arg("n"), nb::arg("budget") = math::Budget{},
      "The primes of an integer >= 2 as (prime, exponent), by marble_math's bounded factoring; an Error past its "
      "limits");

  const auto binary = [](Integer (*op)(const Integer &, const Integer &)) {
    return [op](nb::handle a, nb::handle b) { return from_integer(op(to_integer(a), to_integer(b))); };
  };
  nb::module_ d = m.def_submodule("denotation", "The denotation's Index operations, on Python ints");
  d.def("div", binary(&math::denotation::div), "floor(a / b); a div 0 = 0");
  d.def("mod", binary(&math::denotation::mod), "the remainder with the divisor's sign; a mod 0 = a");
  d.def("bit_xor", binary(&math::denotation::bit_xor), "XOR on two's complement");
  d.def("bit_and", binary(&math::denotation::bit_and), "AND on two's complement");
  d.def(
      "parity", [](nb::handle a) { return from_integer(math::denotation::parity(to_integer(a))); },
      "the number of 1 bits of |a|, mod 2");
  d.def(
      "shl",
      [](nb::handle a, nb::handle k, const math::Budget &budget) {
        return checked_integer([&] { return math::denotation::shl(to_integer(a), to_integer(k), budget); });
      },
      nb::arg("a"), nb::arg("k"), nb::arg("budget") = math::Budget{});
  d.def(
      "shr",
      [](nb::handle a, nb::handle k, const math::Budget &budget) {
        return checked_integer([&] { return math::denotation::shr(to_integer(a), to_integer(k), budget); });
      },
      nb::arg("a"), nb::arg("k"), nb::arg("budget") = math::Budget{});
  d.def(
      "pow",
      [](nb::handle a, nb::handle e, const math::Budget &budget) {
        return checked_integer([&] { return math::denotation::pow(to_integer(a), to_integer(e), budget); });
      },
      nb::arg("a"), nb::arg("e"), nb::arg("budget") = math::Budget{});
}

} // namespace marble::bindings
