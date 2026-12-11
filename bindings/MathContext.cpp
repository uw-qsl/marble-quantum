// marble_quantum._native.math: the Context, which owns symbols and hash-consed polynomials. An exception raised by a
// Python table callback cannot cross the C++ evaluator, so it is held and re-raised once evaluation returns.

#include <optional>
#include <string>
#include <vector>

#include "Math.h"
#include "PyPoly.h"

namespace marble::bindings {
namespace {

using math::Context;
using math::PolyId;

class PyLookup {
public:
  explicit PyLookup(nb::handle fn) : fn_(fn) {}

  std::expected<math::Rational, math::Error> operator()(std::string_view table, std::span<const math::Integer> index) {
    try {
      nb::list args;
      for (const math::Integer &i : index) {
        args.append(from_integer(i));
      }
      return to_rational(fn_(nb::str(table.data(), table.size()), nb::tuple(args)));
    } catch (nb::python_error &error) {
      pending_.emplace(std::move(error));
    } catch (const std::exception &error) {
      message_ = error.what();
    }
    return math::fail(math::ErrorCode::misuse, "the table callback raised");
  }

  void raise_pending() {
    if (pending_.has_value()) {
      pending_->restore();
      throw nb::python_error();
    }
    if (!message_.empty()) {
      throw nb::type_error(("the table callback: " + message_).c_str());
    }
  }

private:
  nb::handle fn_;
  std::optional<nb::python_error> pending_;
  std::string message_;
};

} // namespace

void bind_context(const nb::module_ &m) {
  nb::class_<Context>(m, "Context", "Owns symbols and polynomials on one domain; values are hash-consed")
      .def(nb::init<math::Domain, const math::Budget &>(), nb::arg("domain") = math::Domain{},
           nb::arg("budget") = math::Budget{}, "A compilation's Context: every operation is charged to its budget")
      .def(
          "__init__",
          [](Context *self, math::Domain domain, Context &sharing) { new (self) Context(std::move(domain), sharing); },
          nb::arg("domain"), nb::kw_only(), nb::arg("sharing"), "A cut's Context: its own domain, `sharing`'s meter")
      .def_prop_ro("budget", &Context::budget)
      .def_prop_ro("work_spent", &Context::work_spent)
      .def_prop_ro("nodes_held", &Context::nodes_held)
      .def_prop_ro("domain", [](const Context &ctx) { return ctx.domain(); })
      .def("param",
           [](nb::handle self, std::string_view name) {
             Context &ctx = context_of(self);
             return wrapped(self, ctx.param(name).transform([&](math::SymbolId s) { return ctx.symbol(s); }));
           })
      .def(
          "var",
          [](nb::handle self, std::string_view name, const std::vector<std::uint32_t> &path) {
            Context &ctx = context_of(self);
            return wrapped(self, ctx.var(name, path).transform([&](math::SymbolId s) { return ctx.symbol(s); }));
          },
          nb::arg("name"), nb::arg("path") = std::vector<std::uint32_t>{})
      .def("constant",
           [](nb::handle self, nb::handle value) { return wrap(self, context_of(self).constant(to_rational(value))); })
      .def(
          "sum",
          [](nb::handle self, const std::vector<nb::object> &parts) {
            Context &ctx = context_of(self);
            const std::vector<PolyId> ids = operands_of(ctx, parts);
            return wrapped(self, ctx.sum(ids));
          },
          nb::arg("parts"))
      .def("power",
           [](nb::handle self, nb::handle base, const Poly &exponent) {
             Context &ctx = context_of(self);
             const math::PowerBase b = nb::isinstance<Poly>(base)
                                           ? math::PowerBase(symbol_of(nb::cast<const Poly &>(base)))
                                           : math::PowerBase(to_integer(base));
             return wrapped(self, ctx.power(b, own(ctx, exponent)));
           })
      .def(
          "opaque",
          [](nb::handle self, std::string_view op, const std::vector<nb::object> &args, std::string_view table) {
            Context &ctx = context_of(self);
            const std::vector<PolyId> ids = operands_of(ctx, args);
            return wrapped(self, ctx.opaque(op_named(op), ids, table));
          },
          nb::arg("op"), nb::arg("args"), nb::arg("table") = "")
      .def("bind",
           [](nb::handle self, std::string_view op, std::string_view variable, const std::vector<nb::object> &extents,
              const Poly &body) {
             Context &ctx = context_of(self);
             const std::vector<PolyId> ids = operands_of(ctx, extents);
             return wrapped(self, ctx.bind(op_named(op), variable, ids, own(ctx, body)));
           })
      .def(
          "pow",
          [](nb::handle self, const Poly &base, std::uint32_t k) {
            Context &ctx = context_of(self);
            return wrapped(self, ctx.pow(own(ctx, base), k));
          },
          nb::arg("base"), nb::arg("k"))
      .def(
          "substitute",
          [](nb::handle self, const Poly &p, const nb::dict &mapping) {
            Context &ctx = context_of(self);
            std::vector<std::pair<math::SymbolId, PolyId>> map;
            for (const auto [key, value] : mapping) {
              map.emplace_back(symbol_of(nb::cast<const Poly &>(key)), operand_of(ctx, value));
            }
            return wrapped(self, ctx.substitute(own(ctx, p), map));
          },
          nb::arg("p"), nb::arg("mapping"))
      .def(
          "evaluate",
          [](nb::handle self, const Poly &p, const nb::dict &values, nb::handle lookup) {
            Context &ctx = context_of(self);
            math::Assignment at;
            for (const auto [key, value] : values) {
              at.set(symbol_of(nb::cast<const Poly &>(key)), to_integer(value));
            }
            PyLookup callback(lookup);
            std::expected<math::Rational, math::Error> out =
                lookup.is_none() ? ctx.evaluate(own(ctx, p), at, {}) : ctx.evaluate(own(ctx, p), at, callback);
            callback.raise_pending();
            return result(std::move(out), [](const math::Rational &r) { return from_rational(r); });
          },
          nb::arg("p"), nb::arg("values"), nb::arg("lookup") = nb::none())
      .def(
          "parse",
          [](nb::handle self, std::string_view text, std::optional<std::string_view> sort) {
            if (sort.has_value() && *sort != "index" && *sort != "scalar") {
              throw nb::value_error("a value's sort is 'index' or 'scalar'");
            }
            std::optional<math::Sort> as;
            if (sort.has_value()) {
              as = *sort == "index" ? math::Sort::index : math::Sort::scalar;
            }
            return wrapped(self, context_of(self).parse(text, as));
          },
          nb::arg("text"), nb::arg("sort") = nb::none())
      .def("compare", [](nb::handle self, const Poly &a, const Poly &b) {
        Context &ctx = context_of(self);
        const std::strong_ordering order = ctx.compare(own(ctx, a), own(ctx, b));
        return order < 0 ? -1 : (order > 0 ? 1 : 0);
      });
}

} // namespace marble::bindings
