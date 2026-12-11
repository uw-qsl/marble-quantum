// marble_quantum._native.math: Poly, Domain, Tri, Sign and the decider. A Poly keeps its Python Context alive, and
// compares and hashes by its scalar embedding, so an index value and its scalar are one Python value.

#include <string>
#include <string_view>
#include <vector>

#include <nanobind/nanobind.h>

#include "Math.h"
#include "PyPoly.h"
#include "marble/math/BudgetCuts.h"
#include "marble/math/Decide.h"
#include "marble/math/Runs.h"

namespace marble::bindings {
namespace {

using math::Context;
using math::PolyId;

struct PySign {
  math::SignKind kind = math::SignKind::unknown;
  nb::object witness; // a dict {parameter name or $variable: int} for mixed, else None
};

PySign to_python(const Context &ctx, const math::Sign &sign) {
  PySign out{.kind = sign.kind, .witness = nb::none()};
  if (sign.witness.has_value()) {
    nb::dict const witness;
    for (const math::Assignment::Entry &entry : sign.witness->entries()) {
      const math::Symbol &data = ctx.data(entry.symbol);
      const std::string key = data.kind == math::SymbolKind::var ? ctx.text(entry.symbol) : data.name;
      witness[nb::str(key.c_str())] = from_integer(entry.value);
    }
    out.witness = witness;
  }
  return out;
}

// p's scalar embedding, by which values compare and hash: an index value equals its embedding.
PolyId embedding(const Poly &p) {
  const PolyId scalar = p.ctx->to_scalar(p.id);
  check_internal(*p.ctx);
  return scalar;
}

void bind_poly_class(const nb::module_ &m) {
  nb::class_<Poly>(m, "Poly", "A canonical polynomial of a Context")
      .def("__add__",
           [](const Poly &a, nb::handle b) { return wrapped(a.owner, a.ctx->add(a.id, operand_of(*a.ctx, b))); })
      .def("__radd__",
           [](const Poly &a, nb::handle b) { return wrapped(a.owner, a.ctx->add(operand_of(*a.ctx, b), a.id)); })
      .def("__sub__",
           [](const Poly &a, nb::handle b) { return wrapped(a.owner, a.ctx->sub(a.id, operand_of(*a.ctx, b))); })
      .def("__rsub__",
           [](const Poly &a, nb::handle b) { return wrapped(a.owner, a.ctx->sub(operand_of(*a.ctx, b), a.id)); })
      .def("__mul__",
           [](const Poly &a, nb::handle b) { return wrapped(a.owner, a.ctx->mul(a.id, operand_of(*a.ctx, b))); })
      .def("__rmul__",
           [](const Poly &a, nb::handle b) { return wrapped(a.owner, a.ctx->mul(operand_of(*a.ctx, b), a.id)); })
      .def("__neg__", [](const Poly &a) { return wrapped(a.owner, a.ctx->neg(a.id)); })
      .def("scale", [](const Poly &a, nb::handle r) { return wrapped(a.owner, a.ctx->scale(a.id, to_rational(r))); })
      // Values compare by their scalar embeddings, so an index value and its scalar embedding are equal.
      .def("__eq__",
           [](const Poly &a, nb::handle b) {
             return nb::isinstance<Poly>(b) && nb::cast<const Poly &>(b).ctx == a.ctx &&
                    embedding(nb::cast<const Poly &>(b)) == embedding(a);
           })
      .def("__hash__",
           [](const Poly &a) {
             return nb::hash(nb::make_tuple(nb::int_(reinterpret_cast<std::uintptr_t>(a.ctx)), embedding(a).value()));
           })
      .def_prop_ro("sort", [](const Poly &a) { return a.ctx->sort(a.id) == math::Sort::index ? "index" : "scalar"; })
      .def("__str__", [](const Poly &a) { return a.ctx->text(a.id); })
      .def("__repr__", [](const Poly &a) { return "Poly('" + a.ctx->text(a.id) + "')"; })
      .def_prop_ro("id", [](const Poly &a) { return a.id.value(); })
      .def_prop_ro("context", [](const Poly &a) { return a.owner; })
      .def("terms",
           [](const Poly &a) {
             nb::list out;
             for (const math::Term &term : a.ctx->terms(a.id)) {
               nb::list factors;
               for (const math::Factor &factor : a.ctx->factors(term.monomial)) {
                 factors.append(nb::make_tuple(wrap(a.owner, a.ctx->symbol(factor.symbol)), factor.exponent));
               }
               out.append(nb::make_tuple(from_rational(term.coefficient), factors));
             }
             return out;
           })
      // What a one-symbol Poly is, else None: ("param", name), ("var", name, path), ("power", base, exponent) with base
      // an int (a prime) or a parameter's name, ("opaque", operation, arguments, table name).
      .def_prop_ro("symbol",
                   [](const Poly &a) -> nb::object {
                     const std::optional<math::SymbolId> id = a.ctx->as_symbol(a.id);
                     if (!id.has_value()) {
                       return nb::none();
                     }
                     const math::Symbol &data = a.ctx->data(*id);
                     switch (data.kind) {
                     case math::SymbolKind::param:
                       return nb::make_tuple("param", data.name);
                     case math::SymbolKind::var:
                       return nb::make_tuple("var", data.name, data.path);
                     case math::SymbolKind::power: {
                       nb::object base = data.name.empty() ? nb::object(from_integer(data.prime))
                                                           : nb::object(nb::str(data.name.c_str()));
                       return nb::make_tuple("power", base, wrap(a.owner, data.args.front()));
                     }
                     case math::SymbolKind::opaque: {
                       nb::list args;
                       for (const math::PolyId arg : data.args) {
                         args.append(wrap(a.owner, arg));
                       }
                       return nb::make_tuple("opaque", std::string(math::name(data.op)), args, data.name);
                     }
                     }
                     return nb::none();
                   })
      .def(
          "parameter_names",
          [](const Poly &a) {
            const nb::frozenset names;
            if (!names.is_valid()) {
              throw nb::python_error();
            }
            for (const std::string_view name : a.ctx->parameter_names(a.id)) {
              const nb::str key(name.data(), name.size());
              if (PySet_Add(names.ptr(), key.ptr()) < 0) {
                throw nb::python_error();
              }
            }
            return names;
          },
          "The parameter names in this polynomial, including through powers and operation arguments.")
      .def("degree", [](const Poly &a) { return a.ctx->degree(a.id); })
      .def("degree_in", [](const Poly &a, const Poly &s) { return a.ctx->degree_in(a.id, symbol_of(s)); })
      .def("is_constant", [](const Poly &a) { return a.ctx->is_constant(a.id); })
      .def("constant_value",
           [](const Poly &a) -> nb::object {
             const std::optional<math::Rational> c = a.ctx->constant_value(a.id);
             return c.has_value() ? from_rational(*c) : nb::none();
           })
      .def("content", [](const Poly &a) { return from_rational(a.ctx->content(a.id)); })
      .def("is_integral", [](const Poly &a) { return a.ctx->is_integral(a.id); });
}

// Domain, Tri, SignKind and Sign, before the Context methods whose defaults use them.
void bind_decider_types(const nb::module_ &m) {
  nb::class_<math::Domain>(m, "Domain", "Parameters with minima k_p >= 0")
      .def(
          "__init__",
          [](math::Domain *self, std::string_view text) {
            std::expected<math::Domain, math::Error> domain = math::Domain::parse(text);
            if (!domain.has_value()) {
              throw nb::value_error(domain.error().message.c_str());
            }
            new (self) math::Domain(*std::move(domain));
          },
          nb::arg("text") = "")
      .def_static("parse",
                  [](std::string_view text) {
                    return result(math::Domain::parse(text), [](math::Domain d) { return nb::cast(std::move(d)); });
                  })
      .def("require_at_least",
           [](math::Domain &d, std::string_view param, nb::handle value) -> nb::object {
             const std::expected<void, math::Error> out = d.require_at_least(param, to_integer(value));
             return out.has_value() ? nb::none() : error_value(out.error());
           })
      .def("minimum", [](const math::Domain &d, std::string_view param) { return from_integer(d.minimum(param)); })
      .def("text", &math::Domain::text)
      .def("__str__", &math::Domain::text)
      .def("__eq__", [](const math::Domain &a, const math::Domain &b) { return a == b; });

  nb::enum_<math::Tri> tri(m, "Tri", "A three-valued truth value, with no truth value of its own");
  tri.value("false_", math::Tri::false_).value("true_", math::Tri::true_).value("unknown", math::Tri::unknown);
  tri.attr("__bool__") = nb::cpp_function(
      [](nb::handle) -> bool {
        throw nb::type_error("Tri has no truth value: compare it with Tri.true_, Tri.false_ or Tri.unknown");
      },
      nb::is_method());

  nb::enum_<math::SignKind>(m, "SignKind")
      .value("nonneg", math::SignKind::nonneg)
      .value("neg", math::SignKind::neg)
      .value("mixed", math::SignKind::mixed)
      .value("unknown", math::SignKind::unknown);

  nb::class_<PySign>(m, "Sign", "The decider's answer, with a witness {parameter or $variable: value} for mixed")
      .def_ro("kind", &PySign::kind)
      .def_ro("witness", &PySign::witness)
      .def("__repr__", [](const PySign &s) {
        return "Sign(" + std::string(math::name(s.kind)) + ", " + nb::cast<std::string>(nb::repr(s.witness)) + ")";
      });
}

// The decider's functions, after Poly (their default arguments are converted when they are defined).
void bind_decider_functions(nb::module_ &m) {
  // A refusal (a budget cut the decision short) is an Error value, as every operation's.
  // `scope` gives e's variables their extents, {name: [extent, ...]}, as canonical's does.
  m.def(
      "sign",
      [](const Poly &e, nb::handle scope) {
        return result(math::sign(*e.ctx, e.id, scope_of(*e.ctx, scope)),
                      [&](const math::Sign &s) { return nb::cast(to_python(*e.ctx, s)); });
      },
      nb::arg("e"), nb::arg("scope") = nb::none());
  m.def(
      "nonneg",
      [](const Poly &e, nb::handle scope, bool required) {
        const math::BudgetCuts cuts(*e.ctx);
        auto verdict = math::nonneg(*e.ctx, e.id, scope_of(*e.ctx, scope));
        if (required && verdict.has_value()) {
          if (auto error = cuts.refusal(); error.has_value()) {
            verdict = std::unexpected(*std::move(error));
          }
        }
        return result(verdict, [](math::Tri t) { return nb::cast(t); });
      },
      nb::arg("e"), nb::arg("scope") = nb::none(), nb::kw_only(), nb::arg("required") = false);
  m.def(
      "negative_runs",
      [](const Poly &e) {
        return result(math::negative_runs(*e.ctx, e.id), [](const std::optional<std::vector<math::NegativeRun>> &runs) {
          if (!runs.has_value()) {
            return nb::object(nb::none());
          }
          nb::list out;
          for (const math::NegativeRun &run : *runs) {
            out.append(nb::make_tuple(from_integer(run.first),
                                      run.last.has_value() ? from_integer(*run.last) : nb::object(nb::none())));
          }
          return nb::object(out);
        });
      },
      nb::arg("e"),
      "The runs (first, last) of naturals at which e < 0, last None for a run that never ends; None if undecided");
}

} // namespace

void bind_poly(nb::module_ &m) {
  bind_decider_types(m);
  bind_context(m);
  bind_poly_class(m);
  bind_decider_functions(m);
}

} // namespace marble::bindings
