// marble_quantum._native.math: formulas: Formulas, an arena of formula trees that knows no domain, and
// Formula; and the questions a Context answers about them: the program's declarations, canonical forms, equality,
// reads, structural views and intervals.

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "Math.h"
#include "PyPoly.h"
#include "marble/math/Canonical.h"
#include "marble/math/Formula.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/Interval.h"
#include "marble/math/Views.h"

namespace marble::bindings {
namespace {

using math::Context;
using math::ExprId;
using math::Formulas;

// A formula of an arena, holding the Python Formulas alive.
struct Formula {
  nb::object owner;
  Formulas *formulas = nullptr;
  ExprId id;

  [[nodiscard]] const math::Formula &node() const { return math::node(*formulas, id); }
};

Formula wrap_formula(nb::handle owner, ExprId id) {
  return Formula{.owner = nb::borrow(owner), .formulas = &nb::cast<Formulas &>(owner), .id = id};
}

nb::object wrapped_formula(nb::handle owner, std::expected<ExprId, math::Error> value) {
  return result(std::move(value), [&](ExprId id) { return nb::cast(wrap_formula(owner, id)); });
}

nb::list listed(const Formula &of, const std::vector<ExprId> &ids) {
  nb::list out;
  for (const ExprId id : ids) {
    out.append(wrap_formula(of.owner, id));
  }
  return out;
}

ExprId same_arena(const Formula &a, const Formula &b) {
  if (a.formulas != b.formulas) {
    throw nb::value_error("these formulas belong to two arenas");
  }
  return b.id;
}

math::Sort sort_named(std::string_view name) {
  if (name == "index") {
    return math::Sort::index;
  }
  if (name == "scalar") {
    return math::Sort::scalar;
  }
  throw nb::value_error("a table's sort is 'index' or 'scalar'");
}

std::string_view sort_name(math::Sort sort) {
  return sort == math::Sort::index ? "index" : sort == math::Sort::scalar ? "scalar" : "tuple";
}

void raise_unless(const std::expected<void, math::Error> &done) { // a declaration or its check fails by misuse
  if (!done.has_value()) {
    throw nb::value_error(done.error().message.c_str());
  }
}

void bind_formula_class(const nb::module_ &m) {
  nb::class_<Formulas>(m, "Formulas", "An arena of formula trees, with no domain").def(nb::init<>());
  nb::class_<Formula>(m, "Formula", "A formula tree of an arena, as written")
      .def("__str__", [](const Formula &f) { return math::text(*f.formulas, f.id); })
      .def("__repr__", [](const Formula &f) { return "Formula('" + math::text(*f.formulas, f.id) + "')"; })
      .def("__eq__",
           [](const Formula &a, nb::handle b) {
             return nb::isinstance<Formula>(b) && nb::cast<const Formula &>(b).formulas == a.formulas &&
                    nb::cast<const Formula &>(b).id == a.id;
           })
      .def("__hash__",
           [](const Formula &f) {
             return nb::hash(nb::make_tuple(nb::int_(reinterpret_cast<std::uintptr_t>(f.formulas)), f.id.value()));
           })
      .def_prop_ro("id", [](const Formula &f) { return f.id.value(); })
      .def_prop_ro("formulas", [](const Formula &f) { return f.owner; })
      .def_prop_ro("op", [](const Formula &f) { return std::string(math::name(f.node().op)); })
      .def_prop_ro("sort", [](const Formula &f) { return std::string(sort_name(math::sort(*f.formulas, f.id))); })
      .def_prop_ro("args", [](const Formula &f) { return listed(f, f.node().args); })
      .def_prop_ro("name", [](const Formula &f) { return f.node().name; })
      .def_prop_ro("bound", [](const Formula &f) { return f.node().bound; })
      .def_prop_ro("path", [](const Formula &f) { return f.node().path; })
      .def_prop_ro("number", [](const Formula &f) { return from_rational(f.node().number); })
      .def_prop_ro("shape", [](const Formula &f) { return listed(f, f.node().shape); })
      .def("unfold", [](const Formula &f) { return wrapped_formula(f.owner, math::unfold(*f.formulas, f.id)); });
}

// The questions a Context answers about formulas.
void bind_questions(nb::module_ &m) {
  m.def(
      "canonical",
      [](nb::handle context, const Formula &f, nb::handle scope) {
        Context &ctx = context_of(context);
        return wrapped(context, math::canonical(ctx, *f.formulas, f.id, scope_of(ctx, scope)));
      },
      nb::arg("context"), nb::arg("formula"), nb::arg("scope") = nb::none());
  m.def(
      "formula_equal",
      [](nb::handle context, const Formula &a, const Formula &b, nb::handle scope) {
        Context &ctx = context_of(context);
        return result(math::equal(ctx, *a.formulas, a.id, same_arena(a, b), scope_of(ctx, scope)),
                      [](bool same) { return nb::bool_(same); });
      },
      nb::arg("context"), nb::arg("a"), nb::arg("b"), nb::arg("scope") = nb::none());
  m.def(
      "reads",
      [](nb::handle context, const Formula &f, nb::handle scope) {
        Context &ctx = context_of(context);
        return result(math::reads(ctx, *f.formulas, f.id, scope_of(ctx, scope)),
                      [](const std::vector<math::Axis> &axes) {
                        nb::list out;
                        for (const math::Axis &axis : axes) {
                          out.append(nb::make_tuple(axis.name, nb::tuple(nb::cast(axis.path))));
                        }
                        return nb::object(out);
                      });
      },
      nb::arg("context"), nb::arg("formula"), nb::arg("scope") = nb::none());
  m.def(
      "reading",
      [](nb::handle context, const Formula &f, std::string_view row, std::string_view column, nb::handle scope) {
        Context &ctx = context_of(context);
        return result(math::reading(ctx, *f.formulas, f.id, row, column, scope_of(ctx, scope)), [](math::Reading r) {
          static constexpr std::array<const char *, 4> kNames = {"closed", "row_only", "column_only", "mixed"};
          return nb::object(nb::str(kNames.at(static_cast<std::size_t>(r))));
        });
      },
      nb::arg("context"), nb::arg("formula"), nb::arg("row"), nb::arg("column"), nb::arg("scope") = nb::none());
  m.def(
      "interval",
      [](nb::handle context, const Formula &f, nb::handle scope) {
        Context &ctx = context_of(context);
        return result(math::interval(ctx, *f.formulas, f.id, scope_of(ctx, scope)),
                      [&](const std::optional<math::Interval> &r) {
                        return r.has_value() ? nb::object(nb::make_tuple(wrap(context, r->lo), wrap(context, r->hi)))
                                             : nb::none();
                      });
      },
      nb::arg("context"), nb::arg("formula"), nb::arg("scope") = nb::none(),
      "The range [lo, hi] of an index formula as two Polys, or None when unknown");
  m.def(
      "interval_forms",
      [](nb::handle context, const Formula &f, nb::handle scope) {
        Context &ctx = context_of(context);
        return result(
            math::interval(ctx, *f.formulas, f.id, scope_of(ctx, scope)), [&](const std::optional<math::Interval> &r) {
              if (!r.has_value()) {
                return nb::object(nb::none());
              }
              const auto end = [&](math::Bound which) { // the kept form, as interval() made it, else None
                const std::optional<math::ExprId> form = which == math::Bound::lo ? r->lo_form : r->hi_form;
                return form.has_value()
                           ? nb::object(nb::cast(Formula{.owner = f.owner, .formulas = f.formulas, .id = *form}))
                           : nb::object(nb::none());
              };
              return nb::object(nb::make_tuple(end(math::Bound::lo), end(math::Bound::hi)));
            });
      },
      nb::arg("context"), nb::arg("formula"), nb::arg("scope") = nb::none(),
      "The ends' written forms (X.4), as interval() kept them, each None where the end has none; None if unknown");
  m.def(
      "components",
      [](nb::handle context, const Formula &f, nb::handle scope) {
        Context &ctx = context_of(context);
        return result(math::components(ctx, *f.formulas, f.id, scope_of(ctx, scope)),
                      [&](const std::vector<std::vector<ExprId>> &groups) {
                        nb::list out;
                        for (const std::vector<ExprId> &units : groups) {
                          out.append(listed(f, units));
                        }
                        return nb::object(out);
                      });
      },
      nb::arg("context"), nb::arg("formula"), nb::arg("scope") = nb::none(),
      "The exponential split's groups, each a list of its units (Views.h)");
  m.def(
      "check_declared",
      [](nb::handle context, const Formula &f) {
        raise_unless(math::check_declared(context_of(context), *f.formulas, f.id));
      },
      nb::arg("context"), nb::arg("formula"), "Raises ValueError naming a const or table the Context does not declare");
}

} // namespace

void bind_formula(nb::module_ &m) {
  m.def("formula_precedence", &math::formula_precedence);
  m.def("is_exact_one", [](const Formula &f) { return math::is_exact_one(*f.formulas, f.id); });
  bind_formula_class(m);
  bind_questions(m);
  m.def(
      "parse_formula",
      [](nb::handle formulas, std::string_view text, const math::Budget &budget) {
        return wrapped_formula(formulas, math::parse_formula(nb::cast<Formulas &>(formulas), text, budget));
      },
      nb::arg("formulas"), nb::arg("text"), nb::arg("budget") = math::Budget{},
      "Reads a formula's text into an arena: a Formula, or an Error");
  m.def(
      "declare_table",
      [](nb::handle context, std::string name, std::string_view sort, const std::vector<nb::object> &shape,
         const std::vector<nb::object> &entries) {
        Context &ctx = context_of(context);
        raise_unless(math::declare_table(ctx, math::Table{.name = std::move(name),
                                                          .sort = sort_named(sort),
                                                          .shape = operands_of(ctx, shape),
                                                          .entries = operands_of(ctx, entries)}));
      },
      nb::arg("context"), nb::arg("name"), nb::arg("sort"), nb::arg("shape"),
      nb::arg("entries") = std::vector<nb::object>{});
  m.def("declare_const", [](nb::handle context, std::string_view name) {
    raise_unless(math::declare_const(context_of(context), name));
  });
  m.def(
      "width",
      [](const Poly &lo, const Poly &hi) {
        return result(math::width(*lo.ctx, math::Interval{.lo = lo.id, .hi = own(*lo.ctx, hi)}),
                      [&](const std::optional<math::PolyId> &w) {
                        return w.has_value() ? nb::object(nb::cast(wrap(lo.owner, *w))) : nb::none();
                      });
      },
      nb::arg("lo"), nb::arg("hi"));
  m.def("factors", [](const Formula &f) {
    return result(math::factors(*f.formulas, f.id),
                  [&](const std::vector<ExprId> &ids) { return nb::object(listed(f, ids)); });
  });
  m.def("summands", [](const Formula &f) {
    return result(math::summands(*f.formulas, f.id),
                  [&](const std::vector<ExprId> &ids) { return nb::object(listed(f, ids)); });
  });
  m.def(
      "text_size",
      [](const Formula &f) {
        const math::TextSize size = math::text_size(*f.formulas, f.id);
        const std::optional<std::string> tree = size.tree.decimal();
        return std::pair{tree ? nb::steal(PyLong_FromString(tree->c_str(), nullptr, 10)) : nb::none(), size.dag};
      },
      "The formula's text size counted on its graph: (its tree's nodes, exactly, None past 2^128; its distinct nodes)");
}

} // namespace marble::bindings
