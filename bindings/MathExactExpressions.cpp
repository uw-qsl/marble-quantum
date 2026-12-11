// A closed value, for example sqrt(2), keeps its expression arena alive through its Python owner.
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "Convert.h"
#include "Math.h"
#include "marble/math/ExactMatrixProduct.h"
#include "marble/math/ExactValueQueries.h"
#include "marble/math/Sign.h"

namespace marble::bindings {
namespace {

using math::ExactExprs;
using math::XId;

struct ExactExpressions {
  explicit ExactExpressions(const math::Budget &budget)
      : context(math::Domain{}, budget), expressions(context, formulas) {}
  math::Context context;
  math::Formulas formulas;
  ExactExprs expressions;
};

[[noreturn]] void raise_failure(const math::Error &failure) {
  const nb::object type = nb::module_::import_("marble_quantum._native.math").attr("EvaluationError");
  PyErr_SetObject(type.ptr(), error_value(failure).ptr());
  throw nb::python_error();
}

void check(const ExactExprs &expressions) {
  if (const auto &failure = math::expression_refusal(expressions)) {
    raise_failure(*failure);
  }
}

template <class T> T checked(ExactExprs &expressions, std::expected<T, math::Error> answer) {
  check(expressions);
  if (!answer) {
    raise_failure(answer.error());
  }
  return *std::move(answer);
}

struct ExactExpression {
  nb::object owner;
  ExactExprs &expressions;
  XId id;

  [[nodiscard]] ExactExpression wrap(XId value) const {
    check(expressions);
    return {.owner = owner, .expressions = expressions, .id = value};
  }

  [[nodiscard]] XId operand(const ExactExpression &other) const {
    if (&other.expressions != &expressions) {
      throw nb::value_error("these exact expressions belong to different arenas");
    }
    return other.id;
  }

  [[nodiscard]] math::Tri truth(math::Truth answer) const {
    check(expressions);
    if (answer == math::Truth::unknown) {
      return math::Tri::unknown;
    }
    return answer == math::Truth::yes ? math::Tri::true_ : math::Tri::false_;
  }
};

ExactExpression leaf(nb::handle owner, ExactExprs &expressions, XId value) {
  check(expressions);
  return {.owner = nb::borrow(owner), .expressions = expressions, .id = value};
}

std::vector<XId> read_entries(const ExactExpressions &arena, const nb::iterable &items) {
  std::vector<XId> entries;
  for (const nb::handle item : items) {
    const auto &value = nb::cast<const ExactExpression &>(item);
    if (&value.expressions != &arena.expressions) {
      throw nb::value_error("these exact expressions belong to different arenas");
    }
    entries.push_back(value.id);
  }
  return entries;
}

math::ExpressionMatrix read_matrix(const ExactExpressions &arena, const nb::list &rows) {
  math::ExpressionMatrix matrix;
  for (const nb::handle row : rows) {
    matrix.push_back(read_entries(arena, nb::cast<nb::iterable>(row)));
  }
  return matrix;
}

nb::list matrix_product(nb::handle self, const nb::list &left, const nb::list &right) {
  auto &arena = nb::cast<ExactExpressions &>(self);
  const auto product = checked(
      arena.expressions, math::matrix_product(arena.expressions, read_matrix(arena, left), read_matrix(arena, right)));
  ankerl::unordered_dense::map<std::uint32_t, nb::object> values;
  nb::list rows;
  for (const auto &row : product) {
    nb::list cells;
    for (const XId entry : row) {
      auto [found, inserted] = values.try_emplace(entry.value);
      if (inserted) {
        found->second = nb::cast(leaf(self, arena.expressions, entry));
      }
      cells.append(found->second);
    }
    rows.append(cells);
  }
  return rows;
}

// The name of an expression's operation, as `ExactExpression.node()` gives it.
std::string_view operation_name(math::XOp op) {
  using math::XOp;
  switch (op) {
  case XOp::number:
    return "number";
  case XOp::size:
    return "size";
  case XOp::scalar:
    return "scalar";
  case XOp::pi:
    return "pi";
  case XOp::root:
    return "root";
  case XOp::add:
    return "add";
  case XOp::mul:
    return "mul";
  case XOp::quotient:
    return "quotient";
  case XOp::max:
    return "max";
  case XOp::abs:
    return "abs";
  case XOp::sqrt:
    return "sqrt";
  case XOp::pow:
    return "pow";
  case XOp::acos:
    return "acos";
  case XOp::atan:
    return "atan";
  case XOp::cos:
    return "cos";
  case XOp::sin:
    return "sin";
  case XOp::exp:
    return "exp";
  case XOp::log:
    return "log";
  case XOp::conj:
    return "conj";
  case XOp::arg:
    return "arg";
  case XOp::width:
    return "width";
  case XOp::tz:
    return "tz";
  case XOp::mod:
    return "mod";
  case XOp::popcount:
    return "popcount";
  case XOp::tcount:
    return "tcount";
  case XOp::rcount:
    return "rcount";
  case XOp::positive:
    return "positive";
  case XOp::call:
    return "call";
  case XOp::found:
    return "found";
  case XOp::algebraic:
    return "algebraic";
  }
  std::unreachable();
}

std::optional<int> as_supported_precision(nb::handle request) {
  const auto digits = to_integer(request);
  if (digits.sign() <= 0) {
    throw nb::value_error("choose at least one significant digit");
  }
  return digits.as_natural_at_most(std::numeric_limits<int>::max());
}

} // namespace

void bind_exact_expressions(nb::module_ &m) {
  m.attr("EvaluationError") =
      nb::steal(PyErr_NewException("marble_quantum._native.math.EvaluationError", PyExc_Exception, nullptr));
  m.def("require_decision", [](math::Tri answer) {
    if (answer == math::Tri::unknown) {
      raise_failure(math::refuse_undecided("math.undecided-number", "the exact comparison is undecided").error());
    }
    return answer == math::Tri::true_;
  });
  using Value = ExactExpression;
  nb::class_<ExactExpressions>(m, "ExactExpressions")
      .def(nb::init<const math::Budget &>(), nb::arg("budget") = math::Budget{})
      .def_prop_ro("work_spent", [](const ExactExpressions &arena) { return arena.context.work_spent(); })
      .def(
          "adopt",
          [](nb::handle self, const ExactExpression &value) {
            auto &arena = nb::cast<ExactExpressions &>(self);
            if (&value.expressions == &arena.expressions) {
              return leaf(self, arena.expressions, value.id);
            }
            return leaf(self, arena.expressions,
                        checked(arena.expressions, arena.expressions.adopt(value.expressions, value.id)));
          },
          nb::arg("value"),
          "An expression of another arena made in this one, its graph copied node by node (no text in between), each "
          "shared node once")
      .def("matrix_product", &matrix_product)
      .def("sum",
           [](nb::handle self, const nb::iterable &terms) {
             auto &arena = nb::cast<ExactExpressions &>(self);
             return leaf(self, arena.expressions, arena.expressions.add(read_entries(arena, terms)));
           })
      .def("number",
           [](nb::handle self, nb::handle number) {
             auto &x = nb::cast<ExactExpressions &>(self).expressions;
             return leaf(self, x, x.number(to_rational(number)));
           })
      .def("root",
           [](nb::handle self, nb::handle turns) {
             auto &x = nb::cast<ExactExpressions &>(self).expressions;
             return leaf(self, x, x.root(to_rational(turns)));
           })
      .def("pi",
           [](nb::handle self) {
             auto &x = nb::cast<ExactExpressions &>(self).expressions;
             return leaf(self, x, x.pi());
           })
      .def(
          "parse",
          [](nb::handle self, std::string_view text) {
            auto &x = nb::cast<ExactExpressions &>(self).expressions;
            return leaf(self, x, checked(x, x.parse(text)));
          },
          nb::arg("text"),
          "A closed expression read from its text, as `text()` writes it: it reads back as itself, within the "
          "reader's limit on nesting")
      .def("imag", [](nb::handle self) {
        auto &x = nb::cast<ExactExpressions &>(self).expressions;
        return leaf(self, x, x.imag());
      });

  nb::class_<Value>(m, "ExactExpression")
      .def("__add__", [](const Value &a, const Value &b) { return a.wrap(a.expressions.add(a.id, a.operand(b))); })
      .def("__sub__", [](const Value &a, const Value &b) { return a.wrap(a.expressions.sub(a.id, a.operand(b))); })
      .def("__mul__", [](const Value &a, const Value &b) { return a.wrap(a.expressions.mul(a.id, a.operand(b))); })
      .def("__truediv__",
           [](const Value &a, const Value &b) { return a.wrap(a.expressions.quotient(a.id, a.operand(b))); })
      .def("power", [](const Value &a, const Value &b) { return a.wrap(a.expressions.pow_open(a.id, a.operand(b))); })
      .def("__neg__", [](const Value &a) { return a.wrap(a.expressions.neg(a.id)); })
      .def("sqrt", [](const Value &a) { return a.wrap(a.expressions.sqrt(a.id)); })
      .def("exp", [](const Value &a) { return a.wrap(a.expressions.exp(a.id)); })
      .def("log", [](const Value &a) { return a.wrap(a.expressions.log(a.id)); })
      .def("conjugate", [](const Value &a) { return a.wrap(a.expressions.conj(a.id)); })
      .def("parts",
           [](const Value &a) -> nb::object {
             const auto parts = a.expressions.parts(a.id);
             check(a.expressions);
             return parts ? nb::object(nb::make_tuple(a.wrap(parts->first), a.wrap(parts->second))) : nb::none();
           })
      .def("rational",
           [](const Value &a) {
             const auto rational = a.expressions.rational(a.id);
             return rational ? from_rational(*rational) : nb::none();
           })
      .def("is_zero", [](const Value &a) { return a.truth(a.expressions.is_zero(a.id)); })
      .def(
          "pi_multiple",
          [](const Value &a) {
            const math::ExactExprs::PiMultiple exact = a.expressions.pi_multiple_of(a.id);
            const math::Tri holds = a.truth(exact.holds);
            return nb::make_tuple(holds, exact.holds == math::Truth::yes ? from_rational(exact.multiple) : nb::none());
          },
          "Whether a real angle is exactly r times pi with r rational, and r (ExactExprs::pi_multiple_of): (Tri, "
          "Fraction or None)")
      .def("equals", [](const Value &a, const Value &b) { return a.truth(a.expressions.equals(a.id, a.operand(b))); })
      .def("real_less",
           [](const Value &a, const Value &b) {
             auto &x = a.expressions;
             const XId right = a.operand(b);
             const XId realLeft = checked(x, math::real_part(x, a.id));
             const XId realRight = checked(x, math::real_part(x, right));
             return a.truth(x.less(realLeft, realRight));
           })
      .def("as_integer",
           [](const Value &a) {
             const auto integer = checked(a.expressions, math::as_integer(a.expressions, a.id, math::Powers::open));
             return integer ? from_integer(*integer) : nb::none();
           })
      .def("floor_of_real",
           [](const Value &a) {
             return from_integer(checked(a.expressions, math::floor_of_real(a.expressions, a.id, math::Powers::open)));
           })
      .def_prop_ro(
          "arena", [](const Value &a) { return a.owner; }, "The arena that holds this expression")
      .def(
          "node",
          [](const Value &a) {
            const auto &node = a.expressions.node(a.id);
            nb::list operands;
            for (const XId operand : node.args) {
              operands.append(a.wrap(operand));
            }
            const bool numbered = node.op == math::XOp::number || node.op == math::XOp::root;
            return nb::make_tuple(nb::str(operation_name(node.op).data(), operation_name(node.op).size()), operands,
                                  numbered ? from_rational(node.number) : nb::none(), a.id.value);
          },
          "Its node: the operation's name, its operands, the number of a number or a root (exp(2 pi i r): r), and the "
          "node's id in its arena (shared operands have one id)")
      .def(
          "nearest",
          [](const Value &a) -> nb::object {
            const std::optional<double> near = a.expressions.nearest(a.id);
            check(a.expressions);
            return near ? nb::cast(*near) : nb::none();
          },
          "The nearest double of a real value, correctly rounded (ties to even); None where it is not decided real "
          "or its double would be infinite")
      .def("text", [](const Value &a) { return a.expressions.text(a.id); })
      .def("shared_text",
           [](const Value &a) { return checked(a.expressions, math::exact_shared_text(a.expressions, a.id)); })
      .def("as_certified_decimal",
           [](const Value &a, nb::handle request) {
             const auto digits = as_supported_precision(request);
             if (!digits) {
               return error_value(
                   math::refuse_undecided("math.undecided-number",
                                          "the requested decimal precision is outside the supported range")
                       .error());
             }
             return result(math::certified_decimal(a.expressions, a.id, *digits),
                           [](const auto &text) { return nb::cast(text); });
           })
      .def("display_details",
           [](const Value &value, nb::handle digits) {
             const auto display = checked(
                 value.expressions, math::display_value(value.expressions, value.id, as_supported_precision(digits)));
             return nb::make_tuple(display.text, display.rounded,
                                   display.fallback ? error_value(*display.fallback) : nb::none());
           })
      .def("display", [](const Value &a, nb::handle digits) {
        return checked(a.expressions, math::display_value(a.expressions, a.id, as_supported_precision(digits))).text;
      });
}

} // namespace marble::bindings
