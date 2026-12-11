// Printing formulas (Formula.h): the program syntax, with its precedence, so that the text reads back as the
// same tree (FormulaParse.cpp). Each operation's spelling and level are its row's (FormulaOps.def). Bound variables
// are named by their binder's depth in the printed formula: $1 the outermost.

#include <algorithm>
#include <format>
#include <string>
#include <variant>

#include "FormulaArena.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {
namespace {

using detail::OpSyntax;

int level(const Formula &f) {
  if (f.op == FormulaOp::integer || f.op == FormulaOp::rational) {
    return f.number.sign() < 0 ? detail::kUnary : detail::kAtom;
  }
  return detail::info(f.op).level;
}

class Printer {
public:
  Printer(const Formulas *formulas, bool source, const VariableNames *names)
      : formulas_(*formulas), source_(source), names_(names) {}

  std::string out;

  void print(ExprId e, int allowed) {
    (void)Frame::run(Print{.value = e, .allowed = allowed}, [this](Request request) {
      if (const auto *expression = std::get_if<Print>(&request)) {
        return expressionText(*expression);
      }
      if (const auto *bare = std::get_if<Bare>(&request)) {
        return bareText(bare->value);
      }
      if (const auto *condition = std::get_if<Condition>(&request)) {
        return conditionText(*condition);
      }
      return listText(std::get<List>(request).args);
    });
  }

private:
  struct Print {
    ExprId value;
    int allowed;
    bool summand = false;
  };
  struct Bare {
    ExprId value;
  };
  struct Condition {
    ExprId value;
    bool wrap = false;
  };
  struct List {
    std::span<const ExprId> args;
  };
  using Request = std::variant<Print, Bare, Condition, List>;
  using Frame = TraversalFrame<Request, std::monostate>;

  // `e` where levels up to `allowed` stand bare; an operand of + or - (`summand`) also needs parentheses around a chain
  // of * / div mod that holds a div or a mod, which the syntax makes an error there.
  Frame expressionText(Print request) {
    auto [e, allowed, summand] = request;
    e = written(e);
    const bool wrap = level(node(formulas_, e)) > allowed || (summand && follows_division(e));
    out += wrap ? "(" : "";
    co_await Bare{.value = e};
    out += wrap ? ")" : "";
    co_return std::monostate{};
  }

  // In the program's spelling, a number as the program writes it, not as the front end makes it one: 1.0 * x, the
  // conversion of an integer to a number, is x.
  [[nodiscard]] ExprId written(ExprId e) const {
    const Formula &f = node(formulas_, e);
    if (source_ && f.op == FormulaOp::mul && f.args.size() == 2 &&
        node(formulas_, f.args[0]).op == FormulaOp::rational && node(formulas_, f.args[0]).number == Rational(1)) {
      return f.args[1];
    }
    return e;
  }

  // An integer operation's operand as the program writes it: the floor the formula writes of a number operand, x div 1
  // (Formulas.cpp), is x.
  [[nodiscard]] ExprId operand(const Formula &op, ExprId e) const {
    const bool integers = op.op == FormulaOp::bit_and || op.op == FormulaOp::bit_xor || op.op == FormulaOp::shr ||
                          op.op == FormulaOp::shl || op.op == FormulaOp::parity;
    const Formula &f = node(formulas_, e);
    if (source_ && integers && f.op == FormulaOp::div && sort(formulas_, f.args[0]) == Sort::scalar &&
        node(formulas_, f.args[1]).op == FormulaOp::integer && node(formulas_, f.args[1]).number == Rational(1)) {
      return f.args[0];
    }
    return e;
  }

  [[nodiscard]] bool follows_division(ExprId e) const {
    for (const Formula *f = &node(formulas_, e);; f = &node(formulas_, f->args[0])) {
      if (f->op == FormulaOp::div || f->op == FormulaOp::mod) {
        return true;
      }
      if (f->op != FormulaOp::mul && f->op != FormulaOp::quotient) {
        return false;
      }
    }
  }

  Frame listText(std::span<const ExprId> args) {
    for (std::size_t i = 0; i < args.size(); ++i) {
      out += i > 0 ? ", " : "";
      co_await Print{.value = args[i], .allowed = detail::kBinder};
    }
    co_return std::monostate{};
  }

  void variable(const Formula &f) {
    out += source_ ? "" : "$";
    if (f.bound > 0) { // a de Bruijn index: its binder's depth names it; ^ marks one outside the printed formula
      out += source_ ? "_" : "";
      out += f.bound <= depth_ ? std::to_string(depth_ - f.bound + 1) : "^" + std::to_string(f.bound - depth_);
    } else {
      const auto renamed = names_->find(f.name);
      out += renamed == names_->end() ? f.name : renamed->second;
    }
    for (const std::uint32_t component : f.path) {
      out += '.';
      out += std::to_string(component);
    }
  }

  // A bracket's condition: the comparisons, and the connectives with their own precedence (not, and, or).
  Frame conditionText(Condition request) {
    const Formula &f = node(formulas_, request.value);
    const auto connective = [&](ExprId x) {
      const FormulaOp op = node(formulas_, x).op;
      return op == FormulaOp::logical_and || op == FormulaOp::logical_or;
    };
    const std::string_view word = detail::info(f.op).spelling;
    if (request.wrap) {
      out += '(';
    }
    if (f.op == FormulaOp::logical_not) {
      out += word;
      out += ' ';
      co_await Condition{.value = f.args[0], .wrap = connective(f.args[0])};
    } else {
      const bool conjunction = f.op == FormulaOp::logical_and;
      const bool disjunction = f.op == FormulaOp::logical_or;
      if (conjunction || disjunction) {
        co_await Condition{.value = f.args[0],
                           .wrap = conjunction && node(formulas_, f.args[0]).op == FormulaOp::logical_or};
      } else {
        co_await Print{.value = f.args[0], .allowed = detail::kXor};
      }
      out += ' ';
      out += word;
      out += ' ';
      if (conjunction || disjunction) {
        co_await Condition{.value = f.args[1],
                           .wrap = conjunction ? connective(f.args[1])
                                               : node(formulas_, f.args[1]).op == FormulaOp::logical_or};
      } else {
        co_await Print{.value = f.args[1], .allowed = detail::kXor};
      }
    }
    if (request.wrap) {
      out += ')';
    }
    co_return std::monostate{};
  }

  Frame bareText(ExprId e);

  const Formulas &formulas_;
  bool source_ = false; // the program's own spelling (Formula.h, source_text)
  const VariableNames *names_;
  std::uint32_t depth_ = 0; // the binders around the node being printed
};

Printer::Frame Printer::bareText(ExprId e) {
  const Formula &f = node(formulas_, e);
  const detail::OpInfo &row = detail::info(f.op);
  switch (row.syntax) {
  case OpSyntax::infix: // left-associative: the first operand at the operation's level, the others one tighter
    for (std::size_t i = 0; i < f.args.size(); ++i) {
      if (i > 0) {
        out += ' ';
        out += row.spelling;
        out += ' ';
      }
      co_await Print{.value = operand(f, f.args[i]),
                     .allowed = i == 0 ? row.level : row.level - 1,
                     .summand = row.level == detail::kSum};
    }
    co_return std::monostate{};
  case OpSyntax::prefix:
    out += row.spelling;
    co_await Print{.value = f.args[0], .allowed = detail::kUnary};
    co_return std::monostate{};
  case OpSyntax::call:
    out += row.spelling;
    out += '(';
    if (f.op == FormulaOp::parity) {
      co_await Print{.value = operand(f, f.args[0]), .allowed = detail::kBinder};
    } else {
      co_await List{.args = f.args};
    }
    out += ')';
    co_return std::monostate{};
  case OpSyntax::comparison:
  case OpSyntax::connective:
    out += '[';
    co_await Condition{.value = e};
    out += ']';
    co_return std::monostate{};
  case OpSyntax::leaf:
  case OpSyntax::special:
    break;
  }
  const FormulaOp op = f.op; // the leaves and the special rows
  if (op == FormulaOp::variable) {
    variable(f);
    co_return std::monostate{};
  }
  if (op == FormulaOp::integer || op == FormulaOp::rational) {
    out += op == FormulaOp::integer ? f.number.text() : detail::decimal(f.number);
    co_return std::monostate{};
  }
  if (op == FormulaOp::param || op == FormulaOp::constant) {
    out += op == FormulaOp::constant && !source_ ? "@" + f.name : f.name;
    co_return std::monostate{};
  }
  if (op == FormulaOp::pow) { // right-associative, and the exponent may start with a unary minus
    // a number power's integer literal base, 2.0 as the front end writes it, as the program does: 2
    if (const Formula &b = node(formulas_, f.args[0]);
        source_ && b.op == FormulaOp::rational && b.number.is_integer() && b.number.sign() >= 0) {
      out += b.number.text();
    } else {
      co_await Print{.value = f.args[0], .allowed = detail::kAtom};
    }
    out += " ^ ";
    co_await Print{.value = f.args[1], .allowed = detail::kUnary};
    co_return std::monostate{};
  }
  if (op == FormulaOp::tuple) {
    out += '(';
    co_await List{.args = f.args};
    out += ')';
    co_return std::monostate{};
  }
  if (op == FormulaOp::project) {
    co_await Print{.value = f.args[0], .allowed = detail::kAtom};
    out += '.';
    out += std::to_string(f.path[0]);
    co_return std::monostate{};
  }
  if (op == FormulaOp::lookup || op == FormulaOp::scalar_lookup) {
    const bool index = op == FormulaOp::lookup || source_; // the program writes both as t[e]
    out += source_ ? "" : "@";
    out += f.name;
    out += index ? '[' : '{';
    co_await List{.args = f.args};
    out += index ? ']' : '}';
    co_return std::monostate{};
  }
  if (op == FormulaOp::sum || op == FormulaOp::prod) {
    out += row.spelling;
    out += source_ ? " _" : " $";
    out += std::to_string(depth_ + 1);
    out += " : ";
    for (std::size_t i = 0; i < f.shape.size(); ++i) { // outside the binder: an extent reads no variable
      out += i > 0 ? " * " : "";
      out += detail::kRangeWord;
      out += ' ';
      // The reader's size: a literal, a name, or a formula in parentheses (in Range N. 1 a dot ends the shape).
      const Formula &size = node(formulas_, f.shape[i]);
      const bool bare_size = (size.op == FormulaOp::integer && size.number.sign() >= 0) || size.op == FormulaOp::param;
      out += bare_size ? "" : "(";
      co_await Print{.value = f.shape[i], .allowed = bare_size ? detail::kAtom : detail::kXor};
      out += bare_size ? "" : ")";
    }
    out += ". ";
    ++depth_;
    co_await Print{.value = f.args[0], .allowed = detail::kBinder};
    --depth_;
    co_return std::monostate{};
  }
  if (op == FormulaOp::conditional) {
    out += row.spelling;
    out += ' ';
    co_await Condition{.value = f.args[0]};
    out += std::format(" {} ", detail::kThenWord);
    co_await Print{.value = f.args[1], .allowed = detail::kBinder};
    out += std::format(" {} ", detail::kElseWord);
    co_await Print{.value = f.args[2], .allowed = detail::kBinder};
    co_return std::monostate{};
  }
  out += row.spelling; // im and pi
  co_return std::monostate{};
}

} // namespace

namespace {

std::string printed(const Formulas &formulas, ExprId e, const Budget &budget, bool source, const VariableNames &names) {
  if (const TextSize size = text_size(formulas, e); size.tree.exceeds(budget.text_size)) {
    return unprinted(size, budget);
  }
  Printer printer(&formulas, source, &names);
  printer.print(e, detail::kBinder);
  return std::move(printer.out);
}

} // namespace

std::string text(const Formulas &formulas, ExprId e, const Budget &budget) {
  return printed(formulas, e, budget, false, {});
}

std::string source_text(const Formulas &formulas, ExprId e, const Budget &budget, const VariableNames &names) {
  return printed(formulas, e, budget, true, names);
}

} // namespace marble::math
