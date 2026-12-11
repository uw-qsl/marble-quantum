// Values at eval and compile: a const is read as its value, and a scalar table's lookup as the sum of its entries,
// each under the bracket of its index, so canonical forms and the witness search's exact evaluation see the values.
// At check no value is given and a formula stands for itself.

#include "ObligationsAnalyzer.h"

#include <algorithm>
#include <format>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::obligations {

using math::ExprId;
using math::FormulaOp;

namespace {

// The characters of a const's value a refusal quotes.
constexpr std::size_t kQuotedValue = 40;

using Made = std::expected<ExprId, math::Error>;

Made make(math::Formulas &formulas, math::Formula node, const math::Budget &budget) {
  return math::formula(formulas, std::move(node), budget);
}

// A rational as a Value literal: a decimal (2.0, 0.3) where it has a finite one, else a quotient of integers (1 / 3);
// a number of the scalar sort either way, as a const is a Value. An integer literal is an Index, and a power reads
// its sort (2 ^ (i - 1) is 0 at i = 0, 2.0 ^ (i - 1) is 1/2), so a const's value is never written as one.
Made valueLiteral(math::Formulas &formulas, const math::Rational &value, const math::Budget &budget) {
  Made decimal = make(formulas, math::Formula{.op = FormulaOp::rational, .number = value}, budget);
  if (decimal.has_value() || decimal.error().code != math::ErrorCode::misuse) { // misuse: no finite decimal
    return decimal;
  }
  MARBLE_TRY(
      numerator,
      make(formulas, math::Formula{.op = FormulaOp::integer, .number = math::Rational(value.numerator())}, budget));
  MARBLE_TRY(
      denominator,
      make(formulas, math::Formula{.op = FormulaOp::integer, .number = math::Rational(value.denominator())}, budget));
  return make(formulas, math::Formula{.op = FormulaOp::quotient, .args = {numerator, denominator}}, budget);
}

} // namespace

// The scalar table's lookup as the sum of its entries, each under the bracket of its index.
std::expected<ExprId, math::Error> Analyzer::lookupAsSum(const math::Formula &rebuilt, TableOp op) {
  const math::Budget &budget = dialect_->getBudget();
  std::vector<ExprId> terms;
  std::int64_t k = 0;
  for (const mlir::Attribute entry : op.getEntries()) {
    MARBLE_TRY(at, make(*formulas_, math::Formula{.op = FormulaOp::integer, .number = math::Rational(k++)}, budget));
    MARBLE_TRY(bracket, make(*formulas_, math::Formula{.op = FormulaOp::eq, .args = {rebuilt.args[0], at}}, budget));
    MARBLE_TRY(term, make(*formulas_,
                          math::Formula{.op = FormulaOp::mul, .args = {bracket, mlir::cast<ScalarAttr>(entry).getId()}},
                          budget));
    terms.push_back(term);
  }
  return terms.size() == 1 ? Made(terms[0])
                           : make(*formulas_, math::Formula{.op = FormulaOp::add, .args = terms}, budget);
}

std::expected<ExprId, math::Error> Analyzer::data(ExprId e) {
  if (options_.consts.empty() && !options_.data) {
    return e;
  }
  return Traversal<std::expected<ExprId, math::Error>>::run(marble::visit(&Analyzer::dataStep, this, e));
}

Traversal<std::expected<ExprId, math::Error>> Analyzer::dataStep(ExprId e) {
  if (const auto found = dataMemo_.find(e.value()); found != dataMemo_.end()) {
    co_return found->second;
  }
  const math::Formula f = math::node(*formulas_, e);
  const math::Budget &budget = dialect_->getBudget();
  ExprId out = e;
  if (f.op == FormulaOp::constant && options_.consts.contains(f.name)) {
    out = options_.consts.at(f.name); // its value, a closed formula of the same arena (parseConst)
  } else {
    math::Formula rebuilt = f;
    bool changed = false;
    for (ExprId &arg : rebuilt.args) {
      MARBLE_CO_TRY(replaced, (co_await marble::visit(&Analyzer::dataStep, this, arg)));
      changed = changed || replaced != arg;
      arg = replaced;
    }
    const auto table = tables_.find(f.name);
    bool summed = false;
    if (f.op == FormulaOp::scalar_lookup && options_.data && table != tables_.end() && f.args.size() == 1) {
      TableOp op = mlir::cast<TableOp>(table->second);
      const math::Formula size = math::node(*formulas_, op.getShape().getSizes()[0]);
      if (op.getShape().getSizes().size() == 1 && size.op == FormulaOp::integer &&
          size.number.numerator().as_natural_at_most(std::numeric_limits<std::uint64_t>::max())) {
        MARBLE_CO_ASSIGN_OR_RETURN(out, lookupAsSum(rebuilt, op));
        summed = true;
      }
    }
    if (changed && !summed) {
      MARBLE_CO_ASSIGN_OR_RETURN(out, make(*formulas_, std::move(rebuilt), budget));
    }
  }
  dataMemo_.emplace(e.value(), out);
  co_return out;
}

bool isNumberOperation(FormulaOp op) {
  switch (op) {
  case FormulaOp::integer:
  case FormulaOp::rational:
  case FormulaOp::im:
  case FormulaOp::pi:
  case FormulaOp::add:
  case FormulaOp::sub:
  case FormulaOp::mul:
  case FormulaOp::quotient:
  case FormulaOp::neg:
  case FormulaOp::pow:
  case FormulaOp::exp:
  case FormulaOp::log:
  case FormulaOp::sqrt:
  case FormulaOp::conj:
  case FormulaOp::phase:
    return true;
  case FormulaOp::variable:
  case FormulaOp::param:
  case FormulaOp::constant:
  case FormulaOp::lookup:
  case FormulaOp::scalar_lookup:
  case FormulaOp::tuple:
  case FormulaOp::project:
  case FormulaOp::sum:
  case FormulaOp::prod:
  case FormulaOp::div:
  case FormulaOp::mod:
  case FormulaOp::bit_and:
  case FormulaOp::bit_xor:
  case FormulaOp::shr:
  case FormulaOp::shl:
  case FormulaOp::parity:
  case FormulaOp::eq:
  case FormulaOp::ne:
  case FormulaOp::lt:
  case FormulaOp::le:
  case FormulaOp::gt:
  case FormulaOp::ge:
  case FormulaOp::logical_not:
  case FormulaOp::logical_and:
  case FormulaOp::logical_or:
  case FormulaOp::conditional:
    return false;
  }
  return false;
}

// Read each closed subexpression once. Treat a caller's supplied atoms as leaves, and optionally transform the
// closed expression from its leaves up (the const reader reads each integer literal as a Value).
std::expected<std::optional<ExprId>, math::Error> readClosedNumber(const math::Formulas &formulas, ExprId root,
                                                                   ClosedNumbers &known,
                                                                   AvailableNumberLeaf isAvailableLeaf,
                                                                   ClosedNumberRead read) {
  using Walk = TraversalFrame<ExprId, std::expected<std::optional<ExprId>, math::Error>>;
  return Walk::run(root, [&](ExprId current) -> Walk {
    if (const auto found = known.find(current.value()); found != known.end()) {
      co_return found->second;
    }
    const math::Formula &f = math::node(formulas, current);
    std::optional<ExprId> result;
    if (isAvailableLeaf && isAvailableLeaf(f)) {
      result = current;
    } else if (isNumberOperation(f.op)) {
      llvm::SmallVector<ExprId, 4> values;
      for (const ExprId operand : f.args) {
        MARBLE_CO_TRY(value, (co_await operand));
        if (!value.has_value()) {
          known.try_emplace(current.value(), std::nullopt);
          co_return std::nullopt;
        }
        if (read) {
          values.push_back(*value);
        }
      }
      if (read) {
        MARBLE_CO_TRY(built, read(current, f, values));
        result = built;
      } else {
        result = current;
      }
    }
    known.try_emplace(current.value(), result);
    co_return result;
  });
}

namespace {

// A parsed literal's value. The quotient case keeps exact fractions available without reading the text a second time.
std::expected<std::optional<math::Rational>, std::string> rationalValue(const math::Formulas &formulas, ExprId read,
                                                                        std::string_view name) {
  const math::Formula &f = math::node(formulas, read);
  if (f.op == FormulaOp::integer || f.op == FormulaOp::rational) {
    return f.number;
  }
  if (f.op != FormulaOp::quotient) {
    return std::nullopt;
  }
  const math::Formula &left = math::node(formulas, f.args[0]);
  const math::Formula &right = math::node(formulas, f.args[1]);
  if (left.op != FormulaOp::integer || right.op != FormulaOp::integer) {
    return std::nullopt;
  }
  const auto ratio = math::Rational::fraction(left.number.numerator(), right.number.numerator());
  if (!ratio.has_value()) {
    return std::unexpected(std::format("the value of {} has a zero denominator", name));
  }
  return *ratio;
}

} // namespace

std::expected<ExprId, std::string> parseConst(mlir::MLIRContext &context, std::string_view name,
                                              std::string_view value) {
  MarbleDialect &dialect = MarbleDialect::of(&context);
  math::Formulas &formulas = dialect.formulas();
  const math::Budget &budget = dialect.getBudget();
  // the value as quoted in a message: its first kQuotedValue characters (a value of millions of digits is not echoed
  // whole)
  const std::string quoted = value.size() <= kQuotedValue
                                 ? std::string(value)
                                 : std::format("{}… ({} characters)", value.substr(0, kQuotedValue), value.size());
  const auto unreadable = [&] {
    return std::unexpected(std::format("the value of {} is an exact number: an integer, a fraction n/d, an expression "
                                       "of numbers and the number functions (+, -, *, /, ^, sqrt, exp, log, conj, "
                                       "phase, pi, im), or an exact decimal such as 0.3, not {}",
                                       name, quoted));
  };
  const auto failed = [&](const math::Error &error) {
    return std::unexpected(std::format("the value of {} ({}) is past a budget: {}", name, quoted, error.message));
  };
  // The const argument accepts .5 and 3. in addition to the formula reader's decimal spelling.
  std::string decimal;
  const std::string_view magnitude = value.starts_with('-') ? value.substr(1) : value;
  if (magnitude.size() > 1 && (magnitude.starts_with('.') || magnitude.ends_with('.'))) {
    const auto digits = magnitude.starts_with('.') ? magnitude.substr(1) : magnitude.substr(0, magnitude.size() - 1);
    if (digits.find_first_not_of("0123456789") == std::string_view::npos) {
      decimal = std::string(value);
      if (magnitude.starts_with('.')) {
        decimal.insert(value.size() - magnitude.size(), 1, '0');
      } else {
        decimal.push_back('0');
      }
      value = decimal;
    }
  }
  const auto parsed = math::parse_formula(formulas, value, budget);
  if (!parsed.has_value()) {
    return parsed.error().code == math::ErrorCode::budget_exceeded ? failed(parsed.error()) : unreadable();
  }
  const auto rational = rationalValue(formulas, *parsed, name);
  if (!rational.has_value()) {
    return std::unexpected(rational.error());
  }
  if (rational->has_value()) {
    const Made made = valueLiteral(formulas, **rational, budget);
    return made.has_value() ? std::expected<ExprId, std::string>(*made) : failed(made.error());
  }
  ClosedNumbers known;
  const auto asValues = [&](ExprId current, const math::Formula &f, llvm::ArrayRef<ExprId> operands) -> Made {
    if (f.op == FormulaOp::integer) {
      return valueLiteral(formulas, f.number, budget);
    }
    if (std::ranges::equal(f.args, operands)) {
      return current;
    }
    math::Formula rebuilt = f;
    rebuilt.args.assign(operands.begin(), operands.end());
    return make(formulas, std::move(rebuilt), budget);
  };
  const auto number = readClosedNumber(formulas, *parsed, known, {}, asValues);
  if (!number.has_value()) {
    return failed(number.error());
  }
  if (!number->has_value()) {
    return unreadable();
  }
  const ExprId read = **number;
  // a value that reaches a convention itself is refused, as 1/0 is: the program's own check, on the value alone
  const mlir::FailureOr<Analysis> reached = obligationsOfValue(context, read);
  if (mlir::failed(reached)) {
    return std::unexpected(std::format("the value of {} ({}) cannot be checked", name, quoted));
  }
  // every site decided: a closed value's sites are decided by their exact values, and one left undecided (or cut by a
  // budget) is refused too, since nothing then shows the value keeps clear of the convention
  for (const Obligation &o : reached->obligations) {
    switch (o.state) {
    case State::proved:
      continue;
    case State::witnessed:
      return std::unexpected(
          o.convention == Convention::zeroDenominator
              ? std::format("the value of {} has a zero denominator", name)
              : std::format("the value of {} reaches the convention \"{}\" at {}", name, label(o.convention), o.site));
    case State::refused:
      return std::unexpected(std::format("the value of {} ({}) cannot be checked within its budget at {}: {}", name,
                                         quoted, o.site, o.refusal.has_value() ? o.refusal->message : o.reason));
    case State::undecided:
      return std::unexpected(std::format("the value of {} ({}) may reach the convention \"{}\" at {}: whether {} is "
                                         "not decided exactly",
                                         name, quoted, label(o.convention), o.site, o.requirement));
    }
  }
  return read;
}

std::expected<std::map<std::string, ExprId>, std::string> parseConsts(mlir::MLIRContext &context,
                                                                      std::string_view text) {
  std::map<std::string, ExprId> out;
  std::size_t at = 0;
  while (at < text.size()) {
    // an item ends at a comma outside parentheses: phase(1, 8) is one value
    std::size_t end = at;
    for (int depth = 0; end < text.size() && (text[end] != ',' || depth > 0); ++end) {
      depth += text[end] == '(' ? 1 : text[end] == ')' ? -1 : 0;
    }
    std::string_view item = text.substr(at, end - at);
    at = end + 1;
    while (item.starts_with(' ')) {
      item.remove_prefix(1);
    }
    if (item.empty()) {
      continue;
    }
    const std::size_t equals = item.find('=');
    if (equals == std::string_view::npos) {
      return std::unexpected(std::string("expected name=value, not ") + std::string(item));
    }
    std::string name(item.substr(0, equals));
    while (name.ends_with(' ')) {
      name.pop_back();
    }
    std::expected<ExprId, std::string> value = parseConst(context, name, item.substr(equals + 1));
    if (!value.has_value()) {
      return std::unexpected(value.error());
    }
    out.emplace(std::move(name), *value);
  }
  return out;
}

} // namespace marble::obligations
