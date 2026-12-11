// Checks a formula node and gives its sort (Formula.h). Most of this is data: the operation's row of FormulaOps.def
// fixes the number and kind of its arguments and its sort; only the rows marked special have rules written here.

#include <algorithm>
#include <format>

#include "FormulaArena.h"

namespace marble::math::detail {
namespace {

// A finite decimal expansion has a denominator of the form 2^a 5^b.
bool is_decimal(const Rational &q) {
  const Valuation twos = remove_prime(q.denominator(), Integer(2));
  const Valuation fives = remove_prime(twos.rest, Integer(5));
  return fives.rest == Integer(1);
}

class Checker {
public:
  Checker(const Formulas &formulas, const Formula &f) : arena_(formulas.arena()), f_(f), row_(info(f.op)) {}

  std::expected<Sort, Error> sort() {
    MARBLE_RETURN_IF_ERROR(fields());
    const std::uint32_t high = row_.high;
    if (f_.args.size() < row_.low || f_.args.size() > high) {
      return misuse(std::format("takes {} argument(s), not {}",
                                row_.low == high ? std::to_string(row_.low) : std::format("{} or more", row_.low),
                                f_.args.size()));
    }
    const auto all = [&](auto accepts, std::string_view what) -> std::expected<void, Error> {
      if (!std::ranges::all_of(f_.args, accepts)) {
        return misuse(std::format("an argument is not {}", what));
      }
      return {};
    };
    switch (row_.operands) {
    case Operands::index:
      MARBLE_RETURN_IF_ERROR(all([&](ExprId e) { return of(e) == Sort::index; }, "an index formula"));
      break;
    case Operands::number:
      MARBLE_RETURN_IF_ERROR(all([&](ExprId e) { return of(e) != Sort::tuple; }, "a number"));
      break;
    case Operands::bracket:
      MARBLE_RETURN_IF_ERROR(all([&](ExprId e) { return is_bracket(op(e)); }, "a bracket"));
      break;
    case Operands::none:
    case Operands::special:
      break;
    }
    switch (row_.result) {
    case Result::index:
    case Result::scalar:
      MARBLE_RETURN_IF_ERROR(special());
      return row_.result == Result::index ? Sort::index : Sort::scalar;
    case Result::joint:
      MARBLE_RETURN_IF_ERROR(special());
      return std::ranges::all_of(f_.args, [&](ExprId e) { return of(e) == Sort::index; }) ? Sort::index : Sort::scalar;
    case Result::special:
      break;
    }
    MARBLE_RETURN_IF_ERROR(special());
    if (f_.op == FormulaOp::pow) { // an integer where both are (0 at a negative exponent); else the number power
      return of(f_.args[0]) == Sort::index && of(f_.args[1]) == Sort::index ? Sort::index : Sort::scalar;
    }
    if (f_.op == FormulaOp::sum || f_.op == FormulaOp::prod) {
      return of(f_.args[0]); // a sum or product of its body's sort
    }
    return Sort::tuple;
  }

private:
  [[nodiscard]] Sort of(ExprId e) const { return arena_.at(e).sort; }
  [[nodiscard]] FormulaOp op(ExprId e) const { return arena_.at(e).formula.op; }
  [[nodiscard]] std::unexpected<Error> misuse(std::string_view why) const {
    return fail(ErrorCode::misuse, std::format("{}: {}", row_.name, why));
  }

  // The fields of a node its operation does not read are empty, so that two nodes that print alike are one.
  std::expected<void, Error> fields() {
    const FormulaOp o = f_.op;
    const bool named = o == FormulaOp::variable || o == FormulaOp::param || o == FormulaOp::constant ||
                       o == FormulaOp::lookup || o == FormulaOp::scalar_lookup;
    const bool numbered = o == FormulaOp::integer || o == FormulaOp::rational;
    const bool binds = o == FormulaOp::sum || o == FormulaOp::prod;
    if ((!named && !f_.name.empty()) || (o != FormulaOp::variable && f_.bound != 0) ||
        (o != FormulaOp::variable && o != FormulaOp::project && !f_.path.empty()) ||
        (!numbered && f_.number != Rational(0)) || (!binds && !f_.shape.empty())) {
      return misuse("sets a field its operation does not read");
    }
    return ok();
  }

  // The rules of the rows marked special, and the names and literals of the leaves; the others' rows say everything.
  std::expected<void, Error> special() {
    const FormulaOp o = f_.op;
    if (o == FormulaOp::variable) {
      if ((f_.bound == 0) == f_.name.empty() || (f_.bound == 0 && !is_identifier(f_.name))) {
        return misuse("a variable is a name ($x) or a binder's index ($1)");
      }
      return std::ranges::contains(f_.path, 0U) ? misuse("a path is a list of positive integers") : ok();
    }
    if (o == FormulaOp::integer) {
      return f_.number.is_integer() ? ok() : misuse("not an integer");
    }
    if (o == FormulaOp::rational) {
      return is_decimal(f_.number) ? ok() : misuse("has no finite decimal expansion");
    }
    if (o == FormulaOp::param) {
      return is_identifier(f_.name) && !is_keyword(f_.name) ? ok() : misuse(std::format("'{}' is not a name", f_.name));
    }
    if (o == FormulaOp::constant || o == FormulaOp::lookup || o == FormulaOp::scalar_lookup) {
      return is_identifier(f_.name) ? ok() : misuse(std::format("'{}' is not a name", f_.name));
    }
    if (o == FormulaOp::pow) {
      return of(f_.args[0]) != Sort::tuple && of(f_.args[1]) != Sort::tuple ? ok()
                                                                            : misuse("raises a number to a number");
    }
    if (o == FormulaOp::project) {
      const Formula &tuple = arena_.at(f_.args[0]).formula;
      return tuple.op == FormulaOp::tuple && f_.path.size() == 1 && f_.path[0] >= 1 && f_.path[0] <= tuple.args.size()
                 ? ok()
                 : misuse("projects a component of a tuple");
    }
    if (o == FormulaOp::sum || o == FormulaOp::prod) {
      MARBLE_RETURN_IF_ERROR(shape());
      return paths();
    }
    if (o == FormulaOp::eq || o == FormulaOp::ne) {
      const auto arity = [&](ExprId e) { return of(e) == Sort::tuple ? arena_.at(e).formula.args.size() : 1; };
      return arity(f_.args[0]) == arity(f_.args[1]) ? ok() : misuse("compares numbers, or tuples of one length");
    }
    if (o == FormulaOp::conditional) {
      return is_bracket(op(f_.args[0])) && of(f_.args[1]) != Sort::tuple && of(f_.args[2]) != Sort::tuple
                 ? ok()
                 : misuse("takes a bracket and two numbers");
    }
    return ok();
  }

  // A binder's shape: one axis or more, each extent an index formula reading no variable (a size, decided to be one
  // on the domain when a question is asked), and none a literal below 1.
  std::expected<void, Error> shape() {
    if (f_.shape.empty()) {
      return misuse("binds a variable over one axis or more");
    }
    for (const ExprId extent : f_.shape) {
      const Formulas::Arena::Entry &entry = arena_.at(extent);
      if (entry.sort != Sort::index || entry.reads_free || entry.free_bound > 0) {
        return misuse("an extent is a size, in parameters, reading no variable");
      }
      if (entry.formula.op == FormulaOp::integer && entry.formula.number < Rational(1)) {
        return misuse(std::format("Range {} is empty, a type error", entry.formula.number.text()));
      }
    }
    return ok();
  }

  // Each variable the binder binds must name it as the reader does: with no path over one axis, by one component 1 to
  // k over k axes. The walk of the body prunes where no index that high is free and visits each node once per index.
  std::expected<void, Error> paths() {
    const std::size_t axes = f_.shape.size();
    std::vector<std::pair<ExprId, std::uint32_t>> stack = {{f_.args[0], 1}};
    ankerl::unordered_dense::set<std::uint64_t> seen;
    while (!stack.empty()) {
      const auto [e, index] = stack.back();
      stack.pop_back();
      const Formulas::Arena::Entry &entry = arena_.at(e);
      if (entry.free_bound < index || !seen.insert((std::uint64_t{e.value()} << 32U) | index).second) {
        continue;
      }
      const Formula &g = entry.formula;
      if (g.op == FormulaOp::variable && g.bound == index && !path_names_component(g.path, axes)) {
        return misuse(std::format("a variable over {} axes is named {}", axes,
                                  axes == 1 ? "with no path" : std::format("by one component, 1 to {}", axes)));
      }
      const bool binds = g.op == FormulaOp::sum || g.op == FormulaOp::prod;
      for (const ExprId arg : g.args) {
        stack.emplace_back(arg, binds ? index + 1 : index);
      }
    }
    return ok();
  }

  static std::expected<void, Error> ok() { return {}; }

  const Formulas::Arena &arena_;
  const Formula &f_;
  const OpInfo &row_;
};

} // namespace

std::expected<Sort, Error> check(const Formulas &formulas, const Formula &f) { return Checker(formulas, f).sort(); }

} // namespace marble::math::detail
