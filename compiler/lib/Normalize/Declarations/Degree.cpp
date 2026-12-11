#include "Normalize/Declarations/Matching.h"

#include "llvm/ADT/DenseMap.h"

namespace marble::normalize::declaration {
namespace {

using math::ExprId;

// Read each shared formula once, keeping degree 0 distinct from a degree too large for a native integer.
class Degrees {
public:
  Degrees(const math::Formulas &formulas, const std::string &variable) : formulas_(formulas), variable_(variable) {}

  std::optional<math::Integer> of(ExprId e) {
    struct Frame {
      ExprId formula;
      std::size_t next = 0;
    };
    llvm::SmallVector<Frame> pending{{.formula = e}};
    while (!pending.empty()) {
      auto &frame = pending.back();
      const auto current = frame.formula;
      if (memo_.contains(current.value())) {
        pending.pop_back();
        continue;
      }
      const auto &formula = math::node(formulas_, current);
      if (frame.next < formula.args.size()) {
        pending.push_back({.formula = formula.args[frame.next++]});
        continue;
      }
      memo_.try_emplace(current.value(), fromOperands(current, formula));
      pending.pop_back();
    }
    return memo_.at(e.value());
  }

private:
  [[nodiscard]] std::optional<math::Integer> fromOperands(ExprId e, const math::Formula &f) const {
    llvm::SmallVector<std::optional<math::Integer>> args;
    for (const ExprId operand : f.args) {
      args.push_back(memo_.at(operand.value()));
    }
    const bool closed = std::ranges::all_of(args, [](const auto &d) { return d == math::Integer(0); });
    const bool known = std::ranges::all_of(args, [](const auto &d) { return d.has_value(); });
    std::optional<math::Integer> out = closed ? std::optional(math::Integer(0)) : std::nullopt;
    using math::FormulaOp;
    if (f.op == FormulaOp::variable) {
      out = math::Integer(f.bound == 0 && f.name == variable_ ? 1 : 0);
    } else if ((f.op == FormulaOp::add || f.op == FormulaOp::sub) && known) {
      out = *std::ranges::max(args);
    } else if (f.op == FormulaOp::mul && known) {
      // degrees exactly: one past 64 bits must not read as closed (degree 0)
      out =
          std::ranges::fold_left(args, math::Integer(0), [](const math::Integer &s, const auto &d) { return s + *d; });
    } else if (f.op == FormulaOp::neg || f.op == FormulaOp::project) {
      out = args.front();
    } else if (f.op == FormulaOp::quotient && args[1] == math::Integer(0)) {
      out = args[0];
    } else if (const math::Formula &k = math::node(formulas_, f.args.empty() ? e : f.args.back());
               f.op == FormulaOp::pow && args[0] && k.op == FormulaOp::integer && k.number.sign() >= 0) {
      out = *args[0] * k.number.numerator();
    }
    return out;
  }

  const math::Formulas &formulas_;
  const std::string &variable_;
  llvm::DenseMap<std::uint32_t, std::optional<math::Integer>> memo_;
};

} // namespace

Degree degree(const Formula &formula, Axis axis) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!value || axis == any_index) {
    return {};
  }
  const auto &comp = scope->queries.terms().at(scope->term);
  static const char rowQuestion = 0;
  static const char columnQuestion = 0;
  const auto *answer = scope->semanticReading(axis == row ? &rowQuestion : &columnQuestion, [&] {
    return llvm::Any(std::make_shared<Degrees>(scope->queries.formulas(), axis == row ? comp.row : comp.col));
  });
  return {.exact = answer ? llvm::any_cast<std::shared_ptr<Degrees>>(*answer)->of(*value) : std::nullopt};
}

} // namespace marble::normalize::declaration
