// The formula reader's infix operators (FormulaReader.h).

#include <optional>
#include <utility>
#include <vector>

#include "FormulaReader.h"

namespace marble::math::detail {

// The infix operators, read with an explicit operator stack (shunting-yard), left-associative and tighter first. No
// frame is spent per operator, so a nesting level costs the same few frames whatever operators it holds (frames of the
// reader's explicit stack, FormulaReader.h). A run of + (or *) becomes one node holding all its
// operands, so a sum of n terms costs O(n), not the O(n²) of making a flattened copy of the run at each operand.
Reader::Step<ExprId> Reader::infix() {
  struct Operand {
    ExprId node;                 // the operand, where it is no run
    std::optional<FormulaOp> op; // a run of + or * not yet made: its operands, runs[from, end)
    std::size_t from = 0;
    std::uint32_t offset = 0;
  };
  struct Pending {
    FormulaOp op;
    int level;
    std::uint32_t offset;
  };
  std::vector<Operand> operands;
  std::vector<Pending> operators;
  std::vector<ExprId> runs; // the runs' operands, a stack: a run above another is made before the lower one grows
  const auto made = [&](const Operand &x) -> std::expected<ExprId, Error> {
    if (!x.op.has_value()) {
      return x.node;
    }
    std::vector<ExprId> args(runs.begin() + static_cast<std::ptrdiff_t>(x.from), runs.end());
    runs.resize(x.from);
    return make(*x.op, std::move(args), x.offset);
  };
  const auto reduce = [&]() -> std::expected<void, Error> {
    const Pending p = operators.back();
    operators.pop_back();
    const Operand rhs = operands.back();
    operands.pop_back();
    Operand &lhs = operands.back();
    MARBLE_TRY(right, made(rhs));
    if ((p.op == FormulaOp::add || p.op == FormulaOp::mul) && lhs.op == p.op) {
      runs.push_back(right);
      return {};
    }
    MARBLE_TRY(left, made(lhs));
    if (p.op == FormulaOp::add || p.op == FormulaOp::mul) {
      lhs = Operand{.op = p.op, .from = runs.size(), .offset = p.offset};
      runs.push_back(left);
      runs.push_back(right);
      return {};
    }
    MARBLE_TRY(node, make(p.op, {left, right}, p.offset));
    lhs = Operand{.node = node};
    return {};
  };
  MARBLE_CO_TRY(first, (co_await visit(&Reader::unary, this)));
  operands.push_back(Operand{.node = first});
  for (std::optional<std::pair<FormulaOp, int>> next = infix_operator(); next.has_value(); next = infix_operator()) {
    while (!operators.empty() && operators.back().level >= next->second) {
      MARBLE_CO_RETURN_IF_ERROR(reduce());
    }
    if (Operand &lhs = operands.back(); lhs.op.has_value() && lhs.op != next->first) { // a run ends: made now, so
      MARBLE_CO_TRY(node, made(lhs));                                                  // errors come left to right
      lhs = Operand{.node = node};
    }
    operators.push_back(Pending{.op = next->first, .level = next->second, .offset = peek().offset});
    ++pos_;
    MARBLE_CO_TRY(operand, (co_await visit(&Reader::unary, this)));
    operands.push_back(Operand{.node = operand});
  }
  while (!operators.empty()) {
    MARBLE_CO_RETURN_IF_ERROR(reduce());
  }
  co_return made(operands.back());
}

std::optional<std::pair<FormulaOp, int>> Reader::infix_operator() const {
  for (const OpInfo &row : operations()) {
    if (row.syntax == OpSyntax::infix && at_spelling(row.spelling)) {
      return std::pair(row.op, kXor - row.level);
    }
  }
  return std::nullopt;
}

} // namespace marble::math::detail
