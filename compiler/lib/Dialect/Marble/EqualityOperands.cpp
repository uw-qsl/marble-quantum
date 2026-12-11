#include "EqualityOperands.h"
#include "marble/compiler/EqualityOperands.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstdint>
#include <format>

namespace marble {
namespace {

// The sorts a row of FormulaOps.def gives its result, as the rows name them.
enum class RowSort : std::uint8_t { index, scalar, joint, special };

constexpr std::array operations{
#define MARBLE_FORMULA_OP(op, ...) math::FormulaOp::op,
#include "marble/math/FormulaOps.def"
};

// An operation whose result is an Index when its operands are, read from its row of FormulaOps.def: one whose sort is
// joint (+ - * neg mod, an Index table's lookup), a sum or a product (of its body's sort), a tuple, and a conditional
// (of its two values; its condition is a bracket). A power is not one: its sort, given when it was written, says
// whether it is the integer power (0 at a negative exponent) or the number power.
constexpr bool indexPreserving(math::FormulaOp op) {
  using enum math::FormulaOp;
  if (op == sum || op == prod || op == tuple || op == conditional)
    return true;
  switch (op) {
#define MARBLE_FORMULA_OP(op, syntax, spelling, level, low, high, operands, result, form, opaque)                      \
  case math::FormulaOp::op:                                                                                            \
    return RowSort::result == RowSort::joint;
#include "marble/math/FormulaOps.def"
  }
  return false;
}

} // namespace
namespace compiler {

std::vector<std::string_view> indexPreservingOperations() {
  std::vector<std::string_view> names;
  for (const math::FormulaOp op : operations)
    if (indexPreserving(op))
      names.push_back(math::name(op));
  return names;
}

std::optional<std::string> equalityOperandError(bool isIndex, bool left, std::string_view denominator) {
  if (isIndex)
    return std::nullopt;
  auto message = std::format("the {} operand of `==` must be a scalar Index, but it is a Value; {}",
                             left ? "left" : "right", promotionRule);
  if (!denominator.empty())
    message += std::format("; to compare exactly, multiply both sides by {}", denominator);
  return message;
}

} // namespace compiler

namespace detail {
namespace {

using math::FormulaOp;

// An Index by its form, the front end's rule (types/operators.py): a node whose sort is Index, a bracket (0 or 1), or
// an index-preserving operation of Indices by their form. The IR stores a bracket and a conditional as scalars even
// where the source reads them as Indices, and so every operation above them, as its row says.
bool indexOperand(const math::Formulas &formulas, math::ExprId id, const llvm::DenseMap<unsigned, bool> &indices) {
  const auto &f = math::node(formulas, id);
  if (math::sort(formulas, id) == math::Sort::index || math::is_bracket(f.op))
    return true;
  if (!indexPreserving(f.op))
    return false;
  return llvm::all_of(f.args, [&](math::ExprId arg) { return indices.at(arg.value()); });
}

std::string denominatorOf(const math::Formulas &formulas, math::ExprId operand) {
  while (math::node(formulas, operand).op == FormulaOp::neg)
    operand = math::node(formulas, operand).args.front();
  const auto &f = math::node(formulas, operand);
  if (f.op == FormulaOp::rational && !f.number.is_integer())
    return f.number.denominator().text();
  if (f.op == FormulaOp::quotient) {
    const auto &divisor = math::node(formulas, f.args[1]);
    if (math::sort(formulas, f.args.front()) == math::Sort::index && divisor.op == FormulaOp::integer &&
        !divisor.number.is_zero())
      return divisor.number.numerator().text();
  }
  return {};
}

} // namespace

std::optional<std::string> equalityError(const math::Formulas &formulas, math::ExprId root) {
  llvm::DenseMap<unsigned, bool> indices;
  struct Visit {
    math::ExprId id;
    bool leaving = false;
  };
  llvm::SmallVector<Visit> work{{.id = root}};
  while (!work.empty()) {
    const auto [id, leaving] = work.pop_back_val();
    if (indices.contains(id.value()))
      continue;
    const auto &f = math::node(formulas, id);
    if (!leaving && !f.args.empty()) {
      work.push_back({.id = id, .leaving = true});
      for (const auto child : llvm::reverse(f.args))
        work.push_back({.id = child});
      continue;
    }
    if (f.op == FormulaOp::eq || f.op == FormulaOp::ne) {
      for (const auto [i, operand] : llvm::enumerate(f.args)) {
        const bool index = indices.at(operand.value());
        if (auto error = compiler::equalityOperandError(index, i == 0, index ? "" : denominatorOf(formulas, operand)))
          return error;
      }
    }
    indices.try_emplace(id.value(), indexOperand(formulas, id, indices));
  }
  return std::nullopt;
}

} // namespace detail
} // namespace marble
