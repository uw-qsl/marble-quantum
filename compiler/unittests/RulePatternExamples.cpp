#include "RuleExamples.h"

#include "marble/math/TraversalFrame.h"
#include "marble/math/Views.h"

namespace marble::normalize::testing {
namespace {
using declaration::Expression;
using declaration::ExpressionRef;
using declaration::Form;

// One assignment per scalar slot. A slot reused in the header gets the same value at every use.
// A repeated capture may be empty (the multiplicative unit) or hold an input of its own.
std::optional<math::ExprId> fillFormula(Build &build, const ExpressionRef &pattern, const Expression *vary,
                                        math::ExprId sample, math::ExprId other, MatrixType type) {
  auto &arena = build.queries().formulas();
  using Value = std::optional<math::ExprId>;
  using Frame = TraversalFrame<ExpressionRef, Value>;
  llvm::DenseMap<const Expression *, Value> filled;
  return Frame::run(pattern, [&](const ExpressionRef &part) -> Frame {
    if (const auto it = filled.find(part.get()); it != filled.end())
      co_return it->second;
    Value value;
    if (part->literal) {
      value = build.integer(*part->literal);
    } else if (part->form == Form::coordinate) {
      value = build.variable(part->side == declaration::row ? "row" : "column");
    } else if (part->form == Form::rangeSize) {
      value = type.getRows().getSizes().front();
    } else if (part->operands.empty()) {
      if (part->form == Form::formula)
        value = part.get() == vary ? sample : other;
    } else {
      std::vector<math::ExprId> args;
      for (const auto &operand : part->operands) {
        const auto child = co_await operand;
        if (!child)
          co_return std::nullopt;
        args.push_back(*child);
      }
      if (part->form == Form::formulaProduct)
        value = build.product(args);
      else if (part->form == Form::formulaSum)
        value = build.sum(args);
      else if (part->form == Form::formulaOperation) {
        const auto op = part->comparison ? math::FormulaOp::eq : part->operation;
        const auto made = math::formula(arena, {.op = op, .args = std::move(args)});
        if (made)
          value = *made;
      } else if (part->form == Form::eachSum || part->form == Form::eachProduct)
        value = args.back();
      else if (part->form == Form::first || part->form == Form::repeatedFormula || part->form == Form::formula ||
               part->form == Form::writtenOrder || part->form == Form::bracket || part->form == Form::alternatives)
        value = args.front();
    }
    filled.try_emplace(part.get(), value);
    co_return value;
  });
}

// Generate matrices from a collection in the lhs. Repetitions share the common capture
// and vary the collected operand. A scalar collection varies coefficients instead.
mlir::LogicalResult fillGroup(Build &build, const ExpressionRef &sum, MatrixType type, Subjects &out) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK or an ASSERT_TRUE on the value
  if (sum->operands.empty() || sum->operands.front()->form != Form::repeatedMatrix)
    return mlir::success();
  const auto &collection = sum->operands.front()->operands.front();
  if (collection->form != Form::eachMatrix || collection->operands.size() != 2)
    return mlir::success();
  const auto &capture = collection->operands.front();
  const auto &body = collection->operands.back();
  const auto &product = body->form == Form::scale ? body->operands.back() : body;
  MARBLE_CHECK(two, build.integer(2));
  MARBLE_CHECK(three, build.integer(3));
  const auto fixed = build.type(build.shape({*two}), build.shape({*two}));
  const auto operand = [&](MatrixType shape, std::string_view formula) -> mlir::FailureOr<TermId> {
    MARBLE_CHECK(value, build.queries().answered(math::parse_formula(build.queries().formulas(), formula)));
    return build.comp(shape, "row", "column", *value);
  };
  MARBLE_CHECK(common, operand(type, "$row + $column"));
  for (const auto shape : {type, fixed}) {
    MARBLE_CHECK(first, operand(shape, "$row + 1"));
    MARBLE_CHECK(second, operand(shape, "2 * $column"));
    llvm::SmallVector<TermId> summands;
    for (auto [index, part] : llvm::enumerate(std::array{*first, *second})) {
      auto term = capture->form == Form::formula ? *common : part;
      if (product->form == Form::matrixJoin && product->operands.size() == 2) {
        if (product->matrixOperation == Kind::matmul && type != shape)
          continue;
        const auto operands =
            product->operands.front() == capture ? std::array{part, *common} : std::array{*common, part};
        MARBLE_CHECK(joined, build.joined(product->matrixOperation, operands));
        term = *joined;
      }
      if (body->form == Form::scale) {
        MARBLE_CHECK(scaled, build.scale(body->operands.front() == capture && index != 0 ? *three : *two, term));
        term = *scaled;
      }
      summands.push_back(term);
    }
    if (!summands.empty()) {
      MARBLE_CHECK(joined, build.join(Kind::add, build.terms().at(summands.front()).type, summands));
      out.insert(*joined);
    }
  }
  return mlir::success();
  // NOLINTEND(bugprone-unchecked-optional-access)
}

mlir::LogicalResult fillFamily(Build &build, ExpressionRef family, MatrixType type, Subjects &out) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK or an ASSERT_TRUE on the value
  llvm::SmallVector<Kind> binders;
  while (family->form == Form::matrixFamily) {
    binders.push_back(family->matrixOperation);
    family = family->operands.back();
  }
  if (family->form != Form::matrix)
    return mlir::success();
  MARBLE_CHECK(two, build.integer(2));
  llvm::SmallVector<TermId> factors;
  for (std::size_t index = 0; index < binders.size(); ++index) {
    const auto name = std::format("family{}", index);
    const auto input = std::format("(${} + 1) * [$row == $column]", name);
    MARBLE_CHECK(value, build.queries().answered(math::parse_formula(build.queries().formulas(), input)));
    MARBLE_CHECK(term, build.comp(type, "row", "column", *value));
    factors.push_back(*term);
  }
  MARBLE_CHECK(body, build.joined(Kind::matmul, factors));
  auto term = *body;
  for (const auto index : llvm::reverse(llvm::seq(binders.size()))) {
    MARBLE_CHECK(joined, build.family(binders[index], std::format("family{}", index), build.shape({*two}), term));
    term = *joined;
  }
  out.insert(term);
  return mlir::success();
  // NOLINTEND(bugprone-unchecked-optional-access)
}
} // namespace

mlir::LogicalResult fillPattern(Build &build, MatrixType type, const declaration::Matrix &pattern,
                                const Subjects &vocabulary, Subjects &out) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK on the value
  const auto &root = declaration::FrameworkAccess::expression(pattern);
  if (root->form == Form::matrixSum)
    return fillGroup(build, root, type, out);
  if (root->form == Form::matrixFamily)
    return fillFamily(build, root, type, out);
  if (root->form != Form::comprehension)
    return mlir::success();
  const auto &body = root->operands.front();
  llvm::SmallVector<ExpressionRef> pending{body};
  llvm::SmallPtrSet<const Expression *, 16> visited;
  llvm::SmallVector<const Expression *> slots;
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    if (!visited.insert(part.get()).second)
      continue;
    if (part->form == Form::formula && part->operands.empty())
      slots.push_back(part.get());
    llvm::append_range(pending, part->operands);
  }
  if (slots.empty())
    slots.push_back(nullptr);
  // Vary one placeholder over the formula grammar. Its neighbours take the neutral
  // product, zero (a comparison boundary), or a nontrivial scalar coefficient.
  MARBLE_CHECK(zero, build.integer(0));
  MARBLE_CHECK(one, build.integer(1));
  MARBLE_CHECK(two, build.integer(2));
  Subjects fillings = vocabulary;
  for (const auto constant : {*zero, *one, *two}) {
    MARBLE_CHECK(entry, build.comp(type, "row", "column", constant));
    fillings.insert(*entry);
  }
  for (const auto id : fillings) {
    const auto &term = build.terms().at(id);
    if (term.kind != Kind::comp)
      continue;
    for (const auto *slot : slots) {
      for (const auto other : {*one, *zero, *two}) {
        const auto value = fillFormula(build, body, slot, term.formula, other, term.type);
        if (value) {
          MARBLE_CHECK(subject, build.comp(term.type, term.row, term.col, *value));
          out.insert(*subject);
        }
      }
    }
  }
  return mlir::success();
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace marble::normalize::testing
