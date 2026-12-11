#include "marble/math/Views.h"

#include "Cost.h"
#include "marble/math/Canonical.h"
#include "marble/math/Decide.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/Interval.h"
#include "marble/math/ParityView.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::math {
namespace {

using FormulaAnswer = std::expected<std::optional<ExprId>, Error>;

bool is_full_register_wider_than_a_bit(const Context &ctx, const Formulas &formulas, ExprId operand,
                                       const Scope &scope) {
  const Formula &written = node(formulas, operand);
  if (written.op != FormulaOp::variable || written.bound != 0) {
    return false;
  }
  const auto *index = scope.find(written.name);
  if (!index || !path_names_component(written.path, index->extents.size())) {
    return false;
  }
  const auto axis = written.path.empty() ? 0U : written.path.front() - 1U;
  const auto extent = ctx.constant_value(index->extents[axis]);
  return extent && *extent > Rational(2);
}

std::expected<bool, Error> is_bit(Context &ctx, Formulas &formulas, ExprId operand, const Scope &scope) {
  if (sort(formulas, operand) != Sort::index) {
    return false;
  }
  MARBLE_TRY(range, interval(ctx, formulas, operand, scope));
  if (!range) {
    return false;
  }
  MARBLE_TRY(lower, nonneg(ctx, range->lo, scope));
  MARBLE_TRY(upper, ctx.sub(ctx.constant(Rational(1)), range->hi));
  MARBLE_TRY(within, nonneg(ctx, upper, scope));
  return lower == Tri::true_ && within == Tri::true_;
}

std::optional<ExprId> signed_exponent(const Formulas &formulas, ExprId value) {
  const Formula &f = node(formulas, value);
  if (f.op == FormulaOp::pow && node(formulas, f.args[0]).op == FormulaOp::integer &&
      node(formulas, f.args[0]).number == Rational(-1) && sort(formulas, f.args[1]) == Sort::index) {
    return f.args[1];
  }
  return std::nullopt;
}

std::expected<bool, Error> nonnegative(Context &ctx, Formulas &formulas, ExprId value, const Scope &scope) {
  MARBLE_TRY(range, interval(ctx, formulas, value, scope));
  if (!range) {
    return false;
  }
  MARBLE_TRY(answer, nonneg(ctx, range->lo, scope));
  return answer == Tri::true_;
}

// Each summand is read modulo two, with shared subformulas visited once.
FormulaAnswer parity_exponent(Context &ctx, Formulas &formulas, ExprId exponent, const Scope &scope) {
  using Parts = llvm::SmallVector<ExprId, 2>;
  struct OperandReading {
    ExprId value;
    Parts summands;
  };
  llvm::DenseMap<std::uint32_t, bool> checked;
  llvm::SmallVector<OperandReading> operandsFirst;
  using Walk = TraversalFrame<ExprId, std::expected<bool, Error>>;
  MARBLE_TRY(hasReading, Walk::run(exponent, [&](ExprId value) -> Walk {
               if (const auto at = checked.find(value.value()); at != checked.end()) {
                 co_return at->second;
               }
               const auto &written = node(formulas, value);
               Parts parts;
               if (written.op == FormulaOp::mod) {
                 MARBLE_CO_TRY(even_modulus, even(ctx, formulas, written.args[1], scope));
                 if (even_modulus) {
                   parts.push_back(written.args[0]);
                 }
               } else if (written.op == FormulaOp::bit_and) {
                 for (std::size_t position = 0; position < written.args.size(); ++position) {
                   const auto &mask = node(formulas, written.args[position]);
                   if (mask.op == FormulaOp::integer && bit(mask.number.numerator(), 0)) {
                     parts.push_back(written.args[1 - position]);
                     break;
                   }
                 }
               } else if (written.op == FormulaOp::neg) {
                 parts.push_back(written.args[0]);
               } else if (written.op == FormulaOp::add || written.op == FormulaOp::sub) {
                 llvm::append_range(parts, written.args);
               } else if (written.op == FormulaOp::parity) {
                 const auto &inner = node(formulas, written.args[0]);
                 if (inner.op == FormulaOp::bit_xor) {
                   MARBLE_CO_TRY(left, nonnegative(ctx, formulas, inner.args[0], scope));
                   MARBLE_CO_TRY(right, nonnegative(ctx, formulas, inner.args[1], scope));
                   if (left && right) {
                     for (const ExprId operand : inner.args) {
                       MARBLE_CO_TRY(part,
                                     formula(formulas, {.op = FormulaOp::parity, .args = {operand}}, ctx.budget()));
                       parts.push_back(part);
                     }
                   }
                 }
               }
               for (const ExprId part : parts) {
                 MARBLE_CO_TRY(reduced, (co_await part));
                 if (!reduced) {
                   parts.clear();
                   break;
                 }
               }
               if (parts.empty()) {
                 MARBLE_CO_TRY(range, interval(ctx, formulas, value, scope));
                 if (!range) {
                   checked.try_emplace(value.value(), false);
                   co_return false;
                 }
               }
               checked.try_emplace(value.value(), true);
               operandsFirst.push_back({.value = value, .summands = std::move(parts)});
               co_return true;
             }));
  if (!hasReading) {
    return std::nullopt;
  }

  llvm::DenseMap<std::uint32_t, bool> odd{{exponent.value(), true}};
  for (const auto &[value, summands] : llvm::reverse(operandsFirst)) {
    if (odd.lookup(value.value())) {
      for (const ExprId part : summands) {
        auto &coefficient = odd[part.value()];
        coefficient = !coefficient;
      }
    }
  }
  std::vector<ExprId> parts;
  for (const auto &[value, summands] : operandsFirst) {
    if (odd.lookup(value.value()) && summands.empty()) {
      parts.push_back(value);
    }
  }
  if (parts.empty()) {
    return formula(formulas, {.number = Rational(0)}, ctx.budget());
  }
  if (parts.size() == 1) {
    return parts.front();
  }
  return formula(formulas, {.op = FormulaOp::add, .args = std::move(parts)}, ctx.budget());
}

} // namespace

FormulaAnswer comparison_as_sign_sum(Context &ctx, Formulas &formulas, ExprId comparison, const Scope &scope) {
  const Formula &f = node(formulas, comparison);
  if ((f.op != FormulaOp::eq && f.op != FormulaOp::ne) || !reads_free(formulas, comparison) ||
      (node(formulas, f.args[0]).op == FormulaOp::variable && node(formulas, f.args[1]).op == FormulaOp::variable)) {
    return std::nullopt;
  }
  const auto first = signed_exponent(formulas, f.args[0]);
  const auto second = signed_exponent(formulas, f.args[1]);
  if (first.has_value() != second.has_value()) {
    return std::nullopt;
  }
  if (!first) {
    if (llvm::any_of(
            f.args, [&](ExprId operand) { return is_full_register_wider_than_a_bit(ctx, formulas, operand, scope); })) {
      return std::nullopt;
    }
    const auto plain = node(formulas, f.args[1]).op == FormulaOp::variable ? 1U : 0U;
    MARBLE_TRY(left, is_bit(ctx, formulas, f.args[plain], scope));
    if (!left) {
      return std::nullopt;
    }
    MARBLE_TRY(right, is_bit(ctx, formulas, f.args[1 - plain], scope));
    if (!right) {
      return std::nullopt;
    }
  }
  MARBLE_TRY(left, parity_exponent(ctx, formulas, first.value_or(f.args[0]), scope));
  MARBLE_TRY(right, parity_exponent(ctx, formulas, second.value_or(f.args[1]), scope));
  if (!left || !right) {
    return std::nullopt;
  }
  const auto &budget = ctx.budget();
  MARBLE_TRY(exponent, formula(formulas, {.op = FormulaOp::add, .args = {*left, *right}}, budget));
  MARBLE_TRY(minus_one, formula(formulas, {.number = Rational(-1)}, budget));
  MARBLE_TRY(sign, formula(formulas, {.op = FormulaOp::pow, .args = {minus_one, exponent}}, budget));
  MARBLE_TRY(one, formula(formulas, {.number = Rational(1)}, budget));
  MARBLE_TRY(two, formula(formulas, {.number = Rational(2)}, budget));
  const auto op = f.op == FormulaOp::eq ? FormulaOp::add : FormulaOp::sub;
  MARBLE_TRY(numerator, formula(formulas, {.op = op, .args = {one, sign}}, budget));
  return formula(formulas, {.op = FormulaOp::quotient, .args = {numerator, two}}, budget);
}

namespace {

std::optional<CoordinateParity> coordinate_bits(const Formulas &formulas, ExprId expression, bool every_bit) {
  const auto literal = [&](ExprId part) -> std::optional<Integer> {
    const auto &f = node(formulas, part);
    return f.op == FormulaOp::integer ? std::optional(f.number.numerator()) : std::nullopt;
  };
  std::optional<Integer> mask;
  std::optional<Integer> position;
  const auto &operand = node(formulas, expression);
  if (operand.op == FormulaOp::bit_and) {
    for (std::size_t side = 0; side < 2; ++side) {
      if (const auto number = literal(operand.args[side])) {
        mask = *number;
        expression = operand.args[1 - side];
        break;
      }
    }
  }
  const auto &coordinate = node(formulas, expression);
  const Formula *variable = &coordinate;
  if (!every_bit) {
    position = Integer(0);
    if (coordinate.op == FormulaOp::shr) {
      const auto amount = literal(coordinate.args[1]);
      if (!amount || amount->sign() < 0) {
        return std::nullopt;
      }
      position = *amount;
      variable = &node(formulas, coordinate.args[0]);
    }
  }
  if (variable->op != FormulaOp::variable || variable->bound != 0) {
    return std::nullopt;
  }
  return CoordinateParity{.axis = {.name = variable->name, .path = variable->path},
                          .position = std::move(position),
                          .mask = std::move(mask)};
}

} // namespace

std::optional<ParityOfCoordinates> parity_of_coordinates(const Formulas &formulas, ExprId exponent) {
  if (sort(formulas, exponent) != Sort::index) {
    return std::nullopt;
  }
  ParityOfCoordinates result;
  // In a shared exponent, visit each formula once and combine all incoming
  // coefficients modulo two before reading it.
  llvm::SmallVector<ExprId> postorder;
  llvm::DenseSet<std::uint32_t> seen;
  using Visit = TraversalFrame<ExprId, std::monostate>;
  (void)Visit::run(exponent, [&](ExprId part) -> Visit {
    if (seen.insert(part.value()).second) {
      const auto &written = node(formulas, part);
      if (written.op == FormulaOp::add || written.op == FormulaOp::sub || written.op == FormulaOp::neg ||
          written.op == FormulaOp::mul) {
        for (const auto operand : written.args) {
          co_await operand;
        }
      }
      postorder.push_back(part);
    }
    co_return std::monostate{};
  });
  llvm::DenseMap<std::uint32_t, bool> odd;
  odd[exponent.value()] = true;
  const auto toggle = [&](ExprId part) {
    auto &coefficient = odd[part.value()];
    coefficient = !coefficient;
  };
  for (const auto part : llvm::reverse(postorder)) {
    if (!odd.lookup(part.value())) {
      continue;
    }
    const auto &f = node(formulas, part);
    if (f.op == FormulaOp::integer) {
      result.odd ^= bit(f.number.numerator(), 0);
      continue;
    }
    if (f.op == FormulaOp::add || f.op == FormulaOp::sub || f.op == FormulaOp::neg) {
      llvm::for_each(f.args, toggle);
      continue;
    }
    if (f.op == FormulaOp::mul) {
      std::optional<ExprId> other;
      bool even_coefficient = false;
      bool several = false;
      for (const auto arg : f.args) {
        const auto &child = node(formulas, arg);
        if (child.op == FormulaOp::integer) {
          even_coefficient |= !bit(child.number.numerator(), 0);
        } else {
          several |= other.has_value();
          other = arg;
        }
      }
      if (even_coefficient) {
        continue;
      }
      if (several) {
        return std::nullopt;
      }
      if (other) {
        toggle(*other);
      } else {
        result.odd = !result.odd;
      }
      continue;
    }
    const bool every_bit = f.op == FormulaOp::parity;
    auto reading = coordinate_bits(formulas, every_bit ? f.args.front() : part, every_bit);
    if (!reading) {
      return std::nullopt;
    }
    if (reading->position && reading->mask) {
      if (!bit(*reading->mask, 0)) {
        continue;
      }
      reading->mask.reset(); // the low bit of an odd mask is 1
    }
    result.readings.push_back(*std::move(reading));
  }
  return result;
}

namespace {

std::expected<std::optional<ComparisonSupport>, Error> written_comparison(Context &ctx, Formulas &formulas,
                                                                          ExprId expression) {
  const Formula &written = node(formulas, expression);
  const bool complement = written.op == FormulaOp::sub;
  ExprId condition = expression;
  if (complement) {
    // A written complement has a closed unit offset.
    // The arena already records free-variable presence, including on shared prefixes.
    condition = written.args[1];
    if (!is_bracket(node(formulas, condition).op)) {
      return std::nullopt;
    }
    MARBLE_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(1 + written.args.size()), "reading formula support"));
    const ExprId offset = written.args[0];
    if (reads_free(formulas, offset) || free_bound(formulas, offset)) {
      return std::nullopt;
    }
    if (!is_one(formulas, offset)) {
      MARBLE_TRY(value, canonical(ctx, formulas, offset));
      if (ctx.constant_value(value) != Rational(1)) {
        return std::nullopt;
      }
    }
  }
  const auto op = node(formulas, condition).op;
  if (op == FormulaOp::logical_not) {
    MARBLE_ASSIGN_OR_RETURN(condition, condition_in_negation_normal_form(ctx, formulas, condition, complement));
  } else if (!is_bracket(op)) {
    return std::nullopt;
  }
  const auto support = as_guard_support(formulas, condition, complement && op != FormulaOp::logical_not);
  return support ? support->comparison : std::nullopt;
}

bool comparison_holds(FormulaOp op, const Rational &left, const Rational &right) {
  if (op == FormulaOp::eq || op == FormulaOp::ne) {
    return (left == right) == (op == FormulaOp::eq);
  }
  if (op == FormulaOp::lt || op == FormulaOp::le) {
    return left < right || (op == FormulaOp::le && left == right);
  }
  return left > right || (op == FormulaOp::ge && left == right);
}

} // namespace

std::expected<std::optional<CoordinateBitTest>, Error> as_coordinate_bit_test(Context &ctx, Formulas &formulas,
                                                                              ExprId expression) {
  MARBLE_TRY(comparison, written_comparison(ctx, formulas, expression));
  if (!comparison) {
    return std::nullopt;
  }
  for (const bool reversed : {false, true}) {
    const ExprId operand = reversed ? comparison->right : comparison->left;
    const Formula &constant = node(formulas, reversed ? comparison->left : comparison->right);
    if (constant.op != FormulaOp::integer && constant.op != FormulaOp::rational) {
      continue;
    }
    const Formula &written = node(formulas, operand);
    if (written.op != FormulaOp::mod && written.op != FormulaOp::bit_and) {
      continue;
    }
    MARBLE_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(1 + written.args.size()), "reading formula support"));
    std::optional<ExprId> shifted;
    if (written.op == FormulaOp::mod && node(formulas, written.args[1]).number == Rational(2) &&
        node(formulas, written.args[1]).op == FormulaOp::integer) {
      shifted = written.args[0];
    } else if (written.op == FormulaOp::bit_and) {
      for (const auto [side, input] : llvm::enumerate(written.args)) {
        const auto &mask = node(formulas, input);
        if (mask.op == FormulaOp::integer && mask.number == Rational(1)) {
          shifted = written.args[1 - side];
          break;
        }
      }
    }
    if (!shifted) {
      continue;
    }
    const auto &coordinate = node(formulas, *shifted);
    if (coordinate.op != FormulaOp::variable && coordinate.op != FormulaOp::shr) {
      continue;
    }
    SaturatingCount digits = SaturatingCount(detail::limbs(constant.number.numerator_bits())) +
                             detail::limbs(constant.number.denominator_bits());
    if (coordinate.op == FormulaOp::shr) {
      const auto &position = node(formulas, coordinate.args[1]);
      digits = digits + detail::limbs(position.number.numerator_bits());
    }
    MARBLE_RETURN_IF_ERROR(ctx.spend_ops(digits, "reading formula support"));
    auto bit = coordinate_bits(formulas, *shifted, false);
    if (!bit || !bit->position || bit->mask) {
      continue;
    }
    const auto holds = [&](const Rational &value) {
      return reversed ? comparison_holds(comparison->op, constant.number, value)
                      : comparison_holds(comparison->op, value, constant.number);
    };
    const bool at_zero = holds(Rational(0));
    const bool at_one = holds(Rational(1));
    if (at_zero != at_one) {
      return CoordinateBitTest{
          .axis = std::move(bit->axis), .position = std::move(*bit->position), .fails_on_odd = !at_one};
    }
  }
  return std::nullopt;
}

} // namespace marble::math
