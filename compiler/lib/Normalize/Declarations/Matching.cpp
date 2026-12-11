#include "Normalize/Declarations/Matching.h"
#include "Normalize/IntegerPhase.h"

#include <atomic>

#include "marble/math/Formula.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/Rewrite.h"
#include "marble/math/Views.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/SaveAndRestore.h"

#include <algorithm>
#include <optional>

namespace marble::normalize::declaration {
namespace {

using Parts = std::vector<math::ExprId>;
using Placeholders = std::vector<ExpressionRef>;

// Whether `value` is of the placeholder's category (an index it stands for, a number, an integer, ...).
bool acceptsCategory(const Scope &scope, const Expression &placeholder, math::ExprId value) {
  const auto &formulas = scope.queries.formulas();
  const auto &node = math::node(formulas, value);
  const auto operation = node.op;
  if (placeholder.index) {
    return operation == math::FormulaOp::variable && node.name == placeholder.index->name;
  }
  if (placeholder.category == FormulaCategory::number && operation != math::FormulaOp::integer &&
      operation != math::FormulaOp::rational) {
    return false;
  }
  if (placeholder.category == FormulaCategory::integerLiteral && operation != math::FormulaOp::integer &&
      !(operation == math::FormulaOp::neg && math::node(formulas, node.args.front()).op == math::FormulaOp::integer)) {
    return false;
  }
  if (placeholder.category == FormulaCategory::integral && !math::integral(formulas, value)) {
    return false;
  }
  if (placeholder.category == FormulaCategory::scalar && math::sort(formulas, value) != math::Sort::scalar) {
    return false;
  }
  return placeholder.category != FormulaCategory::index || operation == math::FormulaOp::variable;
}

bool acceptsCategoryAndReadings(Scope &scope, const Expression &placeholder, math::ExprId value) {
  if (!acceptsCategory(scope, placeholder, value)) {
    return false;
  }
  if (placeholder.index || placeholder.readings.empty()) {
    return true;
  }
  const auto operation = math::node(scope.queries.formulas(), value).op;
  if (operation == math::FormulaOp::integer || operation == math::FormulaOp::rational) {
    return std::ranges::none_of(placeholder.readings, &Reading::required);
  }
  const auto &comp = scope.entry();
  const bool checksFamilyIndices =
      std::ranges::any_of(placeholder.readings, [](const Reading &condition) { return condition.axis == any_index; });
  if (checksFamilyIndices) {
    const auto names = scope.reads(value);
    return names && std::ranges::all_of(placeholder.readings, [&](const Reading &condition) {
             const auto index = condition.index.lock();
             if (index && index->index) {
               const bool reads =
                   llvm::any_of(*names, [&](const math::Axis &axis) { return axis.name == index->index->name; });
               return condition.required == reads;
             }
             const bool reads = condition.axis == any_index || std::ranges::any_of(*names, [&](const math::Axis &axis) {
                                  return axis.name == (condition.axis == row ? comp.row : comp.col);
                                });
             return condition.required == (!names->empty() && reads);
           });
  }
  const auto reading = scope.reading(value);
  return reading && std::ranges::all_of(placeholder.readings, [&](const Reading &condition) {
           const bool reads =
               *reading == math::Reading::mixed ||
               *reading == (condition.axis == row ? math::Reading::row_only : math::Reading::column_only);
           return reads == condition.required;
         });
}

// Whether `value` meets the placeholder's conditions, asked of it as the placeholder's value.
bool meetsConditions(Scope &scope, Expression &placeholder, math::ExprId value) {
  if (placeholder.conditions.empty()) {
    return true;
  }
  const llvm::SaveAndRestore readingScope(placeholder.scope, &scope);
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  const llvm::SaveAndRestore currentValue(scope.conditionFormula, std::optional(value));
  const llvm::SaveAndRestore first(placeholder.firstFormula, std::size_t{0});
  const llvm::SaveAndRestore parts(placeholder.formulas, std::vector<FormulaPart>{{.value = value, .position = 0}});
  return llvm::all_of(placeholder.conditions, [](const FormulaCondition &condition) { return condition; });
}

bool accepts(Scope &scope, Expression &placeholder, math::ExprId value) {
  if (scope.fixedFormulas) {
    const auto fixed = scope.fixedFormulas->find(&placeholder);
    if (fixed != scope.fixedFormulas->end() && fixed->second != value) {
      return false;
    }
  }
  if ((placeholder.firstOnly && !placeholder.boundFormulas().empty()) ||
      !acceptsCategoryAndReadings(scope, placeholder, value)) {
    return false;
  }
  return meetsConditions(scope, placeholder, value);
}

void bind(Scope &scope, const ExpressionRef &placeholder, Form grouping, FormulaPart part) {
  scope.attach(placeholder);
  placeholder->grouping = grouping;
  placeholder->formulas.push_back(part);
  if (placeholder->separate) {
    const auto written = std::make_shared<Expression>(Expression{.form = Form::formula, .formulas = {part}});
    scope.attach(written);
    placeholder->formulaParts.emplace_back(written);
  }
}

bool acceptsLiteral(const Scope &scope, const Expression &pattern, math::ExprId value) {
  const auto &node = math::node(scope.queries.formulas(), value);
  if (pattern.literal && node.op == math::FormulaOp::neg) {
    const auto &literal = math::node(scope.queries.formulas(), node.args.front());
    return literal.op == math::FormulaOp::integer && literal.number == -math::Rational(*pattern.literal);
  }
  return pattern.literal && (node.op == math::FormulaOp::integer || node.op == math::FormulaOp::rational) &&
         node.number == math::Rational(*pattern.literal);
}

struct Binding {
  ExpressionRef placeholder;
  Form grouping;
  std::optional<FormulaPart> part;
  std::optional<math::ExprId> complement;
  std::optional<math::FormulaOp> comparison;
};

std::optional<bool> bindHalfAndSign(Scope &scope, const Expression &pattern, FormulaPart subject,
                                    std::vector<Binding> &bindings) {
  using enum math::FormulaOp;
  if (pattern.form != Form::formulaSum || pattern.operands.size() != 2) {
    return std::nullopt;
  }
  const auto dividesByTwo = [](const ExpressionRef &part) {
    return part->form == Form::formulaOperation && part->operation == quotient && part->operands.back()->literal == 2;
  };
  // The half and the signed half in either order: the order of a sum's terms is no part of its value.
  const auto isHalf = [&](const ExpressionRef &part) {
    return dividesByTwo(part) && part->operands.front()->literal == 1;
  };
  const bool halfFirst = isHalf(pattern.operands.front());
  const auto &half = pattern.operands[halfFirst ? 0 : 1];
  const auto &signedHalf = pattern.operands[halfFirst ? 1 : 0];
  if (!isHalf(half) || !dividesByTwo(signedHalf)) {
    return std::nullopt;
  }
  const auto &sign = signedHalf->operands.front();
  const auto &power = *sign;
  if (power.form != Form::formulaOperation || power.operation != pow || power.operands.front()->literal != -1 ||
      power.operands.back()->form != Form::formula) {
    return std::nullopt;
  }
  const auto &formulas = scope.queries.formulas();
  if (!math::is_bracket(math::node(formulas, subject.value).op)) {
    return std::nullopt;
  }
  const auto projected = scope.answer(scope.queries.comparisonSign(scope.entry(), scope.env, subject.value));
  if (!projected || !*projected) {
    return false;
  }
  const auto &quotientValue = math::node(formulas, **projected);
  const auto &numerator = math::node(formulas, quotientValue.args.front());
  const auto &signValue = math::node(formulas, numerator.args.back());
  auto exponent = signValue.args.back();
  auto signedPower = numerator.args.back();
  if (numerator.op == sub) {
    Build build(scope.queries);
    const auto one = scope.answer(build.integer(1));
    const auto shifted = one ? scope.answer(build.sum({exponent, *one})) : std::nullopt;
    const auto minus = scope.answer(build.formula({.op = neg, .args = {signedPower}}));
    if (!shifted || !minus) {
      return false;
    }
    exponent = *shifted;
    signedPower = *minus;
  }
  if (!accepts(scope, *power.operands.back(), exponent) || !accepts(scope, *sign, signedPower)) {
    return false;
  }
  bindings.push_back({.placeholder = power.operands.back(),
                      .grouping = Form::formulaProduct,
                      .part = FormulaPart{.value = exponent, .position = subject.position}});
  bindings.push_back({.placeholder = sign,
                      .grouping = Form::formulaProduct,
                      .part = FormulaPart{.value = signedPower, .position = subject.position}});
  return true;
}

struct FormulaMatch {
  ExpressionRef expression;
  // The order an operation's operands are matched in, where it is not their written order (planFormula).
  llvm::SmallVector<std::uint32_t, 3> order;
  FormulaPart subject;
  Form grouping;
  std::size_t checkpoint;
  llvm::ArrayRef<math::ExprId> parts;
  Placeholders groups;
  std::vector<bool> filled;
  std::size_t nextPart = 0;
  std::size_t nextGroup = 0;
  bool started = false;
  bool wrapping = false;
  llvm::SmallVector<math::ExprId, 2> arguments;
  bool allowsReverse = false;
  bool (*matchesLastArgument)(Scope &, math::ExprId, const Expression &) = nullptr;
  bool scalarPower = false;
  std::optional<math::ExprId> writtenExponent;
};

// A subject read by the pattern phase(exponent, modulus) where it is written as neither a phase, which the pattern
// reads as written, nor a power, which a header reads with its own pattern of a sign, power(-1, exponent): its value
// as an integer phase (IntegerPhase.h), so that every header's phase pattern takes every spelling of a phase:
// exp(2 * pi * im * (i * j + i) / 2^n) is read as phase(i * j + i, 2^n). nullopt where its value is no rational turn.
std::optional<EquivalentOperation> phaseByItsValue(Scope &scope, math::ExprId subject) {
  const auto written = math::node(scope.queries.formulas(), subject).op;
  if (written == math::FormulaOp::phase || written == math::FormulaOp::pow) {
    return std::nullopt;
  }
  Build build(scope.queries);
  const auto reading = scope.answer(integerPhaseOf(build, scope.entry(), scope.env, subject));
  if (!reading || !*reading) {
    return std::nullopt;
  }
  return EquivalentOperation{.arguments = {(**reading).e, (**reading).m}, .matchesLastArgument = nullptr};
}

// Whether `value` is the value each other use of `placeholder` took, where one took a single value
// (Expression::sameValueAs): in the scope, or in `pending`, the bindings of the pattern being matched.
bool agreesWithOtherUses(Scope &scope, const Expression &placeholder, math::ExprId value,
                         llvm::ArrayRef<Binding> pending) {
  for (const auto &use : placeholder.sameValueAs) {
    const auto other = use.lock();
    if (!other) {
      continue;
    }
    llvm::SmallVector<math::ExprId, 1> taken;
    for (const Binding &binding : pending) {
      if (binding.placeholder == other && binding.part) {
        taken.push_back(binding.part->value);
      }
    }
    if (taken.empty()) {
      llvm::append_range(taken,
                         llvm::map_range(other->boundFormulas(), [](const FormulaPart &part) { return part.value; }));
    }
    if (taken.size() == 1 && taken.front() != value && scope.equal(taken.front(), value) != true) {
      return false;
    }
  }
  return true;
}

// Whether `operand` is a single value another use of the same placeholder must agree with: an operation matches it
// before its operands that are patterns, which then take only the value it took.
bool isSingleValueUse(const ExpressionRef &operand) {
  return operand->form == Form::formula && operand->operands.empty() && !operand->sameValueAs.empty();
}

bool needsPart(const ExpressionRef &expression) {
  return expression->oneOccurrence || (expression->form != Form::formula && expression->form != Form::repeatedFormula);
}

// Whether a group must take a part to match: a pattern, an Any, or a placeholder that takes at least one part.
bool mustTakeAPart(const ExpressionRef &expression) { return needsPart(expression) || expression->takesAPart; }

// A nested pattern is tried as one part of its surrounding operation. Each frame
// records where its bindings began, so a rejected alternative leaves no bindings.
bool planFormula(Scope &scope, const ExpressionRef &expression, FormulaPart subject, Form grouping,
                 std::vector<Binding> &bindings) {
  std::vector<FormulaMatch> pending{
      {.expression = expression, .subject = subject, .grouping = grouping, .checkpoint = bindings.size()}};
  std::optional<bool> result;
  using PatternAtValue = std::pair<const Expression *, std::uint32_t>;
  llvm::SmallDenseMap<PatternAtValue, bool, 8> recursiveResults;
  const auto finished = [&](bool matched) {
    if (!matched) {
      bindings.resize(pending.back().checkpoint);
    }
    pending.pop_back();
    result = matched;
  };
  while (!pending.empty() && !scope.failed) {
    auto &frame = pending.back();
    auto &shape = *frame.expression;
    if (!frame.started) {
      frame.started = true;
      if (const auto projected = bindHalfAndSign(scope, shape, frame.subject, bindings)) {
        finished(*projected);
        continue;
      }
      if (shape.form == Form::recursivePattern) {
        auto recursive = shape.recursive.lock();
        if (!recursive) {
          finished(false);
          continue;
        }
        const PatternAtValue key{recursive.get(), frame.subject.value.value()};
        const auto [known, inserted] = recursiveResults.try_emplace(key, false);
        if (!inserted) {
          finished(known->second);
          continue;
        }
        pending.push_back({.expression = std::move(recursive),
                           .subject = frame.subject,
                           .grouping = frame.grouping,
                           .checkpoint = bindings.size()});
        continue;
      }
      if (shape.form == Form::coordinate) {
        const auto &term = scope.queries.terms().at(scope.term);
        const bool onRows = shape.side == Axis::row;
        const auto &name = onRows ? term.row : term.col;
        const auto &formulas = scope.queries.formulas();
        const auto &formula = math::node(formulas, frame.subject.value);
        const auto dimensions = (onRows ? term.type.getRows() : term.type.getCols()).getSizes();
        const auto axisMatches = [&](const math::Formula &axis, std::size_t component) {
          return axis.op == math::FormulaOp::variable && axis.bound == 0 && axis.name == name &&
                 (dimensions.size() == 1 ? axis.path.empty()
                                         : axis.path.size() == 1 && axis.path.front() == component + 1);
        };
        if (shape.axisComponent || dimensions.size() == 1) {
          finished(axisMatches(formula, shape.axisComponent.value_or(0)));
        } else {
          bool tuple = formula.op == math::FormulaOp::tuple && formula.args.size() == dimensions.size();
          if (tuple) {
            for (const auto &[component, axis] : llvm::enumerate(formula.args)) {
              tuple &= axisMatches(math::node(formulas, axis), component);
            }
          }
          finished(tuple);
        }
        continue;
      }
      if (shape.form == Form::writtenFormula && shape.boundFormulas().size() == 1) {
        finished(shape.boundFormulas().front().value == frame.subject.value);
        continue;
      }
      if (shape.literal) {
        finished(acceptsLiteral(scope, shape, frame.subject.value));
        continue;
      }
      if (shape.form == Form::formula || shape.form == Form::first || shape.form == Form::repeatedFormula) {
        if (shape.form == Form::formula) {
          if (!accepts(scope, shape, frame.subject.value) ||
              !agreesWithOtherUses(scope, shape, frame.subject.value, bindings)) {
            finished(false);
            continue;
          }
          bindings.push_back({.placeholder = frame.expression, .grouping = frame.grouping, .part = frame.subject});
        }
        if (shape.operands.empty()) {
          finished(true);
          continue;
        }
        frame.wrapping = true;
        pending.push_back({.expression = shape.operands.front(),
                           .subject = frame.subject,
                           .grouping = frame.grouping,
                           .checkpoint = bindings.size(),
                           .scalarPower = shape.category == FormulaCategory::scalar});
        continue;
      }
      if (shape.form == Form::negatedBracket) {
        const auto operation = math::node(scope.queries.formulas(), frame.subject.value).op;
        const bool negated = operation == math::FormulaOp::logical_not || operation == math::FormulaOp::ne;
        if (negated) {
          bindings.push_back(
              {.placeholder = shape.operands.front(), .grouping = frame.grouping, .complement = frame.subject.value});
        }
        finished(negated);
        continue;
      }
      if (shape.form == Form::bracket) {
        if (!math::is_bracket(math::node(scope.queries.formulas(), frame.subject.value).op)) {
          finished(false);
          continue;
        }
        frame.wrapping = true;
        pending.push_back({.expression = shape.operands.front(),
                           .subject = frame.subject,
                           .grouping = frame.grouping,
                           .checkpoint = bindings.size()});
        continue;
      }
      if (shape.form == Form::formulaOperation) {
        auto &formulas = scope.queries.formulas();
        using enum math::FormulaOp;
        auto reading = frame.subject.value;
        if (shape.operation == logical_or || shape.operation == logical_and) {
          const auto guard = math::as_guard_support(formulas, reading);
          if (!guard) {
            finished(false);
            continue;
          }
          const auto normal = scope.answer(scope.queries.answered(math::condition_in_negation_normal_form(
              scope.queries.context(), formulas, guard->predicate, guard->negated)));
          if (!normal) {
            finished(false);
            continue;
          }
          reading = *normal;
        }
        const auto &formula = math::node(formulas, reading);
        const auto operation = formula.op;
        const bool relation = operation == eq || operation == ne || operation == lt || operation == le ||
                              operation == gt || operation == ge;
        const bool compatible = shape.comparison ? relation : shape.operation == operation;
        if (!compatible || shape.operands.size() != formula.args.size()) {
          auto equivalent = shape.operation == phase && shape.operands.size() == 2
                                ? phaseByItsValue(scope, frame.subject.value)
                            : scope.equivalentOperation ? scope.equivalentOperation(scope, frame.subject.value, shape)
                                                        : std::nullopt;
          if (!equivalent) {
            finished(false);
            continue;
          }
          frame.arguments = std::move(equivalent->arguments);
          frame.matchesLastArgument = equivalent->matchesLastArgument;
        } else {
          llvm::append_range(frame.arguments, formula.args);
          if (formula.op == pow && frame.scalarPower && shape.operands.front()->form == Form::formula) {
            const auto &base = math::node(formulas, formula.args.front());
            if (base.op == integer) {
              auto scalar = scope.answer(Build(scope.queries).formula({.op = rational, .number = base.number}));
              if (!scalar) {
                finished(false);
                continue;
              }
              frame.arguments.front() = *scalar;
            }
          }
          if (formula.op == pow && shape.operands.front()->literal == -1 &&
              math::integral(formulas, formula.args.back())) {
            const auto &exponent = math::node(formulas, formula.args.back());
            if (exponent.op == mod &&
                scope.answer(scope.queries.even(scope.entry(), scope.env, exponent.args.back())).value_or(false)) {
              frame.writtenExponent = formula.args.back();
              frame.arguments.back() = exponent.args.front();
            }
          }
          if (llvm::any_of(shape.operands, isSingleValueUse)) {
            for (const bool first : {true, false}) {
              for (const auto &[index, operand] : llvm::enumerate(shape.operands)) {
                if (isSingleValueUse(operand) == first) {
                  frame.order.push_back(static_cast<std::uint32_t>(index));
                }
              }
            }
          }
          if (shape.comparison) {
            bindings.push_back({.placeholder = frame.expression, .grouping = frame.grouping, .comparison = formula.op});
          } else {
            frame.allowsReverse = formula.op == eq || formula.op == ne || formula.op == logical_or ||
                                  (scope.equivalentOperation && (formula.op == bit_and || formula.op == bit_xor));
          }
        }
      } else if (shape.form != Form::alternatives) {
        const bool isSum = shape.form == Form::formulaSum || shape.form == Form::eachSum;
        if (!isSum && shape.form != Form::formulaProduct) {
          finished(false);
          continue;
        }
        frame.grouping = isSum ? Form::formulaSum : Form::formulaProduct;
        const auto *parts = isSum ? scope.summands(frame.subject.value) : scope.factors(frame.subject.value);
        if (parts == nullptr || (isSum && parts->size() < 2)) {
          finished(false);
          continue;
        }
        frame.parts = *parts;
        frame.groups = shape.form == Form::eachSum ? Placeholders{shape.operands.back()}
                                                   : operands(frame.expression, frame.grouping);
        std::ranges::stable_partition(frame.groups, needsPart);
        frame.filled.resize(frame.groups.size());
        for (const auto &group : frame.groups) {
          if (group->form == Form::formula) {
            bindings.push_back({.placeholder = group, .grouping = frame.grouping});
          }
        }
      }
    }
    if (shape.form == Form::recursivePattern) {
      const auto recursive = shape.recursive.lock();
      recursiveResults[{recursive.get(), frame.subject.value.value()}] = result.value_or(false);
      bindings.resize(frame.checkpoint);
      finished(result.value_or(false));
      continue;
    }
    if (shape.form == Form::alternatives) {
      if (result == true) {
        finished(true);
        continue;
      }
      if (result == false) {
        ++frame.nextPart;
        result.reset();
      }
      if (frame.nextPart == shape.operands.size()) {
        finished(false);
        continue;
      }
      pending.push_back({.expression = shape.operands[frame.nextPart],
                         .subject = frame.subject,
                         .grouping = frame.grouping,
                         .checkpoint = bindings.size()});
      continue;
    }
    if (shape.form == Form::formulaOperation) {
      if (result) {
        if (*result || (frame.matchesLastArgument && frame.nextPart + 1 == frame.arguments.size() &&
                        frame.matchesLastArgument(scope, frame.arguments.back(), *shape.operands.back()))) {
          ++frame.nextPart;
        } else if (frame.allowsReverse && frame.arguments.front() != frame.arguments.back()) {
          std::swap(frame.arguments.front(), frame.arguments.back());
          frame.allowsReverse = false;
          frame.nextPart = 0;
          bindings.resize(frame.checkpoint);
        } else {
          finished(false);
          continue;
        }
        result.reset();
      }
      if (frame.nextPart == frame.arguments.size()) {
        finished(true);
        continue;
      }
      const std::size_t index = frame.order.empty() ? frame.nextPart : frame.order[frame.nextPart];
      pending.push_back({.expression = shape.operands[index],
                         .subject = {.value = frame.arguments[index],
                                     .position = frame.subject.position,
                                     .written = index == 1 ? frame.writtenExponent : std::nullopt},
                         .grouping = Form::formulaProduct,
                         .checkpoint = bindings.size()});
      continue;
    }
    if (result) {
      if (frame.wrapping) {
        finished(*result);
        continue;
      }
      if (*result) {
        frame.filled[frame.nextGroup] = true;
        ++frame.nextPart;
        frame.nextGroup = 0;
      } else {
        ++frame.nextGroup;
      }
      result.reset();
    }
    if (frame.nextPart == frame.parts.size()) {
      bool matched = true;
      for (std::size_t group = 0; group < frame.groups.size(); ++group) {
        matched = matched && (!mustTakeAPart(frame.groups[group]) || frame.filled[group]);
      }
      finished(matched);
      continue;
    }
    if (frame.nextGroup == frame.groups.size()) {
      finished(false);
      continue;
    }
    ++scope.operandsRead;
    pending.push_back({.expression = frame.groups[frame.nextGroup],
                       .subject = {.value = frame.parts[frame.nextPart], .position = frame.nextPart},
                       .grouping = frame.grouping,
                       .checkpoint = bindings.size()});
  }
  return result.value_or(false) && !scope.failed;
}

bool matchPart(Scope &scope, const ExpressionRef &pattern, Form grouping, FormulaPart part) {
  if (pattern->form == Form::formula && pattern->operands.empty()) {
    if (!accepts(scope, *pattern, part.value) || !agreesWithOtherUses(scope, *pattern, part.value, {})) {
      return false;
    }
    bind(scope, pattern, grouping, part);
    return true;
  }
  std::vector<Binding> bindings;
  if (!planFormula(scope, pattern, part, grouping, bindings)) {
    return false;
  }
  for (const Binding &binding : bindings) {
    scope.attach(binding.placeholder);
    binding.placeholder->grouping = binding.grouping;
    if (binding.complement) {
      binding.placeholder->complementOf = binding.complement;
    }
    if (binding.comparison) {
      *binding.placeholder->comparison = binding.comparison;
    }
    if (binding.part) {
      bind(scope, binding.placeholder, binding.grouping, *binding.part);
    }
  }
  return true;
}

// A placeholder whose taking a term depends on the term alone: a plain placeholder with no conditions, whose readings
// name the row, the column or any index but no matched index; read anew in each attempt only to the same answer
// (TermAssignment).
bool takesByTermAlone(const Expression &placeholder) {
  return placeholder.form == Form::formula && placeholder.operands.empty() && placeholder.conditions.empty() &&
         !placeholder.oneOccurrence && !placeholder.firstOnly && placeholder.sameValueAs.empty() &&
         llvm::all_of(placeholder.readings, [](const Reading &reading) { return reading.index.expired(); });
}

// Gives each part of a sum or product its placeholder. Where the first placeholder takes one part an attempt (an Any,
// which a header's pattern lists first), the part selected for the attempt goes first: the Any is the first asked of
// that part in any order, so an attempt whose Any does not take it ends there, with no other part read; and where the
// Any's part decides the case (Expression::decidesWhen), `when` is asked right after it, before the other parts are
// given out. `whenAsked` says that `when` was asked here and held.
bool split(Scope &scope, llvm::ArrayRef<ExpressionRef> placeholders, Form grouping, llvm::ArrayRef<math::ExprId> parts,
           std::optional<std::uint32_t> omit = std::nullopt, llvm::function_ref<bool()> when = nullptr,
           bool *whenAsked = nullptr) {
  std::vector<bool> filled(placeholders.size());
  for (const auto &placeholder : placeholders) {
    if (placeholder->form == Form::formula) {
      scope.attach(placeholder);
      placeholder->grouping = grouping;
    }
  }
  TermAssignment *assignment =
      scope.termAssignment && !scope.fixedFormulas &&
              llvm::any_of(placeholders, [](const ExpressionRef &placeholder) { return placeholder->oneOccurrence; })
          ? scope.termAssignment
          : nullptr;
  // The placeholder that takes the part at `position`; none where no placeholder takes it or the scope has failed.
  const auto give = [&](std::size_t position) -> std::optional<std::size_t> {
    if (!charge(scope, 1)) {
      return std::nullopt;
    }
    const bool shared = assignment && scope.selectedOccurrence != position;
    std::optional<std::size_t> index;
    if (shared) {
      if (const auto known = assignment->placeholderOf.find(position); known != assignment->placeholderOf.end()) {
        index = known->second;
        bind(scope, placeholders[*index], grouping, {.value = parts[position], .position = position});
      }
    }
    if (!index) {
      ++scope.operandsRead;
      const auto selected = std::ranges::find_if(placeholders, [&](const ExpressionRef &placeholder) {
        return !scope.failed && (!placeholder->oneOccurrence || scope.selectedOccurrence == position) &&
               matchPart(scope, placeholder, grouping, {.value = parts[position], .position = position});
      });
      if (scope.failed || selected == placeholders.end()) {
        return std::nullopt;
      }
      index = static_cast<std::size_t>(selected - placeholders.begin());
      // The term goes to the same placeholder in every attempt only where each one tried before it, and it, decide by
      // the term alone: a placeholder that reads what the Any bound may take it in another attempt.
      if (shared && std::all_of(placeholders.begin(), std::next(selected), [](const ExpressionRef &placeholder) {
            return placeholder->oneOccurrence || takesByTermAlone(*placeholder);
          })) {
        assignment->placeholderOf[position] = static_cast<std::uint32_t>(*index);
      }
    }
    filled[*index] = true;
    if (*index == 0) {
      scope.positions.push_back(static_cast<std::uint32_t>(position));
    }
    return index;
  };
  std::optional<std::size_t> first;
  if (scope.selectedOccurrence && *scope.selectedOccurrence < parts.size() && scope.selectedOccurrence != omit &&
      !placeholders.empty() && placeholders.front()->oneOccurrence) {
    first = scope.selectedOccurrence;
    const auto taker = give(*first);
    // A placeholder that takes one part an attempt must take one (mustTakeAPart), and takes none but this one.
    if (taker != std::size_t{0}) {
      return false;
    }
    // Under the overlap check every part is read first: the check reads what each placeholder took.
    if (when && whenAsked != nullptr && placeholders.front()->decidesWhen && scope.requirementOverlap == nullptr) {
      if (!when()) {
        return false;
      }
      *whenAsked = true;
    }
  }
  for (std::size_t position = 0; position < parts.size(); ++position) {
    if (position == omit || position == first) {
      continue;
    }
    if (!give(position)) {
      return false;
    }
  }
  for (std::size_t index = 0; index < placeholders.size(); ++index) {
    if (mustTakeAPart(placeholders[index]) && !filled[index]) {
      return false;
    }
  }
  return true;
}

bool matchEachSum(Scope &scope, const ExpressionRef &pattern, const Parts &parts) {
  const auto &iterator = pattern->operands.front();
  const auto &summand = pattern->operands.back();
  if (iterator == summand) {
    return split(scope, llvm::ArrayRef(pattern->operands).take_front(), Form::formulaSum, parts);
  }

  Build build(scope.queries);
  for (const auto &[position, part] : llvm::enumerate(parts)) {
    std::vector<Binding> bindings;
    if (!charge(scope, 1) ||
        !planFormula(scope, summand, {.value = part, .position = position}, Form::formulaSum, bindings)) {
      return false;
    }

    struct Group {
      ExpressionRef placeholder;
      Form grouping;
      llvm::SmallVector<math::ExprId, 2> operands;
    };
    llvm::MapVector<const Expression *, Group> grouped;
    for (const auto &binding : bindings) {
      if (!binding.placeholder->separate) {
        return false;
      }
      auto &group = grouped
                        .try_emplace(binding.placeholder.get(),
                                     Group{.placeholder = binding.placeholder, .grouping = binding.grouping})
                        .first->second;
      if (binding.part) {
        group.operands.push_back(binding.part->value);
      }
    }
    if (!grouped.contains(iterator.get())) {
      return false;
    }
    for (const auto &[placeholder, group] : grouped) {
      const auto value =
          scope.answer(group.grouping == Form::formulaSum ? build.sum(group.operands) : build.product(group.operands));
      if (!value) {
        return false;
      }
      bind(scope, group.placeholder, Form::formulaSum, {.value = *value, .position = position});
    }
  }
  return true;
}

bool matchSum(Scope &scope, const ExpressionRef &pattern, math::ExprId value, bool wholeEntry = false) {
  const auto parts = scope.summands(value);
  if (!parts || parts->size() < 2) {
    return false;
  }
  if (!accepts(scope, *pattern, value)) {
    scope.patternRefusal = wholeEntry && scope.inspect ? std::optional(std::string_view{}) : std::nullopt;
    return false;
  }
  bind(scope, pattern, Form::formulaSum, {.value = value, .position = 0});
  const ExpressionRef &sum = pattern->operands.front();
  if (sum->form == Form::eachSum) {
    return matchEachSum(scope, sum, *parts);
  }
  const auto groups = operands(sum, Form::formulaSum);
  return split(scope, groups, Form::formulaSum, *parts);
}

// Keep both sides of First filled as the candidate advances. A suffix binding keeps its
// storage and advances its first part, so a rejected candidate never copies the rest.
bool matchFirst(Scope &scope, const Placeholders &placeholders, std::size_t first, const Parts &parts,
                llvm::function_ref<bool()> when) {
  if (parts.empty()) {
    return false;
  }
  const auto before = llvm::ArrayRef(placeholders).take_front(first);
  const auto after = llvm::ArrayRef(placeholders).drop_front(first + 1);
  for (const auto &placeholder : before) {
    scope.attach(placeholder);
    placeholder->grouping = Form::formulaProduct;
  }
  for (const auto &placeholder : after) {
    scope.attach(placeholder);
    placeholder->grouping = Form::formulaProduct;
  }
  const auto findPart = [&](llvm::ArrayRef<ExpressionRef> side, math::ExprId value) -> ExpressionRef {
    ++scope.operandsRead;
    const auto placeholder =
        std::ranges::find_if(side, [&](const ExpressionRef &part) { return accepts(scope, *part, value); });
    return placeholder == side.end() ? nullptr : *placeholder;
  };
  const auto &candidate = placeholders[first]->operands.front();
  std::vector<ExpressionRef> suffix;
  std::size_t unmatchedAfter = 0;
  std::vector<std::uint32_t> found;
  for (std::size_t position = 0; position < parts.size(); ++position) {
    if (!suffix.empty()) {
      const auto &placeholder = suffix[position];
      if (placeholder != nullptr) {
        ++placeholder->firstFormula;
      } else if (position != 0) {
        --unmatchedAfter;
      }
    }
    scope.positions.clear();
    PatternBindings attempt(candidate);
    ++scope.operandsRead;
    const bool wrappedSum =
        candidate->form == Form::formula && !candidate->operands.empty() &&
        (candidate->operands.front()->form == Form::formulaSum || candidate->operands.front()->form == Form::eachSum);
    const bool selected = wrappedSum ? matchSum(scope, candidate, parts[position])
                                     : matchPart(scope, candidate, Form::formulaProduct,
                                                 {.value = parts[position], .position = position});
    if (selected) {
      if (suffix.empty()) {
        suffix.resize(parts.size());
        for (std::size_t rest = position + 1; rest < parts.size(); ++rest) {
          const auto placeholder = findPart(after, parts[rest]);
          suffix[rest] = placeholder;
          if (placeholder != nullptr) {
            bind(scope, placeholder, Form::formulaProduct, {.value = parts[rest], .position = rest});
          } else {
            ++unmatchedAfter;
          }
        }
      }
      if (unmatchedAfter == 0 && !scope.failed && when()) {
        found.push_back(static_cast<std::uint32_t>(position));
        if (!scope.inspect) {
          scope.positions = std::move(found);
          return true;
        }
      }
    }
    attempt.restore();
    if (scope.failed || position + 1 == parts.size()) {
      break;
    }
    const auto placeholder = findPart(before, parts[position]);
    if (placeholder == nullptr || scope.failed) {
      break; // every later position still needs this part in its prefix
    }
    bind(scope, placeholder, Form::formulaProduct, {.value = parts[position], .position = position});
  }
  scope.positions = std::move(found);
  return !scope.positions.empty() && !scope.failed;
}

Placeholders entryFactors(const normalize::Term &term, const ExpressionRef &expression) {
  Placeholders expanded;
  for (auto part : operands(expression, Form::formulaProduct)) {
    const auto axes = term.type.getRows().getSizes().size();
    if (axes > 1 && axes == term.type.getCols().getSizes().size() && part->form == Form::formulaOperation &&
        part->operation == math::FormulaOp::eq &&
        llvm::all_of(
            part->operands,
            [](const auto &operand) { return operand->form == Form::coordinate && !operand->axisComponent; }) &&
        part->operands.front()->side != part->operands.back()->side) {
      const Coordinate first(*part->operands.front()->side);
      const Coordinate second(*part->operands.back()->side);
      for (std::size_t component = 0; component < axes; ++component) {
        expanded.push_back(FrameworkAccess::expression(bracket(first.axis(component) == second.axis(component))));
      }
    } else {
      expanded.push_back(std::move(part));
    }
  }
  return expanded;
}

bool matchEntry(Scope &scope, const ExpressionRef &expression, llvm::function_ref<bool()> when) {
  const auto &term = scope.queries.terms().at(scope.term);
  if (term.kind != Kind::comp) {
    return false;
  }
  if (expression->form == Form::formula && !expression->operands.empty()) {
    const bool isSum =
        expression->operands.front()->form == Form::formulaSum || expression->operands.front()->form == Form::eachSum;
    if (isSum) {
      const bool matched = matchSum(scope, expression, term.formula, true);
      scope.positions.clear();
      return matched && when();
    }
  }
  if (expression->form == Form::eachSum) {
    const auto *parts = scope.summands(term.formula);
    return parts && parts->size() >= 2 && matchEachSum(scope, expression, *parts) && when();
  }
  if (expression->form == Form::formulaSum) {
    // An Any in the entry's sum takes the summand selected for this attempt (formulaOccurrences), one at a time.
    const auto summands = operands(expression, Form::formulaSum);
    if (llvm::any_of(summands, [](const ExpressionRef &part) { return part->oneOccurrence; })) {
      const auto *parts = scope.summands(term.formula);
      bool whenAsked = false;
      return parts && !parts->empty() &&
             split(scope, summands, Form::formulaSum, *parts, std::nullopt, when, &whenAsked) && (whenAsked || when());
    }
  }
  if (expression->form != Form::formulaProduct) {
    return matchPart(scope, expression, Form::formulaProduct, {.value = term.formula, .position = 0}) && when();
  }
  const auto parts = scope.factors(term.formula);
  if (!parts) {
    return false;
  }
  const auto placeholders = entryFactors(term, expression);
  const auto first =
      std::ranges::find_if(placeholders, [](const ExpressionRef &part) { return part->form == Form::first; });
  if (first != placeholders.end()) {
    return matchFirst(scope, placeholders, static_cast<std::size_t>(first - placeholders.begin()), *parts, when);
  }
  bool whenAsked = false;
  if (!split(scope, placeholders, Form::formulaProduct, *parts, std::nullopt, when, &whenAsked)) {
    return false;
  }
  // The factors view omits a written unit. A condition on a placeholder can
  // still select it, for example a part that is required to read no index.
  const auto &body = math::node(scope.queries.formulas(), term.formula);
  if (body.op == math::FormulaOp::mul && placeholders.front()->formulas.empty() &&
      !placeholders.front()->readings.empty()) {
    const auto unit = std::ranges::find_if(
        body.args, [&](math::ExprId part) { return math::is_one(scope.queries.formulas(), part); });
    if (unit != body.args.end() && accepts(scope, *placeholders.front(), *unit)) {
      bind(scope, placeholders.front(), Form::formulaProduct, {.value = *unit, .position = 0});
    }
  }
  return whenAsked || when();
}

} // namespace

void keepPossibleBinders(Scope &scope, const EntryBinder &pattern, llvm::SmallVectorImpl<std::uint32_t> &positions) {
  if (positions.size() < 2 || pattern.first || !llvm::all_of(pattern.beside, [](const ExpressionRef &part) {
        return part->form == Form::formula && part->operands.empty() && !part->literal &&
               llvm::none_of(part->readings, [](const Reading &condition) { return !condition.index.expired(); });
      })) {
    return;
  }
  // An entry candidate consumes exactly one factor. A factor rejected by all its
  // surrounding placeholders therefore has to be that candidate.
  std::optional<std::uint32_t> required;
  for (const auto [position, factor] : llvm::enumerate(*scope.entryFactors)) {
    ++scope.operandsRead;
    if (llvm::any_of(pattern.beside, [&](const ExpressionRef &part) { return accepts(scope, *part, factor); })) {
      continue;
    }
    if (required || !llvm::is_contained(positions, position)) {
      positions.clear();
      return;
    }
    required = static_cast<std::uint32_t>(position);
  }
  if (required) {
    positions.assign({*required});
  }
}

bool matchFactors(Scope &scope, llvm::ArrayRef<ExpressionRef> placeholders, llvm::ArrayRef<math::ExprId> parts,
                  std::optional<std::uint32_t> omit) {
  return split(scope, placeholders, Form::formulaProduct, parts, omit);
}

bool matchAt(Scope &scope, const ExpressionRef &placeholder, math::ExprId subject, std::size_t position,
             Form grouping) {
  return matchPart(scope, placeholder, grouping, {.value = subject, .position = position});
}

bool acceptsTerm(Scope &scope, const Formula &placeholder, math::ExprId value) {
  return accepts(scope, *FrameworkAccess::expression(placeholder), value);
}

bool acceptsScale(Scope &scope, Expression &placeholder, math::ExprId value) {
  const auto &formulas = scope.queries.formulas();
  return acceptsCategory(scope, placeholder, value) &&
         llvm::all_of(placeholder.readings,
                      [&](const Reading &reading) {
                        const auto index = reading.index.lock();
                        return index && index->index &&
                               llvm::is_contained(math::free_variables(formulas, value), index->index->name) ==
                                   reading.required;
                      }) &&
         meetsConditions(scope, placeholder, value);
}

PatternBindings::PatternBindings(const ExpressionRef &pattern,
                                 llvm::SmallDenseMap<const Expression *, math::ExprId, 4> *fixed) {
  llvm::SmallVector<ExpressionRef, 8> pending{pattern};
  llvm::DenseSet<const Expression *> seen;
  while (!pending.empty()) {
    const auto current = pending.pop_back_val();
    if (!seen.insert(current.get()).second) {
      continue;
    }
    llvm::append_range(pending, current->operands);
    if (current->form == Form::matrix || current->form == Form::formula ||
        (current->form == Form::formulaOperation && current->operation == math::FormulaOp::pow)) {
      const auto existing = current->boundFormulas();
      if (fixed && current->form == Form::formula && existing.size() == 1 && !current->separate) {
        fixed->try_emplace(current.get(), existing.front().value);
      }
      saved_.push_back({.expression = current,
                        .scope = current->scope,
                        .grouping = current->grouping,
                        .firstFormula = std::exchange(current->firstFormula, 0),
                        .formulas = std::exchange(current->formulas, {}),
                        .formulaParts = std::exchange(current->formulaParts, {}),
                        .index = fixed ? current->index : std::exchange(current->index, std::nullopt),
                        .formulaBinder = current->formulaBinder,
                        .pairedParts = current->pairedParts,
                        .complement = std::exchange(current->complementOf, std::nullopt),
                        .position = std::exchange(current->position, std::nullopt),
                        .matrixPositions = std::exchange(current->matrixPositions, {}),
                        .matrixOperation = current->matrixOperation,
                        .matrixSlice = std::exchange(current->matrixSlice, {}),
                        .neutralShape = std::exchange(current->neutralShape, std::nullopt),
                        .matchedMatrixType = std::exchange(current->matchedMatrixType, std::nullopt),
                        .matrices = std::exchange(current->matrices, {}),
                        .matrixParts = std::exchange(current->matrixParts, {}),
                        .environment = std::move(current->environment),
                        .withoutBoundary = std::exchange(current->withoutBoundary, std::nullopt)});
    }
  }
}

void PatternBindings::restore() {
  for (auto &saved : saved_) {
    auto &expression = *saved.expression;
    expression.scope = saved.scope;
    expression.grouping = saved.grouping;
    expression.firstFormula = saved.firstFormula;
    expression.formulas = std::move(saved.formulas);
    expression.formulaParts = std::move(saved.formulaParts);
    expression.index = std::move(saved.index);
    expression.formulaBinder = saved.formulaBinder;
    expression.pairedParts = saved.pairedParts;
    expression.complementOf = saved.complement;
    expression.position = saved.position;
    expression.matrixPositions = std::move(saved.matrixPositions);
    expression.matrixOperation = saved.matrixOperation;
    expression.matrixSlice = saved.matrixSlice;
    expression.neutralShape = saved.neutralShape;
    expression.matchedMatrixType = saved.matchedMatrixType;
    expression.matrices = std::move(saved.matrices);
    expression.matrixParts = std::move(saved.matrixParts);
    expression.environment = std::move(saved.environment);
    expression.withoutBoundary = saved.withoutBoundary;
  }
}

std::optional<std::size_t> formulaOccurrences(Scope &scope, const Matrix &pattern) {
  const auto &term = scope.queries.terms().at(scope.term);
  if (term.kind != Kind::comp || FrameworkAccess::expression(pattern)->form != Form::comprehension) {
    return std::nullopt;
  }
  const auto &entry = FrameworkAccess::expression(pattern)->operands.front();
  if ((entry->form != Form::formulaProduct && entry->form != Form::formulaSum) ||
      llvm::none_of(operands(entry, entry->form), [](const auto &part) { return part->oneOccurrence; })) {
    return std::nullopt;
  }
  const auto *parts = entry->form == Form::formulaSum ? scope.summands(term.formula) : scope.factors(term.formula);
  return parts ? parts->size() : 0;
}

std::optional<math::ExprId> termTakenInFixedOrder(Scope &scope, const Matrix &pattern, std::size_t occurrence) {
  const auto &term = scope.queries.terms().at(scope.term);
  if (term.kind != Kind::comp || FrameworkAccess::expression(pattern)->form != Form::comprehension) {
    return std::nullopt;
  }
  const auto &entry = FrameworkAccess::expression(pattern)->operands.front();
  if ((entry->form != Form::formulaProduct && entry->form != Form::formulaSum) ||
      llvm::none_of(operands(entry, entry->form),
                    [](const auto &part) { return part->oneOccurrence && part->byValue; })) {
    return std::nullopt;
  }
  const auto *parts = entry->form == Form::formulaSum ? scope.summands(term.formula) : scope.factors(term.formula);
  return parts && occurrence < parts->size() ? std::optional((*parts)[occurrence]) : std::nullopt;
}

const Expression &Expression::matched() const {
  const auto *active = FrameworkAccess::currentScope();
  if (active && active->constructionMatch) {
    const auto &bindings = active->constructionMatch->bindings;
    if (const auto found = bindings.find(this); found != bindings.end())
      return found->second.second;
  }
  return *this;
}

ConstructionMatch Scope::captureConstructionMatch() const {
  ConstructionMatch captured{
      .entry = comprehension.value_or(term), .type = entry().type, .bindings = ConstructionBindings()};
  for (const auto &attached : bindings) {
    if (const auto expression = attached.lock(); expression && expression->scope == this) {
      auto &bound = captured.bindings.try_emplace(expression.get(), expression, *expression).first->second.second;
      bound.scope = nullptr;
      if (bound.matrices.empty())
        bound.matrices.assign(bound.matrixSlice.begin(), bound.matrixSlice.end());
      bound.matrixSlice = {};
    }
  }
  return captured;
}

std::uint64_t nextScopeSerial() {
  static std::atomic<std::uint64_t> next{0};
  return ++next;
}

bool charge(Scope &scope, std::size_t operations) {
  // A refusal is reported as any question's refusal is (Queries::answered): the error at the term being normalized,
  // or the note of the check or exploration attempt whose meter it is.
  if (mlir::failed(scope.queries.answered(
          scope.queries.context().spend_ops(math::SaturatingCount(operations), scope.workReason).transform([] {
            return true;
          })))) {
    scope.failed = true;
    return false;
  }
  return true;
}

void Scope::attach(const ExpressionRef &expression) {
  if (expression->scope != this) {
    expression->scope = this;
    bindings.emplace_back(expression);
  }
}

std::vector<ExpressionRef> Scope::releaseBindings() {
  std::vector<ExpressionRef> retained;
  for (const auto &binding : bindings) {
    if (auto expression = binding.lock(); expression && expression->scope == this) {
      expression->scope = nullptr;
      retained.push_back(std::move(expression));
    }
  }
  bindings.clear();
  return retained;
}

bool matchFormula(Scope &scope, math::ExprId subject, const Formula &pattern, bool retainBindings) {
  const auto &expression = FrameworkAccess::expression(pattern);
  llvm::SmallDenseMap<const Expression *, math::ExprId, 4> fixed;
  PatternBindings bindings(expression, &fixed);
  const llvm::SaveAndRestore choices(scope.fixedFormulas,
                                     std::as_const(fixed).empty() ? nullptr : &std::as_const(fixed));
  auto positions = std::exchange(scope.positions, {});
  const bool inspection = std::exchange(scope.inspect, false);
  bool matched = false;
  const auto groups = operands(expression, Form::formulaProduct);
  const auto first = std::ranges::find_if(groups, [](const ExpressionRef &part) { return part->form == Form::first; });
  if (expression->form == Form::formulaProduct && first != groups.end()) {
    const auto *parts = scope.factors(subject);
    matched = parts &&
              matchFirst(scope, groups, static_cast<std::size_t>(first - groups.begin()), *parts, [] { return true; });
  } else {
    matched = matchPart(scope, expression, Form::formulaProduct, {.value = subject, .position = 0}) && !scope.failed;
  }
  scope.positions = std::move(positions);
  scope.inspect = inspection;
  // A construction asks this question against its committed slots. Temporary
  // bindings created while checking the pattern must leave no change behind.
  if (!matched || !retainBindings || scope.constructionMatch) {
    bindings.restore();
  }
  return matched;
}

bool matches(Scope &scope, const Matrix &pattern, llvm::function_ref<bool()> when) {
  const auto &expression = FrameworkAccess::expression(pattern);
  if (expression->form == Form::matrixFamily && expression->matrixOperation == Kind::sum &&
      expression->operands.back()->form == Form::comprehension) {
    return matchFamily(scope, expression, when);
  }
  if (expression->form == Form::comprehension) {
    const auto &term = scope.entry();
    const auto whenInShape = [&] {
      return llvm::all_of(expression->conditions, [](const FormulaCondition &condition) { return condition; }) &&
             when();
    };
    PatternBindings bindings(expression);
    auto positions = std::exchange(scope.positions, {});
    if (term.kind == Kind::comp && scope.projectFormula) {
      if (const auto projected = scope.projectFormula(scope, term.formula, expression->operands.front())) {
        if (*projected && whenInShape() && !scope.failed) {
          return true;
        }
        bindings.restore();
        scope.positions = std::move(positions);
        return false;
      }
    }
    if (const auto binder = entryBinder(pattern); binder && scope.selectedFactor) {
      bindings.restore();
      scope.positions = std::move(positions);
      return matchEntryBinder(scope, *binder, whenInShape);
    }
    const bool matched = [&] {
      const auto &entry = expression->operands.front();
      if (!expression->diagonal)
        return matchEntry(scope, entry, whenInShape);
      if (term.kind != Kind::comp)
        return false;
      const auto factors = scope.answer(scope.queries.diagonalWeight(term, scope.env));
      if (!factors || !*factors)
        return false;
      const auto weight = scope.answer(Build(scope.queries).product(**factors));
      return weight && matchFormula(scope, *weight, Formula(entry), true) && whenInShape();
    }() && !scope.failed;
    if (!matched) {
      bindings.restore();
      scope.positions = std::move(positions);
    }
    return matched;
  }
  if (expression->form == Form::matrixSum && expression->operands.size() == 2 &&
      expression->operands.front()->form == Form::repeatedMatrix) {
    return matchMatrixGroups(scope, expression, when);
  }
  const auto &term = scope.queries.terms().at(scope.term);
  if (expression->form == Form::matrixSum && term.kind == Kind::add && expression->operands.size() == 1 &&
      expression->operands.front()->form == Form::matrix) {
    const auto &sum = expression->operands.front();
    scope.attach(sum);
    sum->matrices.push_back(scope.term);
    return when() && !scope.failed;
  }
  return matchesMatrix(scope, scope.term, pattern, when);
}

} // namespace marble::normalize::declaration
