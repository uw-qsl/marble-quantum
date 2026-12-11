#include "Normalize/Declarations/DeclarationReading.h"

#include "Construct/Diagonal.h"
#include "Construct/Registers.h"
#include "Support/PowerOfTwo.h"
#include "marble/math/TraversalFrame.h"

#include <limits>

namespace marble::normalize::declaration {
using marble::declaration::detail::Operation;
using marble::declaration::detail::Sort;

FormulaCondition powerOfTwo(const Formula &number) {
  return FormulaCondition([number](bool, math::Tri) -> ConditionAnswer {
    auto &scope = *FrameworkAccess::currentScope();
    auto &queries = scope.queries;
    const auto &term = scope.entry();
    const ConditionAnswer undecided(std::string_view("whether the supplied number is a power of two"));
    const auto decide = [&](math::PolyId exact, bool positiveInteger) -> ConditionAnswer {
      const auto exponent = compiler::exponentOfTwo(queries.context(), exact);
      if (!exponent)
        return queries.context().constant_value(exact) ? ConditionAnswer(false) : undecided;
      if (std::holds_alternative<math::Integer>(*exponent))
        return true;
      const auto power = std::get<math::PolyId>(*exponent);
      if (!queries.context().is_integral(power))
        return undecided;
      if (positiveInteger)
        return true;
      const auto sign = scope.answer(queries.nonnegative(term, scope.env, power));
      if (!sign || *sign == math::Tri::unknown)
        return undecided;
      return *sign == math::Tri::true_;
    };
    const auto &expression = *FrameworkAccess::expression(number);
    if (expression.declaredRange && expression.declaredRange->side && !expression.declaredRange->low) {
      const auto type = scope.type();
      const auto shape = *expression.declaredRange->side == Axis::row ? type.getRows() : type.getCols();
      const auto extents = scope.answer(queries.extents(shape));
      if (extents && extents->size() == 1)
        return decide(extents->front(), true);
    }
    bool missingRange = false;
    const auto size = valueOf(scope, number, &missingRange);
    if (missingRange)
      return ConditionAnswer(std::string_view("the extent of an unbound range"));
    const auto exact = size ? scope.answer(queries.canonicalIn(term, scope.env, *size)) : std::nullopt;
    return exact ? decide(*exact, false) : undecided;
  });
}

Condition DeclarationReading::comparison(Term term) {
  const auto arguments = operands(term);
  auto left = formula(arguments[0]);
  auto right = formula(arguments[1]);
  const auto operation = node(term).operation;
  if (operation == Operation::equal)
    return std::move(left) == std::move(right);
  if (operation == Operation::unequal)
    return std::move(left) != std::move(right);
  if (operation == Operation::less)
    return std::move(left) < std::move(right);
  if (operation == Operation::atMost)
    return std::move(left) <= std::move(right);
  if (operation == Operation::greater)
    return std::move(left) > std::move(right);
  if (operation == Operation::atLeast)
    return std::move(left) >= std::move(right);
  (void)fault("Use a comparison of two formulas", node(term).source);
  return Formula(0) != Formula(0);
}

std::optional<std::int64_t> DeclarationReading::knownInteger(Term term) {
  const auto &entry = node(term);
  const auto parts = operands(term);
  const auto axes = [&](Term count) -> std::optional<std::int64_t> {
    const auto axis = node(count).operation == Operation::axes ? side(operands(count).front()) : std::nullopt;
    if (!axis)
      return std::nullopt;
    const auto type = scope_.type();
    const auto shape = *axis == Axis::row ? type.getRows() : type.getCols();
    return static_cast<std::int64_t>(shape.getSizes().size());
  };
  if (entry.operation == Operation::closedCount || entry.operation == Operation::varyingCount) {
    const auto *weight = weightFactors(parts.front());
    if (!weight)
      return 0;
    const auto &counted = entry.operation == Operation::closedCount ? weight->constants : weight->reading;
    return static_cast<std::int64_t>(counted.size());
  }
  if (entry.operation == Operation::axes)
    return axes(term);
  if (entry.operation == Operation::size && node(parts.front()).operation == Operation::interval) {
    // The size of Range(0, n), as in row.axes().size().
    const auto bounds = operands(parts.front());
    const auto &first = node(bounds[0]);
    return first.operation == Operation::integer && first.literal.magnitude == 0 ? axes(bounds[1]) : std::nullopt;
  }
  constexpr auto largest = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  if (entry.operation != Operation::integer || entry.literal.magnitude > largest)
    return std::nullopt;
  const auto magnitude = static_cast<std::int64_t>(entry.literal.magnitude);
  return entry.literal.negative ? -magnitude : magnitude;
}

std::optional<std::pair<std::int64_t, std::int64_t>> DeclarationReading::comparedKnownIntegers(Term comparison) {
  const auto parts = operands(comparison);
  const auto written = [&](Term term) { return node(term).operation == Operation::integer; };
  if (parts.size() != 2 || (written(parts[0]) && written(parts[1])))
    return std::nullopt;
  const auto left = knownInteger(parts[0]);
  const auto right = left ? knownInteger(parts[1]) : std::nullopt;
  if (!right)
    return std::nullopt;
  return std::pair(*left, *right);
}

ConditionAnswer DeclarationReading::decide(Term term) {
  using Frame = TraversalFrame<Term, ConditionAnswer>;
  llvm::DenseMap<std::size_t, ConditionAnswer> answers;
  return Frame::run(term, [&](Term question) -> Frame {
    const auto &operation = node(question);
    const auto parts = operands(question);
    if (const auto previous = answers.find(question.position); previous != answers.end())
      co_return previous->second;
    const auto save = [&](ConditionAnswer answer) {
      answers.try_emplace(question.position, answer);
      return answer;
    };
    if (operation.operation == Operation::truth) {
      co_return operation.literal.magnitude != 0;
    }
    if (operation.operation == Operation::negation) {
      co_return save((co_await parts.front()).negated());
    }
    if (operation.operation == Operation::conjunction || operation.operation == Operation::disjunction) {
      const bool either = operation.operation == Operation::disjunction;
      const auto decisive = either ? math::Tri::true_ : math::Tri::false_;
      const auto left = co_await parts[0];
      if (left.truth == decisive)
        co_return save(left);
      const auto right = co_await parts[1];
      co_return save(left.truth == math::Tri::unknown && right.truth != decisive ? left : right);
    }
    if (operation.operation == Operation::hasPredicateSupport)
      co_return save(predicateSupport(parts.front()) != nullptr);
    if (const auto loaded = entryReaderCondition(question))
      co_return save(*loaded);
    if (operation.operation == Operation::allTestsAreComparisons)
      co_return save(predicatePlan(parts.front()) != nullptr);
    if (operation.operation == Operation::allTestsAreConjunctions)
      co_return save(testsAreConjunctions(parts.front()));
    if (operation.operation == Operation::hasIntervalSupport)
      co_return save(intervalSupport(parts.front()).has_value());
    if (const auto counts = comparedKnownIntegers(question)) {
      // The number of a coordinate's axes and a count of factors are known from the matched entry:
      // comparing one with a number needs no proof.
      const auto [left, right] = *counts;
      if (operation.operation == Operation::equal)
        co_return save(left == right);
      if (operation.operation == Operation::unequal)
        co_return save(left != right);
      if (operation.operation == Operation::less)
        co_return save(left < right);
      if (operation.operation == Operation::atMost)
        co_return save(left <= right);
      if (operation.operation == Operation::greater)
        co_return save(left > right);
      if (operation.operation == Operation::atLeast)
        co_return save(left >= right);
    }
    if (operation.operation == Operation::powerOfTwo) {
      co_return save(powerOfTwo(formula(parts.front())).decide(false, math::Tri::unknown));
    }
    if (operation.operation == Operation::equal || operation.operation == Operation::unequal) {
      if (node(parts[0]).sort == Sort::range && node(parts[1]).sort == Sort::range) {
        const auto answer = (range(parts[0]) == range(parts[1])).decide(false, math::Tri::unknown);
        co_return save(operation.operation == Operation::equal ? answer : answer.negated());
      }
      const auto answer = proves(comparison(question)).decide(false, math::Tri::unknown);
      if (answer.truth != math::Tri::unknown) {
        const auto inequality = operation.operation == Operation::unequal;
        if ((answer.truth == math::Tri::true_) == inequality) {
          const auto zero = [&](Term term) {
            const auto &operand = node(term);
            return operand.operation == Operation::integer && operand.literal.magnitude == 0;
          };
          if (zero(parts[0]) || zero(parts[1])) {
            if (const auto value = exactValue(zero(parts[0]) ? parts[1] : parts[0]))
              nonzero_.insert(value->value);
          }
        }
        co_return save(answer);
      }
      const auto left = exactValue(parts[0]);
      const auto right = exactValue(parts[1]);
      if (!left || !right)
        co_return save(answer);
      const auto equal = exact_.equals(*left, *right);
      if (equal == math::Truth::unknown)
        co_return save(answer);
      co_return save((equal == math::Truth::yes) == (operation.operation == Operation::equal));
    }
    if (operation.operation == Operation::less || operation.operation == Operation::atMost ||
        operation.operation == Operation::greater || operation.operation == Operation::atLeast) {
      co_return save(proves(comparison(question)).decide(false, math::Tri::unknown));
    }
    if (operation.operation == Operation::matches && parts.size() == 2)
      co_return save(matches(formula(parts[0]), formula(parts[1])));
    if (operation.operation == Operation::in) {
      co_return save(proves(formula(parts[0]).in(range(parts[1]))).decide(false, math::Tri::unknown));
    }
    if (operation.operation == Operation::anyIndex || operation.operation == Operation::noIndex) {
      const auto value = valueOf(scope_, formula(parts.front()));
      if (!value)
        co_return save(ConditionAnswer(std::string_view("which indices the formula reads")));
      const auto &formulas = scope_.queries.formulas();
      const bool indexed = math::reads_free(formulas, *value) || math::free_bound(formulas, *value) != 0;
      co_return save(indexed == (operation.operation == Operation::anyIndex));
    }
    if (operation.operation == Operation::reads) {
      if (const auto axis = side(parts.back()))
        co_return save(reads(formula(parts.front()), *axis));
      co_return save(reads_axis(formula(parts.front()), formula(parts.back())));
    }
    {
      co_return fault("Use a supported construction condition", operation.source);
    }
  });
}

bool DeclarationReading::holds(Term term) {
  const auto answer = decide(term);
  if (answer.truth == math::Tri::unknown && scope_.undecidedConstructionReason &&
      scope_.undecidedConstructionReason->empty())
    *scope_.undecidedConstructionReason = answer.reason;
  return answer.truth == math::Tri::true_;
}

} // namespace marble::normalize::declaration
