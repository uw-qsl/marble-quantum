// Reading a header's requirements and conditions as the matcher's conditions, and the queries a header asks
// of another rule (HeaderReading.h).

#include "Normalize/Declarations/HeaderReadingSupport.h"
#include "Normalize/Declarations/IndexImages.h"
#include "Normalize/RuleAdapter.h"
#include "marble/Support/Check.h"
#include "marble/math/ExactExpr.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/SaveAndRestore.h"

#include <functional>

namespace marble::normalize::declaration {

using namespace header_reading;

namespace header_reading {

bool knownEven(const Formula &value) {
  auto *scope = scopeOf(FrameworkAccess::expression(value));
  const auto id = scope ? valueOf(*scope, value) : std::nullopt;
  return id && scope->answer(scope->queries.even(scope->entry(), scope->env, *id)).value_or(false);
}

static std::optional<math::Rational> exactRational(const Formula &value) {
  auto *scope = scopeOf(FrameworkAccess::expression(value));
  const auto id = scope ? valueOf(*scope, value) : std::nullopt;
  if (!id) {
    return std::nullopt;
  }
  math::ExactExprs exact(scope->queries.context(), scope->queries.formulas());
  return exact.rational(exact.scalar(*id));
}

bool rationalByValue(const Formula &value) { return exactRational(value).has_value(); }

bool readsAParameter(const Formula &value) {
  auto *scope = scopeOf(FrameworkAccess::expression(value));
  if (!scope) {
    scope = FrameworkAccess::currentScope();
  }
  const auto id = scope ? valueOf(*scope, value) : std::nullopt;
  if (!id) {
    return false;
  }
  const auto canonical =
      scope->queries.answered(math::canonical(scope->queries.context(), scope->queries.formulas(), *id));
  return mlir::succeeded(canonical) && !scope->queries.context().constant_value(*canonical);
}

// The rule an applies<R> or rewritten_by<R> names; null where it is not registered.
const normalize::Rule *namedRule(const Node &node) {
  return node.rule == nullptr ? nullptr : static_cast<const RuleIdentity *>(node.rule)->target();
}

FormulaCondition appliesNow(const normalize::Rule *rule, const Matrix &input, bool scheduled) {
  if (rule == nullptr) {
    return FormulaCondition(std::function<ConditionAnswer(bool, math::Tri)>(
        [](bool, math::Tri) { return ConditionAnswer(std::string_view("a rule that is not registered")); }));
  }
  return detail::appliesToWritten(input, [rule, scheduled](Scope &scope, TermId term) -> std::optional<bool> {
    if (scheduled) {
      return scope.answer(
          couldApplyNow(*rule, scope.queries, term, scope.env, Operands::readAsTheyStand, scope.orientation));
    }
    const auto matched =
        scope.answer(rule->match(scope.queries, term, scope.env, Operands::readAsTheyStand, scope.orientation));
    if (!matched) {
      return std::nullopt;
    }
    if (term == scope.term) {
      addNestedReads(scope, matched->reads);
    }
    return llvm::any_of(matched->redexes, [](const Redex &redex) { return !redex.patternRefusal; });
  });
}

// `input` as `rule` rewrites it now: its right side at its first match its schedule allows, `input` itself where there
// is none.
Matrix rewrittenBy(const normalize::Rule *rule, const Matrix &input, bool scheduled) {
  return compose(input, [rule, scheduled](Build &build, TermId term, const Env &env) -> mlir::FailureOr<TermId> {
    return rule == nullptr ? mlir::FailureOr<TermId>(term) : composedRightSide(build, *rule, term, env, scheduled);
  });
}

} // namespace header_reading

// A header's terms are read by descending through them: as deep as the terms of one case nest, a depth fixed by the
// header's own text when it is compiled, never by the program being compiled.
// NOLINTBEGIN(misc-no-recursion)
// A condition inside a bracket, read as a formula: a Matched<Condition>, any condition (Condition{}), a comparison, or
// their negations, conjunctions and disjunctions.
Formula HeaderReading::insideOfBracket(NodeId id, Mode mode) {
  const Node &current = node(id);
  const auto parts = operands(current);
  if (isSlot(current.operation)) {
    return formula(id, mode);
  }
  if (current.operation == Operation::wildcard) {
    return Formula();
  }
  if (isComparison(current.operation)) {
    return bracket(comparison(current, mode));
  }
  if (current.operation == Operation::negation) {
    return !insideOfBracket(parts.front(), mode);
  }
  if (current.operation == Operation::conjunction) {
    return insideOfBracket(parts.front(), mode) * insideOfBracket(parts.back(), mode);
  }
  if (current.operation == Operation::disjunction) {
    return disjunction(insideOfBracket(parts.front(), mode), insideOfBracket(parts.back(), mode));
  }
  if (current.operation == Operation::truth) {
    return Formula(current.literal.magnitude != 0 ? 1 : 0);
  }
  unsupported(current);
  return Formula();
}

Condition HeaderReading::comparison(const Node &current, Mode mode) {
  const auto parts = operands(current);
  Formula &left = formula(parts.front(), mode);
  Formula &right = formula(parts.back(), mode);
  if (current.operation == Operation::equal) {
    return left == right;
  }
  if (current.operation == Operation::unequal) {
    return left != right;
  }
  if (current.operation == Operation::less) {
    return left < right;
  }
  if (current.operation == Operation::atMost) {
    return left <= right;
  }
  if (current.operation == Operation::greater) {
    return left > right;
  }
  return left >= right;
}

FormulaCondition HeaderReading::requirement(NodeId id, const Formula &self) {
  const Node &current = node(id);
  const llvm::SmallVector<NodeId, 2> parts(operands(current));
  const Operation operation = current.operation;
  if (operation == Operation::anyIndex && parts.empty()) {
    return depends_on_at_least_one_index;
  }
  if (operation == Operation::noIndex && parts.empty()) {
    return depends_on_no_index;
  }
  if (operation == Operation::reads && parts.size() == 1) {
    const Operation target = node(parts.front()).operation;
    if (target == Operation::row || target == Operation::column) {
      return depends_on(target == Operation::row ? row : column);
    }
    // The index named here is read, not matched: its first use, not a placeholder of its own.
    const llvm::SaveAndRestore named(readingLeft_, false);
    return depends_on(index(parts.front(), Mode::pattern));
  }
  if (operation == Operation::negation) {
    return !requirement(parts.front(), self);
  }
  if (operation == Operation::conjunction) {
    return requirement(parts.front(), self) && requirement(parts.back(), self);
  }
  if (operation == Operation::disjunction) {
    return requirement(parts.front(), self) || requirement(parts.back(), self);
  }
  if (operation == Operation::matches && parts.size() == 1 && node(parts.front()).sort != Sort::matrix) {
    return matches(formula(parts.front(), Mode::pattern));
  }
  if (operation == Operation::isZero && parts.empty()) {
    return proves(self == Formula(0));
  }
  if (operation == Operation::bitwiseAndXorOf) {
    const auto side = [&](NodeId coordinate) -> Axis {
      return node(coordinate).operation == Operation::row ? row : column;
    };
    return FormulaCondition([value = &self, first = side(parts.front()), second = side(parts.back())] {
      return bitwiseAndXorOf(*value, first, second);
    });
  }
  if (operation == Operation::isEven && parts.empty()) {
    return FormulaCondition([value = &self] { return knownEven(*value); });
  }
  if (operation == Operation::readsOnly && parts.size() == 1) {
    // The index named here is read, not matched: its first use, not a placeholder of its own.
    const llvm::SaveAndRestore named(readingLeft_, false);
    const Index &only = index(parts.front(), Mode::pattern);
    return depends_on_no_index_except(only) && depends_on(only);
  }
  if (operation == Operation::fixedSize && parts.empty()) {
    return parameter_free();
  }
  if (operation == Operation::containsExactlyOne) {
    const Formula *pattern = &formula(parts.front(), Mode::pattern);
    return FormulaCondition([value = &self, pattern] { return contains_exactly_one(*value, *pattern); });
  }
  if (operation == Operation::truth) {
    return constant(current.literal.magnitude != 0);
  }
  unsupported(current);
  return constant(false);
}

std::optional<std::int64_t> HeaderReading::count(NodeId id) {
  const Node &current = node(id);
  const auto parts = operands(current);
  if (current.operation == Operation::integer) {
    return smallInteger(current.literal);
  }
  if (current.operation == Operation::axes) {
    return axesCount(current, Mode::written);
  }
  if (current.operation == Operation::size) {
    const NodeId subjectId = parts.front();
    const Node &subject = node(subjectId);
    // Range(start, end) whose ends are counts, such as row.axes(): end - start, so that a comparison of it is decided
    // exactly (as a count of terms is), not proved of a formula the match does not hold.
    if (subject.operation == Operation::interval && subject.operandCount == 2) {
      const auto ends = operands(subject);
      const auto start = count(ends.front());
      const auto end = start ? count(ends.back()) : std::nullopt;
      if (start && end) {
        return *end - *start;
      }
    }
    if (isSlot(subject.operation) && subject.sort == Sort::formula) {
      const auto &expression = FrameworkAccess::expression(formula(subjectId, Mode::written));
      return static_cast<std::int64_t>(expression->boundFormulas().size());
    }
    if (subject.sort == Sort::matrix) {
      const auto &list = matrixParts(subjectId, Mode::written);
      const auto &value = *FrameworkAccess::expression(list);
      const auto size = value.withoutBoundary ? 1 : value.boundMatrices().size();
      return static_cast<std::int64_t>(size);
    }
    if (subject.operation == Operation::indexImages) {
      return static_cast<std::int64_t>(imagesOf(subjectId, Mode::written).read().size());
    }
    // A list a word makes (factors_of, summands_of, grouped_by_shared_index, ...): its terms.
    if (const Value list = read(subjectId, Mode::written); list.terms != nullptr) {
      return static_cast<std::int64_t>(list.terms->size());
    }
    return std::nullopt;
  }
  if (current.operation == Operation::add || current.operation == Operation::subtract) {
    const auto left = count(parts.front());
    const auto right = left ? count(parts.back()) : std::nullopt;
    if (!left || !right) {
      return std::nullopt;
    }
    return current.operation == Operation::add ? *left + *right : *left - *right;
  }
  return std::nullopt;
}

// product_over(list, bracket(c)) == 1: c holds for every term of the list, asked of one term at a time with the list
// read as that term. The condition is read once here, with the list as a term of its own, so that a construct the
// matcher does not read in it is found before any match.
std::optional<FormulaCondition> HeaderReading::forEveryTerm(const Node &comparison) {
  const auto sides = operands(comparison);
  if (sides.size() != 2) {
    return std::nullopt;
  }
  const Node &product = node(sides.front());
  const bool every = comparison.operation == Operation::equal && product.operation == Operation::product;
  if (!every) {
    return std::nullopt;
  }
  const Node &one = node(sides.back());
  const auto parts = operands(product);
  if (product.sort == Sort::matrix || parts.size() != 2 || one.operation != Operation::integer ||
      smallInteger(one.literal) != 1) {
    return std::nullopt;
  }
  const Node &body = node(parts.back());
  if (body.operation != Operation::bracket || body.operandCount != 1 ||
      node(operands(body).front()).sort != Sort::condition) {
    return std::nullopt;
  }
  const NodeId list = parts.front();
  const NodeId condition = operands(body).front();
  if (node(list).sort != Sort::formula) {
    return std::nullopt;
  }
  if (FrameworkAccess::currentScope() == nullptr) {
    if (read(list, Mode::written).terms == nullptr) {
      return std::nullopt;
    }
    const llvm::SaveAndRestore selected(oneTerm_,
                                        std::optional(OneTerm{.list = list.position, .term = &keep(Formula())}));
    written_.clear();
    (void)test(condition);
    written_.clear();
    return constant(false);
  }
  return FormulaCondition(
      std::function<ConditionAnswer(bool, math::Tri)>([this, list, condition](bool, math::Tri sought) {
        ConditionAnswer result(true);
        auto *scope = FrameworkAccess::currentScope();
        const Each<Formula> *terms = read(list, Mode::written).terms;
        if (scope == nullptr || terms == nullptr) {
          return ConditionAnswer(std::string_view("a list read outside a match"));
        }
        llvm::SmallVector<math::ExprId, 4> values;
        for (const FormulaPart &part : FrameworkAccess::expression(*terms)->boundFormulas()) {
          values.push_back(part.value);
        }
        for (const math::ExprId value : values) {
          const llvm::SaveAndRestore selected(
              oneTerm_, std::optional(OneTerm{.list = list.position, .term = &keep(readFormula(*scope, value))}));
          written_.clear();
          const ConditionAnswer answer = test(condition).decide(false, sought);
          written_.clear();
          if (answer.truth == math::Tri::false_) {
            return answer;
          }
          if (answer.truth == math::Tri::unknown) {
            result = answer;
          }
        }
        return result;
      }));
}

// An existential matrix-list condition stops at the first witness.
std::optional<FormulaCondition> HeaderReading::forSomeMatrix(const Node &comparison) {
  if (comparison.operation != Operation::atLeast) {
    return std::nullopt;
  }
  const auto sides = operands(comparison);
  const Node &sum = node(sides.front());
  const Node &threshold = node(sides.back());
  if (sum.operation != Operation::sum || threshold.operation != Operation::integer ||
      smallInteger(threshold.literal) != 1 || node(operands(sum).front()).sort != Sort::matrix) {
    return std::nullopt;
  }
  const auto summands = operands(sum);
  const Node &weighted = node(summands.back());
  if (weighted.operation != Operation::bracket || weighted.operandCount != 1) {
    return std::nullopt;
  }
  const Node &condition = node(operands(weighted).front());
  if (condition.operation != Operation::isIdentity || operands(condition).front() != summands.front()) {
    return std::nullopt;
  }
  return FormulaCondition(
      // A std::function moved into a capture keeps its storage, which its destructor frees; the analyzer
      // loses it in the move.
      // NOLINTNEXTLINE(clang-analyzer-cplusplus.NewDeleteLeaks)
      [answer = test(operands(weighted).front())](bool, math::Tri sought) { return answer.decide(true, sought); });
}

// Matrix-list counts can ask queries or build views. Ask for them only when their comparison is needed.
bool HeaderReading::readsMatrixCount(NodeId id) const {
  llvm::SmallVector<NodeId, 4> pending{id};
  while (!pending.empty()) {
    const Node &part = node(pending.pop_back_val());
    if (part.operation == Operation::size) {
      const Node &subject = node(operands(part).front());
      if (subject.sort == Sort::matrix || subject.operation == Operation::indexImages) {
        return true;
      }
    } else if (part.operation == Operation::add || part.operation == Operation::subtract) {
      llvm::append_range(pending, operands(part));
    }
  }
  return false;
}

FormulaCondition HeaderReading::testComparison(const Node &current) {
  const auto parts = operands(current);
  const auto left = count(parts.front());
  const auto right = left ? count(parts.back()) : std::nullopt;
  if (left && right) {
    return constant(compare(current.operation, *left, *right));
  }
  if (node(parts.front()).sort == Sort::range) {
    FormulaCondition same = range(parts.front(), Mode::written) == range(parts.back(), Mode::written);
    if (current.operation == Operation::equal) {
      return same;
    }
    if (current.operation == Operation::unequal) {
      return !std::move(same);
    }
    unsupported(current);
    return constant(false);
  }
  if (node(parts.front()).sort == Sort::indexImages && current.operation == Operation::equal) {
    return imagesOf(parts.front(), Mode::written) == imagesOf(parts.back(), Mode::written);
  }
  if (FrameworkAccess::currentScope() && llvm::any_of(parts, [this](NodeId side) {
        const auto operation = node(side).operation;
        return (operation == Operation::baseTwoLogarithm || operation == Operation::integerExponent ||
                operation == Operation::degreeIn) &&
               formula(side, Mode::written).empty();
      })) {
    return constant(false);
  }
  return proves(comparison(current, Mode::written));
}

FormulaCondition HeaderReading::test(NodeId id) {
  // A condition's node is read each time it is asked: charged as a node read is (readCharged).
  if (auto *scope = FrameworkAccess::currentScope()) {
    (void)charge(*scope, 1);
  }
  const Node &current = node(id);
  const llvm::SmallVector<NodeId, 2> parts(operands(current));
  const Operation operation = current.operation;
  // !matches(value, 0) asks how the value is written, so a value equal to 0 but written otherwise would pass it.
  if (operation == Operation::negation && parts.size() == 1) {
    const Node &inside = node(parts.front());
    if (inside.operation == Operation::matches && inside.operandCount == 2 &&
        isNumberLiteral(operands(inside).back())) {
      fault(literalMatchSentence, inside.source);
    }
  }
  if (auto every = forEveryTerm(current)) {
    return *std::move(every);
  }
  if (auto someMatrix = forSomeMatrix(current)) {
    return *std::move(someMatrix);
  }
  if (auto some = forSomeTerm(current)) {
    return *std::move(some);
  }
  if (auto word = ruleWordTest(current)) {
    return *std::move(word);
  }
  if (isComparison(operation)) {
    if (FrameworkAccess::currentScope() && llvm::any_of(parts, [this](NodeId side) {
          const auto operation = node(side).operation;
          return readsMatrixCount(side) || operation == Operation::baseTwoLogarithm ||
                 operation == Operation::integerExponent || operation == Operation::degreeIn;
        })) {
      return FormulaCondition(std::function<ConditionAnswer(bool, math::Tri)>(
          [this, id](bool any, math::Tri sought) { return testComparison(node(id)).decide(any, sought); }));
    }
    return testComparison(current);
  }
  if (operation == Operation::truth) {
    return constant(current.literal.magnitude != 0);
  }
  if (operation == Operation::conjunction) {
    // In a match, the right operand is read only where the left one holds, as a C++ && would: a later part may read
    // what an earlier part rules out (substitute(entry, row, 0) of a row of several axes, after row.axes().size() ==
    // 1). Outside a match (unreadConstruct) both are read, so that every construct is checked.
    if (FrameworkAccess::currentScope() == nullptr) {
      return test(parts.front()) && test(parts.back());
    }
    const NodeId right = parts.back();
    return test(parts.front()) &&
           FormulaCondition(std::function<ConditionAnswer(bool, math::Tri)>(
               [this, right](bool any, math::Tri sought) { return test(right).decide(any, sought); }));
  }
  if (operation == Operation::disjunction) {
    return test(parts.front()) || test(parts.back());
  }
  if (operation == Operation::negation) {
    return !test(parts.front());
  }
  if (operation == Operation::reads && parts.size() == 2) {
    const FormulaOperand subject(formula(parts.front(), Mode::written));
    const Operation target = node(parts.back()).operation;
    if (target == Operation::row || target == Operation::column) {
      return depends_on(subject, target == Operation::row ? row : column);
    }
    return depends_on(subject, index(parts.back(), Mode::written));
  }
  if (operation == Operation::anyIndex && parts.size() == 1) {
    return depends_on_at_least_one_index(FormulaOperand(formula(parts.front(), Mode::written)));
  }
  if (auto matrixCondition = testMatrixWord(id)) {
    return *std::move(matrixCondition);
  }
  if (operation == Operation::matches && parts.size() == 1 && readingListCondition_) {
    return matches(formula(parts.front(), Mode::written));
  }
  if (operation == Operation::matches && parts.size() == 2) {
    const Formula *subject = &formula(parts.front(), Mode::written);
    const Formula *pattern = &formula(parts.back(), Mode::pattern);
    const bool placeholder = isSlot(node(parts.back()).operation);
    return FormulaCondition([subject, pattern, placeholder] {
      const auto &expected = FrameworkAccess::expression(*pattern);
      // A placeholder already bound by the left side stands for the term it captured: the same value, compared
      // without a question.
      auto *scope = FrameworkAccess::currentScope();
      if (placeholder && scope && !expected->boundFormulas().empty()) {
        const auto value = valueOf(*scope, *subject);
        const auto captured = valueOf(*scope, *pattern);
        return value && captured && *value == *captured;
      }
      return can_be_written_as(*subject, *pattern);
    });
  }
  if (operation == Operation::wholeNumber) {
    const Formula *value = &formula(parts.front(), Mode::written);
    return FormulaCondition([value] {
      const auto rational = exactRational(*value);
      return rational && rational->is_integer();
    });
  }
  if (operation == Operation::isSum) {
    const Formula *value = &formula(parts.front(), Mode::written);
    return FormulaCondition([value] {
      auto *scope = scopeOf(FrameworkAccess::expression(*value));
      const auto entry = scope ? valueOf(*scope, *value) : std::nullopt;
      const auto *summands = entry ? scope->summands(*entry) : nullptr;
      return summands && summands->size() >= 2;
    });
  }
  if (operation == Operation::scaledBracketSum) {
    const Formula *value = &formula(parts.front(), Mode::written);
    return FormulaCondition([value] { return isSumOfScaledBrackets(*value); });
  }
  if (operation == Operation::fewProductTerms) {
    if (FrameworkAccess::currentScope() == nullptr) {
      (void)terms(parts.front(), Mode::written);
      return constant(false);
    }
    return FormulaCondition(
        [this, list = parts.front()] { return multipliesOutIntoFewTerms(terms(list, Mode::written)); });
  }
  if (operation == Operation::applies && node(parts.front()).sort == Sort::matrix) {
    return appliesNow(namedRule(current), matrix(parts.front(), Mode::written), current.literal.magnitude == 0);
  }
  if (operation == Operation::in) {
    return proves(formula(parts.front(), Mode::written).in(range(parts.back(), Mode::written)));
  }
  if (operation == Operation::splitIntoAxisGroups || operation == Operation::axisGroupsInOrder) {
    const Formula *entry = &formula(parts.front(), Mode::written);
    return FormulaCondition([entry, operation] {
      if (operation == Operation::axisGroupsInOrder) {
        return in_axis_order(*entry);
      }
      const auto groups = groups_of_axes_sharing_a_term(*entry);
      return groups.size() >= 2 && !kron(*entry, groups).empty();
    });
  }
  if (operation == Operation::isDiagonal) {
    // Of entry_comprehension(entry): whether the entry is 0 off the diagonal.
    const Node &matrix = node(parts.front());
    if (matrix.operation != Operation::comprehension || matrix.operandCount != 1) {
      unsupported(current);
      return constant(false);
    }
    const Formula *entry = &formula(operands(matrix).front(), Mode::written);
    return FormulaCondition([entry] { return is_diagonal(*entry); });
  }
  if (operation == Operation::isRational && parts.size() == 1) {
    const Formula *subject = &formula(parts.front(), Mode::written);
    return FormulaCondition([subject] { return rationalByValue(*subject); });
  }
  if (operation == Operation::isEven && parts.size() == 1) {
    const Formula *subject = &formula(parts.front(), Mode::written);
    return FormulaCondition([subject] { return knownEven(*subject); });
  }
  unsupported(current);
  return constant(false);
}
// NOLINTEND(misc-no-recursion)

} // namespace marble::normalize::declaration
