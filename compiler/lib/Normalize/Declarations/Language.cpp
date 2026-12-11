#include "Normalize/Declarations/LegacyRuleShape.h"
#include "Normalize/Declarations/Matching.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/SaveAndRestore.h"

#include "marble/math/Decide.h"
#include "marble/math/Formula.h"
#include "marble/math/Rewrite.h"

#include <algorithm>
#include <ranges>

namespace marble::normalize::declaration {
namespace {

const ExpressionRef &expressionOf(const Matrix &matrix) { return FrameworkAccess::expression(matrix); }

ExpressionRef node(Form form, std::initializer_list<ExpressionRef> operands = {}) {
  return std::make_shared<Expression>(Expression{.form = form, .operands = operands});
}

Formula operation(math::FormulaOp op, std::initializer_list<ExpressionRef> operands) {
  auto expression = node(Form::formulaOperation, operands);
  expression->operation = op;
  return Formula(std::move(expression));
}

Formula grouped(Form form, llvm::ArrayRef<Formula> operands) {
  auto expression = node(form);
  for (const Formula &part : operands) {
    expression->operands.push_back(FrameworkAccess::expression(part));
  }
  return Formula(std::move(expression));
}

bool anyFormulaPart(const ExpressionRef &expression, llvm::function_ref<bool(const Expression &)> visit) {
  std::vector<ExpressionRef> pending{expression};
  while (!pending.empty()) {
    const auto current = std::move(pending.back());
    pending.pop_back();
    if (current->form == Form::formula || current->form == Form::writtenFormula) {
      if (visit(*current)) {
        return true;
      }
    } else {
      pending.insert(pending.end(), current->operands.rbegin(), current->operands.rend());
    }
  }
  return false;
}

} // namespace

void assignPattern(const ExpressionRef &target, const ExpressionRef &pattern) {
  if (target == pattern) {
    return;
  }
  llvm::SmallVector<ExpressionRef> pending{pattern};
  llvm::SmallDenseSet<const Expression *, 8> seen;
  const auto reference = std::make_shared<Expression>(Expression{.form = Form::recursivePattern, .recursive = target});
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    if (!seen.insert(part.get()).second) {
      continue;
    }
    for (auto &operand : part->operands) {
      if (operand == target) {
        operand = reference;
      } else {
        pending.push_back(operand);
      }
    }
  }
  *target = *pattern;
}

Formula::Formula(std::initializer_list<Reading> readings) : expression_(node(Form::formula)) {
  expression_->readings.assign(readings);
}

Formula::Formula(Reading reading) : Formula() { expression_->readings.push_back(std::move(reading)); }

void Formula::addCondition(FormulaCondition condition) {
  if (const auto &reading = condition.reading()) {
    expression_->readings.push_back(*reading);
  } else {
    expression_->conditions.push_back(std::move(condition));
  }
}

Formula::Formula(FormulaCondition condition) : Formula() { addCondition(std::move(condition)); }

Formula::Formula(Reading reading, FormulaCondition condition) : Formula(std::move(reading)) {
  addCondition(std::move(condition));
}

Formula::Formula(std::int64_t number) : expression_(node(Form::writtenFormula)) { expression_->literal = number; }

Formula::Formula(FormulaCategory category) : Formula() { expression_->category = category; }

Formula::Formula(FormulaCategory category, const Formula &pattern) : Formula(category) {
  expression_->operands.push_back(FrameworkAccess::expression(pattern));
}

Formula::Formula(FormulaCategory category, FormulaCondition condition) : Formula(std::move(condition)) {
  expression_->category = category;
}

Formula::Formula(FormulaCategory category, Reading reading) : Formula(std::move(reading)) {
  expression_->category = category;
}

bool Formula::empty() const {
  return !anyFormulaPart(
      expression_, [](const Expression &part) { return part.literal || part.index || !part.boundFormulas().empty(); });
}

bool Formula::captured_any_factor() const {
  return anyFormulaPart(expression_, [](const Expression &part) { return !part.boundFormulas().empty(); });
}

Index::Index(std::initializer_list<Reading> readings) : Formula(readings) {
  FrameworkAccess::expression(*this)->category = FormulaCategory::index;
}

Index::Index(FormulaCondition condition) : Formula(std::move(condition)) {
  FrameworkAccess::expression(*this)->category = FormulaCategory::index;
}

Range Index::range(this const Index &index) {
  Range result{};
  result.indexSource_ = &index;
  return result;
}

namespace {

bool checkingConstructionMember() {
  const auto *scope = FrameworkAccess::currentScope();
  return scope && scope->undecidedConstructionReason;
}

} // namespace

FormulaCondition operator==(Range left, Range right) {
  return FormulaCondition([left = std::move(left), right = std::move(right)](bool, math::Tri) -> ConditionAnswer {
    const auto leftLower = left.lower_bound();
    const auto rightLower = right.lower_bound();
    const auto sameEndpoint = [](const Formula &a, const Formula &b) -> ConditionAnswer {
      const auto first = FrameworkAccess::expression(a)->literal;
      const auto second = FrameworkAccess::expression(b)->literal;
      if (first && second)
        return first == second;
      if (same_as_written(a, b))
        return true;
      return checkingConstructionMember() ? proves(a == b).decide() : ConditionAnswer(false);
    };
    auto answer =
        leftLower || rightLower ? sameEndpoint(leftLower.value_or(0), rightLower.value_or(0)) : ConditionAnswer(true);
    if (answer.truth == math::Tri::false_)
      return answer;
    if (!checkingConstructionMember() && !leftLower && !rightLower) {
      const auto first = left.indexExpression();
      const auto second = right.indexExpression();
      if (first && second)
        return same_range(first, second);
    }
    const auto leftUpper = left.upper_bounds();
    const auto rightUpper = right.upper_bounds();
    if (!leftUpper || !rightUpper)
      return ConditionAnswer(std::string_view("the extent of an unbound range"));
    if (leftUpper->size() != rightUpper->size())
      return false;
    for (const auto &[a, b] : llvm::zip_equal(*leftUpper, *rightUpper)) {
      const auto endpoint = sameEndpoint(a, b);
      if (endpoint.truth == math::Tri::false_)
        return endpoint;
      if (answer.truth == math::Tri::true_)
        answer = endpoint;
    }
    return answer.truth == math::Tri::unknown
               ? ConditionAnswer(std::string_view("whether the supplied ranges are equal"))
               : answer;
  });
}

Index::Index(const Range &range) : Index() {
  FrameworkAccess::expression(*this)->formulaBinder = true;
  FrameworkAccess::expression(*this)->declaredRange = range;
  FrameworkAccess::expression(*this)->operands.push_back(FrameworkAccess::expression(range.size()));
}

Reading reads(const Index &index) {
  return {.axis = any_index, .required = true, .index = FrameworkAccess::expression(index)};
}
Reading does_not_read(const Index &index) {
  return {.axis = any_index, .required = false, .index = FrameworkAccess::expression(index)};
}

Number::Number(std::initializer_list<Reading> readings) : Formula(readings) {
  FrameworkAccess::expression(*this)->category = FormulaCategory::number;
}

Number::Number(FormulaCondition condition) : Number() {
  FrameworkAccess::expression(*this)->conditions.push_back(std::move(condition));
}

Number::Number(FormulaCategory category) : Number() {
  FrameworkAccess::expression(*this)->category =
      category == FormulaCategory::integral ? FormulaCategory::integerLiteral : category;
}

Number::Number(FormulaCategory category, FormulaCondition condition) : Number(std::move(condition)) {
  FrameworkAccess::expression(*this)->category =
      category == FormulaCategory::integral ? FormulaCategory::integerLiteral : category;
}

Number::Number(Any<LiteralChoices> choices) : Number() {
  FrameworkAccess::expression(*this)->choices = std::move(choices.values);
  if (literalChoices) {
    literalChoices->push_back(FrameworkAccess::expression(*this));
  }
}

std::optional<std::int64_t> Number::literal() const { return FrameworkAccess::expression(*this)->literal; }

Matrix::Matrix(std::initializer_list<Reading> readings) : expression_(node(Form::matrix)) {
  expression_->readings.assign(readings);
}

Matrix::Matrix(FormulaCondition condition) : Matrix() {
  if (condition.reading()) {
    expression_->readings.push_back(*condition.reading());
  } else {
    expression_->conditions.push_back(std::move(condition));
  }
}

bool Matrix::empty() const {
  return expression_->boundMatrices().empty() && !expression_->withoutBoundary && !expression_->buildMatrix;
}

Formula operator*(const Formula &left, const Formula &right) {
  return Formula(node(Form::formulaProduct, {FrameworkAccess::expression(left), FrameworkAccess::expression(right)}));
}
Formula operator+(const Formula &left, const Formula &right) {
  return Formula(node(Form::formulaSum, {FrameworkAccess::expression(left), FrameworkAccess::expression(right)}));
}
Formula &operator+=(Formula &left, const Formula &right) {
  left = left + right;
  return left;
}
Formula operator-(const Formula &left, const Formula &right) {
  return operation(math::FormulaOp::sub, {FrameworkAccess::expression(left), FrameworkAccess::expression(right)});
}

Formula operator-(const Formula &operand) {
  return operation(math::FormulaOp::neg, {FrameworkAccess::expression(operand)});
}

Formula operator/(const Formula &numerator, const Formula &denominator) {
  return operation(math::FormulaOp::quotient,
                   {FrameworkAccess::expression(numerator), FrameworkAccess::expression(denominator)});
}

Formula operator&(const Formula &left, const Formula &right) {
  return operation(math::FormulaOp::bit_and, {FrameworkAccess::expression(left), FrameworkAccess::expression(right)});
}

Formula operator^(const Formula &left, const Formula &right) {
  return operation(math::FormulaOp::bit_xor, {FrameworkAccess::expression(left), FrameworkAccess::expression(right)});
}

Formula operator>>(const Formula &value, const Formula &shift) {
  return operation(math::FormulaOp::shr, {FrameworkAccess::expression(value), FrameworkAccess::expression(shift)});
}

Formula power(const Formula &base, const Formula &exponent) {
  return operation(math::FormulaOp::pow, {FrameworkAccess::expression(base), FrameworkAccess::expression(exponent)});
}

Formula phase(const Formula &exponent, const Formula &modulus) {
  return operation(math::FormulaOp::phase,
                   {FrameworkAccess::expression(exponent), FrameworkAccess::expression(modulus)});
}

Formula mod(const Formula &value, const Formula &modulus) {
  return operation(math::FormulaOp::mod, {FrameworkAccess::expression(value), FrameworkAccess::expression(modulus)});
}

Formula parity(const Formula &value) {
  return operation(math::FormulaOp::parity, {FrameworkAccess::expression(value)});
}

Formula product_over(const Formula &size, const Formula &body) {
  return Formula(node(Form::formulaFamily, {FrameworkAccess::expression(size), FrameworkAccess::expression(body)}));
}

Formula exp(const Formula &exponent) {
  return operation(math::FormulaOp::exp, {FrameworkAccess::expression(exponent)});
}

Formula pi() { return operation(math::FormulaOp::pi, {}); }

Formula im() { return operation(math::FormulaOp::im, {}); }

Formula product_over(const Each<Formula> &parts, const Formula &body) {
  return Formula(node(Form::eachProduct, {FrameworkAccess::expression(parts), FrameworkAccess::expression(body)}));
}

Formula product_over(const Index &index, const Formula &body) {
  const auto &declared = FrameworkAccess::expression(index)->declaredRange;
  return product_over(declared ? declared->size() : index.range().size(), body);
}

Formula as_value(const Formula &formula, FormulaTransform transform) {
  auto expression = node(Form::writtenFormula, {FrameworkAccess::expression(formula)});
  expression->transform = transform;
  return Formula(std::move(expression));
}

Formula sum(llvm::ArrayRef<Formula> parts) { return grouped(Form::formulaSum, parts); }
Formula product(llvm::ArrayRef<Formula> parts) { return grouped(Form::formulaProduct, parts); }
Range::Range(Formula lower, Formula upper) : Range(std::move(upper)) {
  if (FrameworkAccess::expression(lower)->literal != 0) {
    low = std::move(lower);
  }
}

Range Range::ofIndex(ExpressionRef subject) {
  Range result{};
  result.indexSource_ = std::move(subject);
  return result;
}

ExpressionRef Range::indexExpression() const {
  if (const auto *slot = std::get_if<const Index *>(&indexSource_))
    return FrameworkAccess::expression(**slot);
  if (const auto *subject = std::get_if<ExpressionRef>(&indexSource_))
    return *subject;
  return {};
}

Formula Range::size() const {
  if (!side && std::holds_alternative<std::monostate>(indexSource_)) {
    return low ? extents.front() - *low : product(extents);
  }
  auto expression = node(Form::rangeSize);
  expression->declaredRange = *this;
  return Formula(std::move(expression));
}

const Range *Range::shifted_range() const {
  const Range *range = this;
  llvm::SmallDenseSet<const Expression *, 2> seen;
  while (const auto subject = range->indexExpression()) {
    if (!seen.insert(subject.get()).second)
      return nullptr;
    const auto &declared = subject->matched().declaredRange;
    if (!declared) {
      return nullptr;
    }
    range = &*declared;
  }
  return range->low ? range : nullptr;
}

std::optional<Formula> Range::lower_bound() const {
  const auto *shifted = shifted_range();
  return shifted ? shifted->low : std::nullopt;
}

std::optional<llvm::SmallVector<Formula>> Range::values() const {
  if (const auto *shifted = shifted_range()) {
    return llvm::SmallVector<Formula>{shifted->size()};
  }
  return upper_bounds();
}

std::optional<llvm::SmallVector<Formula>> Range::upper_bounds() const {
  if (const auto *shifted = shifted_range()) {
    return shifted->extents;
  }
  const Range *range = this;
  llvm::SmallDenseSet<const Expression *, 2> seen;
  while (const auto subject = range->indexExpression()) {
    if (!seen.insert(subject.get()).second) {
      return std::nullopt;
    }
    const auto &expression = *subject;
    llvm::SmallVector<Formula> sizes;
    const auto &bound = expression.matched();
    auto *scope = &expression == &bound ? expression.scope : FrameworkAccess::currentScope();
    if (scope && bound.index) {
      for (const auto extent : bound.index->shape.getSizes()) {
        sizes.push_back(readFormula(*scope, extent));
      }
      return sizes;
    }
    if (!bound.declaredRange) {
      return std::nullopt;
    }
    range = &*bound.declaredRange;
  }
  if (range->side) {
    const auto *scope = FrameworkAccess::currentScope();
    if (!scope)
      return std::nullopt;
    const auto type = scope->type();
    const auto dimensions = (*range->side == Axis::row ? type.getRows() : type.getCols()).getSizes();
    llvm::SmallVector<Formula> sizes;
    for (const auto extent : dimensions) {
      sizes.push_back(readFormula(*FrameworkAccess::currentScope(), extent));
    }
    return sizes;
  }
  return range->extents;
}

Coordinate::operator Formula() const {
  auto expression = node(Form::coordinate);
  expression->side = side_;
  return Formula(std::move(expression));
}

Formula Coordinate::axis(std::size_t component) const {
  auto expression = node(Form::coordinate);
  expression->side = side_;
  expression->axisComponent = component;
  return Formula(std::move(expression));
}

llvm::SmallVector<Formula> Coordinate::axes() const {
  const auto *scope = FrameworkAccess::currentScope();
  if (!scope) {
    return {};
  }
  const auto type = scope->type();
  const auto dimensions = (side_ == Axis::row ? type.getRows() : type.getCols()).getSizes();
  llvm::SmallVector<Formula> result;
  for (std::size_t component = 0; component < dimensions.size(); ++component) {
    result.push_back(axis(component));
  }
  return result;
}

Range Coordinate::range() const {
  Range result{};
  result.side = side_;
  return result;
}

Condition operator==(Coordinate left, Coordinate right) {
  return static_cast<Formula>(left) == static_cast<Formula>(right);
}

Formula bracket(const Condition &condition) {
  const auto op = [&] {
    switch (condition.comparison) {
    case Relation::equal:
      return math::FormulaOp::eq;
    case Relation::notEqual:
      return math::FormulaOp::ne;
    case Relation::less:
      return math::FormulaOp::lt;
    case Relation::atLeast:
      return math::FormulaOp::ge;
    }
    std::unreachable();
  }();
  return operation(op, {FrameworkAccess::expression(condition.left.formula()),
                        FrameworkAccess::expression(condition.right.formula())});
}

Formula Comparison::operator()(const Formula &left, const Formula &right) const {
  auto expression =
      node(Form::formulaOperation, {FrameworkAccess::expression(left), FrameworkAccess::expression(right)});
  expression->comparison = operation_;
  return Formula(std::move(expression));
}

Comparison Comparison::reversed() const {
  Comparison result;
  if (!*operation_) {
    return result;
  }
  using enum math::FormulaOp;
  const auto op = **operation_;
  *result.operation_ = op == lt ? gt : op == le ? ge : op == gt ? lt : op == ge ? le : op;
  return result;
}

Formula operator!(const Formula &condition) {
  return Formula(node(Form::negatedBracket, {FrameworkAccess::expression(condition)}));
}

Formula disjunction(const Formula &left, const Formula &right) {
  return operation(math::FormulaOp::logical_or,
                   {FrameworkAccess::expression(left), FrameworkAccess::expression(right)});
}

Matrix written(const Matrix &pattern) {
  auto expression = std::make_shared<Expression>(*FrameworkAccess::expression(pattern));
  expression->written = true;
  return Matrix(std::move(expression));
}

Matrix operator*(const Formula &factor, const Matrix &body) {
  return Matrix(node(Form::scale, {FrameworkAccess::expression(factor), FrameworkAccess::expression(body)}));
}
Matrix operator+(const Matrix &left, const Matrix &right) {
  auto expression = node(Form::matrixSum, {FrameworkAccess::expression(left), FrameworkAccess::expression(right)});
  expression->matrixOperation = Kind::add;
  return Matrix(std::move(expression));
}
namespace {

Matrix matrixOperation(Form form, Kind kind, std::initializer_list<ExpressionRef> operands) {
  auto expression = node(form, operands);
  expression->matrixOperation = kind;
  return Matrix(std::move(expression));
}

} // namespace

Matrix operator*(const Matrix &left, const Matrix &right) {
  return matrixOperation(Form::matrixJoin, Kind::matmul,
                         {FrameworkAccess::expression(left), FrameworkAccess::expression(right)});
}
Matrix kron(const Matrix &left, const Matrix &right) {
  return matrixOperation(Form::matrixJoin, Kind::kron,
                         {FrameworkAccess::expression(left), FrameworkAccess::expression(right)});
}
Matrix kron(const Matrix &before, const Matrix &middle, const Matrix &after) {
  return matrixOperation(
      Form::matrixJoin, Kind::kron,
      {FrameworkAccess::expression(before), FrameworkAccess::expression(middle), FrameworkAccess::expression(after)});
}
Matrix sum_over(const Matrix &part, const Matrix &body) {
  return matrixOperation(Form::eachMatrix, Kind::add,
                         {FrameworkAccess::expression(part), FrameworkAccess::expression(body)});
}
Matrix direct_sum_over(const Index &index, const Matrix &body) {
  return matrixOperation(Form::matrixFamily, Kind::dsum,
                         {FrameworkAccess::expression(index), FrameworkAccess::expression(body)});
}

Matrix entry_comprehension(const Formula &entry) {
  return Matrix(node(Form::comprehension, {FrameworkAccess::expression(entry)}));
}
Formula as_written(const Formula &parts) {
  return Formula(node(Form::writtenOrder, {FrameworkAccess::expression(parts)}));
}
Formula sum_over(const Formula &part, const Formula &body) {
  return Formula(node(Form::eachSum, {FrameworkAccess::expression(part), FrameworkAccess::expression(body)}));
}
Formula sum_over(const Index &index, const Formula &body) {
  return Formula(node(Form::indexSum, {FrameworkAccess::expression(index), FrameworkAccess::expression(body)}));
}
RangeCondition Formula::in(const Range &range) const {
  if (auto lower = range.lower_bound()) {
    const auto upper = range.upper_bounds();
    if (upper && !upper->empty()) {
      return {.value = *this, .low = *std::move(lower), .high = upper->front()};
    }
  }
  if (auto subject = range.indexExpression()) {
    return {.index = std::move(subject), .value = *this};
  }
  return {.value = *this, .low = Formula(0), .high = range.size()};
}
Formula bracket(const RangeCondition &condition) {
  if (!condition.index) {
    return bracket(condition.value >= condition.low) * bracket(condition.value < condition.high);
  }
  return Formula(node(Form::rangeBracket, {condition.index, FrameworkAccess::expression(condition.value)}));
}
Matrix product_over(const Each<Formula> &part, const Matrix &body) {
  return matrixOperation(Form::eachMatrix, Kind::matmul,
                         {FrameworkAccess::expression(part), FrameworkAccess::expression(body)});
}
Matrix product_over(const Matrix &part, const Matrix &body) {
  return matrixOperation(Form::eachMatrix, Kind::matmul,
                         {FrameworkAccess::expression(part), FrameworkAccess::expression(body)});
}
Matrix sum_over(const Formula &part, const Matrix &body) {
  return matrixOperation(Form::eachMatrix, Kind::add,
                         {FrameworkAccess::expression(part), FrameworkAccess::expression(body)});
}
Matrix sum_over(const Index &index, const Matrix &body) {
  const auto &expression = *FrameworkAccess::expression(body);
  Matrix operand = body;
  if (FrameworkAccess::currentScope() && FrameworkAccess::expression(index)->declaredRange &&
      expression.form == Form::scale) {
    const Formula weight = as_value(Formula(expression.operands.front()), index);
    if (!weight.empty()) {
      const auto factor = valueOf(*FrameworkAccess::currentScope(), weight);
      const Matrix value(expression.operands.back());
      // Only the index unit disappears. A scalar unit keeps the coefficient's sort.
      if (factor) {
        operand = math::is_one(FrameworkAccess::currentScope()->queries.formulas(), *factor)
                      ? value
                      : written_scale(weight, value);
      }
    }
  }
  return matrixOperation(Form::matrixFamily, Kind::sum,
                         {FrameworkAccess::expression(index), FrameworkAccess::expression(operand)});
}
Matrix product(llvm::ArrayRef<Matrix> values) {
  auto expression = node(Form::writtenMatrix);
  llvm::append_range(expression->operands, values | std::views::transform(&expressionOf));
  return Matrix(std::move(expression));
}

Matrix kron(llvm::ArrayRef<Term> factors) {
  auto expression = node(Form::matrixJoin);
  expression->matrixOperation = Kind::kron;
  llvm::append_range(expression->operands, factors | std::views::transform(&expressionOf));
  return Matrix(std::move(expression));
}

Matrix kron_over(const Matrix &part, const Matrix &body) {
  return matrixOperation(Form::eachMatrix, Kind::kron,
                         {FrameworkAccess::expression(part), FrameworkAccess::expression(body)});
}

Matrix kron(const Each<Matrix> &factors) {
  auto pattern = kron_over(factors, factors);
  FrameworkAccess::expression(pattern)->acceptSingleton = true;
  return pattern;
}

namespace {

Matrix productBoundary(Form form, const Matrix &whole, bool last, std::optional<Matrix> pattern = std::nullopt) {
  auto expression = pattern ? node(form, {FrameworkAccess::expression(whole), FrameworkAccess::expression(*pattern)})
                            : node(form, {FrameworkAccess::expression(whole)});
  expression->lastBoundary = last;
  return Matrix(std::move(expression));
}

} // namespace

Matrix product(const Matrix &left, const Matrix &right) {
  const auto &first = FrameworkAccess::expression(left);
  const auto &last = FrameworkAccess::expression(right);
  if ((first->form == Form::matrix) == (last->form == Form::matrix)) {
    return left * right;
  }
  const bool lastIsPattern = first->form == Form::matrix;
  auto result = lastIsPattern ? productBoundary(Form::productBoundary, left, true, right)
                              : productBoundary(Form::productBoundary, right, false, left);
  FrameworkAccess::expression(result)->bindsRemainder = true;
  return result;
}

Matrix deferred_matrix(std::function<mlir::FailureOr<TermId>(Build &)> build) {
  auto expression = node(Form::deferredMatrix);
  expression->buildMatrix = std::move(build);
  return Matrix(std::move(expression));
}

Matrix sum(llvm::ArrayRef<Matrix> summands) {
  auto expression = node(Form::matrixSum);
  expression->matrixOperation = Kind::add;
  llvm::append_range(expression->operands, summands | std::views::transform(&expressionOf));
  return Matrix(std::move(expression));
}

std::vector<ExpressionRef> operands(const ExpressionRef &expression, Form form) {
  std::vector<ExpressionRef> pending = {expression};
  std::vector<ExpressionRef> result;
  while (!pending.empty()) {
    auto current = std::move(pending.back());
    pending.pop_back();
    if (current->form == form && current->matrixOperation == expression->matrixOperation) {
      pending.insert(pending.end(), current->operands.rbegin(), current->operands.rend());
    } else {
      result.push_back(std::move(current));
    }
  }
  return result;
}

std::size_t boundOccurrences(const Matrix &matrix) {
  std::size_t size = 0;
  anyFormulaPart(FrameworkAccess::expression(matrix), [&](const Expression &part) {
    if (part.separate) {
      size = std::max(size, part.boundFormulas().size());
    }
    return false;
  });
  return size;
}

Scope *scopeOf(const ExpressionRef &expression) {
  std::vector<const Expression *> pending = {expression.get()};
  while (!pending.empty()) {
    const Expression *current = pending.back();
    pending.pop_back();
    if (&current->matched() != current) {
      return FrameworkAccess::currentScope();
    }
    if (current->scope) {
      return current->scope;
    }
    if ((current->form == Form::rangeSize || current->form == Form::coordinate) && FrameworkAccess::currentScope()) {
      return FrameworkAccess::currentScope();
    }
    for (const auto &operand : current->operands) {
      pending.push_back(operand.get());
    }
  }
  return nullptr;
}

bool reads(const Formula &formula, Axis axis, ReadingView view) {
  Scope *scope = scopeOf(FrameworkAccess::expression(formula));
  if (!scope) {
    return false;
  }
  if (view == ReadingView::written) {
    const auto value = valueOf(*scope, formula);
    if (!value) {
      return false;
    }
    const auto names = math::free_variables(scope->queries.formulas(), *value);
    const auto &term = scope->entry();
    return axis == any_index ? !names.empty() : llvm::is_contained(names, axis == row ? term.row : term.col);
  }
  return anyFormulaPart(FrameworkAccess::expression(formula), [&](const Expression &operand) {
    return std::ranges::any_of(operand.boundFormulas(), [&](const FormulaPart &part) {
      if (axis == any_index) {
        const auto read = scope->reads(part.value);
        return read && !read->empty();
      }
      const auto read = scope->reading(part.value);
      const auto side = axis == row ? math::Reading::row_only : math::Reading::column_only;
      return read == side || read == math::Reading::mixed;
    });
  });
}

bool reads_axis(const Formula &formula, const Formula &index) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  const auto variable = scope ? valueOf(*scope, index) : std::nullopt;
  if (!value || !variable) {
    return false;
  }
  const auto &named = math::node(scope->queries.formulas(), *variable);
  const auto axes = scope->reads(*value);
  return axes && named.op == math::FormulaOp::variable &&
         llvm::is_contained(*axes, math::Axis{.name = named.name, .path = named.path});
}

bool reads_only(const Formula &formula, Coordinate first, Coordinate second) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  const auto axes = value ? scope->reads(*value) : std::nullopt;
  if (!axes) {
    return false;
  }
  const auto &term = scope->queries.terms().at(scope->term);
  const auto &firstName = static_cast<Axis>(first) == Axis::row ? term.row : term.col;
  const auto &secondName = static_cast<Axis>(second) == Axis::row ? term.row : term.col;
  return llvm::all_of(*axes, [&](const auto &axis) { return axis.name == firstName || axis.name == secondName; });
}

bool does_not_read(const Formula &formula, Axis axis) { return !reads(formula, axis); }

bool reads(const Formula &formula, const Index &index) {
  Scope *scope = scopeOf(FrameworkAccess::expression(formula));
  if (!scope || !FrameworkAccess::expression(index)->index || !scope->boundEnvironment) {
    return false;
  }
  Scope body{
      .queries = scope->queries, .term = scope->comprehension.value_or(scope->term), .env = *scope->boundEnvironment};
  const auto &name = FrameworkAccess::expression(index)->index->name;
  const bool found = anyFormulaPart(FrameworkAccess::expression(formula), [&](const Expression &part) {
    return llvm::any_of(part.boundFormulas(), [&](const FormulaPart &factor) {
      const auto names = body.reads(factor.value);
      return names && llvm::any_of(*names, [&](const math::Axis &axis) { return axis.name == name; });
    });
  });
  scope->failed = scope->failed || body.failed;
  return found;
}

Condition operator==(FormulaOperand left, FormulaOperand right) {
  return {.left = std::move(left), .right = std::move(right), .comparison = Relation::equal};
}
Condition operator!=(FormulaOperand left, FormulaOperand right) {
  return {.left = std::move(left), .right = std::move(right), .comparison = Relation::notEqual};
}
Condition operator<(FormulaOperand left, FormulaOperand right) {
  return {.left = std::move(left), .right = std::move(right), .comparison = Relation::less};
}
Condition operator>(FormulaOperand left, FormulaOperand right) { return std::move(right) < std::move(left); }
Condition operator>=(FormulaOperand left, FormulaOperand right) {
  return {.left = std::move(left), .right = std::move(right), .comparison = Relation::atLeast};
}
Condition operator<=(FormulaOperand left, FormulaOperand right) { return std::move(right) >= std::move(left); }

Condition::operator bool() const {
  if (comparison == Relation::equal || comparison == Relation::notEqual) {
    const bool same = same_as_written(left.formula(), right.formula());
    return comparison == Relation::equal ? same : !same;
  }
  return proves(*this);
}

namespace {

Formula readConditionValue(const FormulaOperand &operand) {
  auto value = operand.formula();
  const auto *scope = FrameworkAccess::currentScope();
  if (!scope || !scope->conditionFormula) {
    return value;
  }
  const auto &expression = *FrameworkAccess::expression(value);
  if (expression.form == Form::formula && expression.boundFormulas().empty() && expression.operands.empty() &&
      expression.conditions.empty() && expression.readings.empty() && expression.category == FormulaCategory::any) {
    return readFormula(*FrameworkAccess::currentScope(), *scope->conditionFormula);
  }
  return value;
}

math::Tri truth(bool value) { return value ? math::Tri::true_ : math::Tri::false_; }

math::Tri prove(const Condition &condition, math::Tri sought) {
  const Formula leftOperand = readConditionValue(condition.left);
  const Formula rightOperand = readConditionValue(condition.right);
  Scope *scope = scopeOf(FrameworkAccess::expression(leftOperand));
  if (!scope) {
    scope = scopeOf(FrameworkAccess::expression(rightOperand));
  }
  if (!scope) {
    const auto left = FrameworkAccess::expression(leftOperand)->literal;
    const auto right = FrameworkAccess::expression(rightOperand)->literal;
    if (!left || !right) {
      return math::Tri::unknown;
    }
    switch (condition.comparison) {
    case Relation::equal:
      return truth(*left == *right);
    case Relation::notEqual:
      return truth(*left != *right);
    case Relation::less:
      return truth(*left < *right);
    case Relation::atLeast:
      return truth(*left >= *right);
    }
    return math::Tri::unknown;
  }
  const auto left = valueOf(*scope, leftOperand);
  const auto right = valueOf(*scope, rightOperand);
  if (!left || !right) {
    return math::Tri::unknown;
  }
  const auto &formulas = scope->queries.formulas();
  const auto &leftNode = math::node(formulas, *left);
  const auto &rightNode = math::node(formulas, *right);
  const auto number = [](const math::Formula &value) {
    return value.op == math::FormulaOp::integer || value.op == math::FormulaOp::rational;
  };
  if (number(leftNode) && number(rightNode)) {
    switch (condition.comparison) {
    case Relation::equal:
      return truth(leftNode.number == rightNode.number);
    case Relation::notEqual:
      return truth(leftNode.number != rightNode.number);
    case Relation::less:
      return truth(leftNode.number < rightNode.number);
    case Relation::atLeast:
      return truth(leftNode.number >= rightNode.number);
    }
  }
  const auto relation = condition.comparison;
  if (relation == Relation::equal || relation == Relation::notEqual) {
    if (scope->equal(*left, *right) == true) {
      return truth(relation == Relation::equal);
    }
    if (relation == Relation::equal) {
      if (leftNode.op == math::FormulaOp::mod && rightNode.op == math::FormulaOp::integer &&
          rightNode.number.is_zero()) {
        const auto &modulus = math::node(formulas, leftNode.args.back());
        if (modulus.op == math::FormulaOp::integer && modulus.number == math::Rational(2)) {
          const auto &term = scope->entry();
          if (scope->answer(scope->queries.even(term, scope->env, leftNode.args.front())) == true) {
            return math::Tri::true_;
          }
        }
      }
    }
  }
  // A positive proof of equality needs no second computation solely to
  // disprove it. Negation and selection of a written branch ask for that
  // evidence explicitly when they can use it.
  if ((relation == Relation::equal && sought == math::Tri::true_) ||
      (relation == Relation::notEqual && sought == math::Tri::false_)) {
    return math::Tri::unknown;
  }
  Build build(scope->queries);
  const auto difference =
      scope->answer(build.formula(math::Formula{.op = math::FormulaOp::sub, .args = {*left, *right}}));
  if (!difference) {
    return math::Tri::unknown;
  }
  const auto nonnegative = [&](math::ExprId value) -> math::Tri {
    if (math::integral(scope->queries.formulas(), value)) {
      return scope->nonnegative(value).value_or(math::Tri::unknown);
    }
    const auto &entry = scope->entry();
    const auto environment = scope->answer(scope->queries.scopeOf(entry, scope->env));
    if (!environment) {
      return math::Tri::unknown;
    }
    auto &context = scope->queries.context();
    const auto exact = scope->answer(scope->queries.canonicalIn(entry, scope->env, value));
    if (!exact) {
      return math::Tri::unknown;
    }
    return scope->answer(scope->queries.answered(math::nonneg(context, *exact, *environment)))
        .value_or(math::Tri::unknown);
  };
  const auto sign = nonnegative(*difference);
  if (relation == Relation::atLeast) {
    return sign;
  }
  if (relation == Relation::less) {
    return ConditionAnswer::opposite(sign);
  }
  if (sign == math::Tri::false_) {
    return truth(relation == Relation::notEqual);
  }
  const auto negative = scope->answer(build.formula({.op = math::FormulaOp::neg, .args = {*difference}}));
  if (negative && nonnegative(*negative) == math::Tri::false_) {
    return truth(relation == Relation::notEqual);
  }
  return math::Tri::unknown;
}

} // namespace

bool detail::conditionHolds(bool condition) {
  const auto *scope = FrameworkAccess::currentScope();
  return condition && !(scope && scope->attemptUndecided);
}

math::Tri FormulaCondition::soughtForBoolean() {
  return checkingConstructionMember() ? math::Tri::unknown : math::Tri::true_;
}

ConditionAnswer FormulaCondition::decideInAttempt(bool any) const {
  const auto *scope = FrameworkAccess::currentScope();
  if (scope != nullptr && scope->attemptUndecided && scope->undecidedConstructionReason == nullptr) {
    return ConditionAnswer(std::string_view("an earlier condition of the attempt is undecided"));
  }
  return decide(any, soughtForBoolean());
}

bool FormulaCondition::observed(ConditionAnswer answer) {
  auto *scope = FrameworkAccess::currentScope();
  if (scope && answer.truth == math::Tri::unknown) {
    if (auto *reason = scope->undecidedConstructionReason) {
      if (reason->empty()) {
        *reason = answer.reason;
      }
    } else {
      scope->attemptUndecided = true;
      scope->sawUndecided = true;
    }
  }
  return answer.truth == math::Tri::true_;
}

FormulaCondition proves(Condition condition) {
  return FormulaCondition([condition = std::move(condition)](bool any, math::Tri sought) -> ConditionAnswer {
    const auto read = [&] {
      return ConditionAnswer(prove(condition, sought), "the comparison could not be proved either way");
    };
    ExpressionRef repeated;
    // Descend through the operands to locate the repeated value of a condition.
    const auto readParts = [&](const FormulaOperand &operand) {
      llvm::SmallVector<ExpressionRef> pending{FrameworkAccess::expression(operand.formula())};
      llvm::SmallDenseSet<const Expression *, 8> seen;
      while (!pending.empty()) {
        auto part = pending.pop_back_val();
        if (!seen.insert(part.get()).second || part->form == Form::eachSum || part->form == Form::eachProduct ||
            part->form == Form::repeatedFormula) {
          continue;
        }
        if (part->separate && !part->boundFormulas().empty()) {
          return part;
        }
        llvm::append_range(pending, part->operands);
      }
      return ExpressionRef{};
    };
    repeated = readParts(condition.left);
    if (!repeated) {
      repeated = readParts(condition.right);
    }
    auto *scope = FrameworkAccess::currentScope();
    if (!repeated || !scope || scope->formulaOrdinal) {
      return read();
    }
    ConditionAnswer result(!any);
    const auto size = repeated->boundFormulas().size();
    for (std::size_t position = 0; position < size; ++position) {
      const llvm::SaveAndRestore ordinal(scope->formulaOrdinal, std::optional(position));
      const auto answer = read();
      if (answer.truth == truth(any)) {
        return answer;
      }
      if (answer.truth == math::Tri::unknown) {
        result = answer;
      }
    }
    return result;
  });
}

Formula substitute(const Formula &formula, llvm::ArrayRef<AxisReplacement> replacements) {
  if (anyFormulaPart(FrameworkAccess::expression(formula), [](const Expression &part) { return part.separate; })) {
    auto substituted = node(Form::formulaSubstitution, {FrameworkAccess::expression(formula)});
    for (const auto &replacement : replacements) {
      if (replacement.axis != any_index) {
        substituted->replacedAxes.push_back(replacement.axis);
        substituted->operands.push_back(FrameworkAccess::expression(replacement.value));
      }
    }
    return Formula(std::move(substituted));
  }
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  if (!scope) {
    return formula;
  }
  const auto source = valueOf(*scope, formula);
  if (!source) {
    return Formula{};
  }
  const auto &term = scope->queries.terms().at(scope->term);
  llvm::SmallVector<math::Substitution> substitutions;
  for (const auto &replacement : replacements) {
    if (replacement.axis == any_index) {
      continue;
    }
    const auto image = valueOf(*scope, replacement.value);
    if (!image) {
      return Formula{};
    }
    substitutions.push_back({.name = replacement.axis == row ? term.row : term.col, .image = *image});
  }
  const auto result = scope->answer(scope->queries.answered(
      math::substitute(scope->queries.formulas(), *source, substitutions, scope->queries.dialect().getBudget())));
  return result ? readFormula(*scope, *result) : Formula{};
}

Formula substitute(const Formula &formula, Axis axis, const Formula &value) {
  return substitute(formula, {{.axis = axis, .value = value}});
}

bool matches(const Formula &formula, const Formula &pattern) {
  Scope *scope = scopeOf(FrameworkAccess::expression(formula));
  if (!scope) {
    const auto subject = FrameworkAccess::expression(formula)->literal;
    return subject && subject == FrameworkAccess::expression(pattern)->literal;
  }
  const auto &expression = FrameworkAccess::expression(formula);
  if (FrameworkAccess::expression(pattern)->form == Form::formulaSum && expression->form == Form::formulaProduct) {
    std::optional<math::ExprId> singleFactor;
    const bool moreThanOne = anyFormulaPart(expression, [&](const Expression &part) {
      const auto bound = part.boundFormulas();
      if (part.literal || bound.size() > 1 || (singleFactor && !bound.empty())) {
        return true;
      }
      if (!bound.empty()) {
        singleFactor = bound.front().value;
      }
      return false;
    });
    return !moreThanOne && singleFactor && matchFormula(*scope, *singleFactor, pattern);
  }
  const auto parts = expression->boundFormulas();
  if (const auto selected = scope->formulaOrdinal; expression->separate && selected && *selected < parts.size()) {
    return matchFormula(*scope, parts[*selected].value, pattern);
  }
  if (parts.size() == 1) {
    return matchFormula(*scope, parts.front().value, pattern);
  }
  Build build(scope->queries);
  const auto subject = scope->answer(write(build, formula, Written::asMatched));
  return subject && matchFormula(*scope, *subject, pattern);
}

bool can_be_written_as(const Formula &formula, const Formula &pattern) {
  PatternBindings bindings(FrameworkAccess::expression(pattern));
  const bool matched = matches(formula, pattern);
  bindings.restore();
  return matched;
}

Formula choose(FormulaCondition test, const Formula &whenTrue, const Formula &whenFalse) {
  auto expression = node(Form::choice, {FrameworkAccess::expression(whenTrue), FrameworkAccess::expression(whenFalse)});
  expression->choice = std::move(test);
  return Formula(std::move(expression));
}

Matrix choose(FormulaCondition test, const Matrix &whenTrue, const Matrix &whenFalse) {
  auto expression = node(Form::choice, {FrameworkAccess::expression(whenTrue), FrameworkAccess::expression(whenFalse)});
  expression->choice = std::move(test);
  return Matrix(std::move(expression));
}

Formula where(const Formula &pattern, FormulaCondition condition) {
  Formula result(std::move(condition));
  FrameworkAccess::expression(result)->operands.push_back(FrameworkAccess::expression(pattern));
  return result;
}

bool is_identity(const Matrix &matrix) {
  const auto &expression = FrameworkAccess::expression(matrix);
  Scope *scope = expression->scope;
  if (!scope || scope->failed || expression->boundMatrices().empty()) {
    return false;
  }
  return llvm::all_of(expression->boundMatrices(), [&](TermId part) {
    if (!readOperand(*scope, part, ReadFor::anything)) {
      return false;
    }
    if (expression->environment) {
      Scope underFamily{.queries = scope->queries, .term = part, .env = *expression->environment};
      const auto answer = underFamily.identity(part);
      scope->failed |= underFamily.failed;
      return answer.value_or(false);
    }
    return scope->identity(part).value_or(false);
  });
}

} // namespace marble::normalize::declaration
