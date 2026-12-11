#pragma once

#include "Normalize/Build.h"
#include "marble/math/Sign.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLForwardCompat.h"

#include <array>
#include <concepts>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace marble::normalize::declaration {

struct Scope;
struct Expression;
struct ScalarOccurrences;
using ExpressionRef = std::shared_ptr<Expression>;

enum class Form : std::uint8_t {
  formula,
  coordinate,
  rangeSize,
  matrix,
  comprehension,
  formulaProduct,
  formulaSum,
  matrixSum,
  first,
  eachSum,
  indexSum,
  rangeBracket,
  matrixComposition,
  bracket,
  scale,
  writtenOrder,
  writtenFormula,
  writtenMatrix,
  matrixJoin,
  eachMatrix,
  matrixFamily,
  deferredMatrix,
  productBoundary,
  formulaOperation,
  formulaSubstitution,
  repeatedFormula,
  repeatedMatrix,
  negatedBracket,
  formulaFamily,
  eachProduct,
  alternatives,
  recursivePattern,
  choice,
};
enum class FormulaCategory : std::uint8_t { any, index, number, integral, integerLiteral, scalar };
enum class Type : std::uint8_t { Index, Value };
constexpr FormulaCategory of_type(Type type) {
  return type == Type::Index ? FormulaCategory::integral : FormulaCategory::scalar;
}
enum class Relation : std::uint8_t { equal, notEqual, less, atLeast };
enum class Axis : std::uint8_t { row, column, any_index };
inline constexpr Axis any_index = Axis::any_index;

struct Reading {
  Axis axis;
  bool required;
  std::weak_ptr<const Expression> index;
};

inline Reading reads(Axis axis) { return {.axis = axis, .required = true}; }
inline Reading does_not_read(Axis axis) { return {.axis = axis, .required = false}; }

struct FormulaPart {
  math::ExprId value;
  std::size_t position;
  std::optional<math::ExprId> written;
  bool operator==(const FormulaPart &) const = default;
};

// A proposition can be saved by a placeholder or asked with the current bindings.
struct ConditionAnswer {
  math::Tri truth;
  std::string_view reason;
  ConditionAnswer(bool holds) : truth(holds ? math::Tri::true_ : math::Tri::false_) {}
  ConditionAnswer(math::Tri verdict, std::string_view why) : truth(verdict), reason(why) {}
  explicit ConditionAnswer(std::string_view why) : ConditionAnswer(math::Tri::unknown, why) {}
  [[nodiscard]] static math::Tri opposite(math::Tri verdict) {
    return verdict == math::Tri::unknown ? verdict
                                         : (verdict == math::Tri::true_ ? math::Tri::false_ : math::Tri::true_);
  }
  [[nodiscard]] ConditionAnswer negated() const { return {opposite(truth), reason}; }
};

struct Range;

class FormulaCondition {
public:
  template <class Test>
    requires std::is_invocable_r_v<bool, const std::remove_reference_t<Test> &>
  explicit FormulaCondition(Test &&test)
      : test_([test = std::forward<Test>(test)](bool, math::Tri) { return ConditionAnswer(std::invoke(test)); }) {}
  explicit FormulaCondition(std::function<bool(bool)> test)
      // A std::function moved into a capture keeps its storage, which its destructor frees; the analyzer
      // loses it in the move.
      // NOLINTNEXTLINE(clang-analyzer-cplusplus.NewDeleteLeaks)
      : test_([test = std::move(test)](bool any, math::Tri) { return ConditionAnswer(test(any)); }) {}
  explicit FormulaCondition(std::function<ConditionAnswer(bool, math::Tri)> test) : test_(std::move(test)) {}
  FormulaCondition(Reading reading, std::function<bool()> test)
      : test_([test = std::move(test)](bool, math::Tri) { return ConditionAnswer(test()); }),
        reading_(std::move(reading)) {}

  [[nodiscard]] const std::optional<Reading> &reading() const { return reading_; }
  [[nodiscard]] ConditionAnswer decide(bool any = false, math::Tri sought = math::Tri::unknown) const {
    return test_(any, sought);
  }
  operator bool() const { return observed(decideInAttempt(false)); }
  [[nodiscard]] bool any() const { return observed(decideInAttempt(true)); }

  static void noteMissingRange() {
    (void)observed(ConditionAnswer(std::string_view("the extent of an unbound range")));
  }

  friend FormulaCondition operator!=(FormulaCondition left, FormulaCondition right) {
    return FormulaCondition([left = std::move(left), right = std::move(right)](bool any, math::Tri) {
      const auto first = left.decide(any);
      if (first.truth == math::Tri::unknown)
        return first;
      const auto second = right.decide(any);
      return first.truth == math::Tri::true_ ? second.negated() : second;
    });
  }
  friend FormulaCondition operator&&(FormulaCondition left, FormulaCondition right) {
    // A std::function moved into a capture keeps its storage, which its destructor frees; the analyzer
    // loses it in the move.
    // NOLINTNEXTLINE(clang-analyzer-cplusplus.NewDeleteLeaks)
    return FormulaCondition([left = std::move(left), right = std::move(right)](bool any, math::Tri sought) {
      const auto first = left.decide(any, sought);
      if (first.truth == math::Tri::false_)
        return first;
      const auto second = right.decide(any, sought);
      return first.truth == math::Tri::true_ || second.truth == math::Tri::false_ ? second : first;
    });
  }
  friend FormulaCondition operator!(FormulaCondition condition) {
    condition.test_ = [test = std::move(condition.test_)](bool any, math::Tri sought) {
      return test(!any, ConditionAnswer::opposite(sought)).negated();
    };
    if (condition.reading_) {
      condition.reading_->required = !condition.reading_->required;
    }
    return condition;
  }
  friend FormulaCondition operator||(FormulaCondition left, FormulaCondition right) {
    return !(!std::move(left) && !std::move(right));
  }

private:
  static bool observed(ConditionAnswer answer);
  static math::Tri soughtForBoolean();
  // The answer, unless the rule's attempt is undecided already: an undecided attempt keeps no redex (fill), so no
  // answer asked after its first unknown one changes its outcome, and the condition answers unknown without deciding.
  [[nodiscard]] ConditionAnswer decideInAttempt(bool any) const;

  std::function<ConditionAnswer(bool, math::Tri)> test_;
  std::optional<Reading> reading_;
};

inline bool some(const FormulaCondition &condition) { return condition.any(); }

struct RangeCondition;

// A formula placeholder or expression, for example a constant times the rest of an entry.
class Formula {
public:
  Formula(std::initializer_list<Reading> readings = {});
  explicit Formula(Reading reading);
  Formula(std::int64_t number);
  explicit Formula(FormulaCondition condition);
  explicit Formula(FormulaCategory category);
  Formula(FormulaCategory category, const Formula &pattern);
  Formula(FormulaCategory category, FormulaCondition condition);
  Formula(FormulaCategory category, Reading reading);
  Formula(Reading reading, FormulaCondition condition);
  template <class... Tests>
    requires(sizeof...(Tests) > 1 && (std::convertible_to<Tests, FormulaCondition> && ...))
  explicit Formula(Tests &&...tests);
  explicit Formula(ExpressionRef expression) : expression_(std::move(expression)) {}
  [[nodiscard]] bool empty() const;
  [[nodiscard]] bool captured_any_factor() const;
  [[nodiscard]] RangeCondition in(const Range &range) const;

private:
  // What a formula holds is the framework's, as a matrix's is (Matrix::expression): a rule reads a formula only
  // through the functions of this language.
  [[nodiscard]] const ExpressionRef &expression() const & { return expression_; }
  [[nodiscard]] ExpressionRef expression() && { return std::move(expression_); }
  friend struct FrameworkAccess;

  void addCondition(FormulaCondition condition);
  ExpressionRef expression_;
};

class Matrix;

// The framework's own way to what a Matrix or a Formula holds, and to the scope of the match being made or written:
// its matcher, its writer and the functions of this language use it. A rule header never does
// (tools/check_rule_declarations.py rejects the name): see Matrix::expression and Formula::expression.
struct FrameworkAccess {
  [[nodiscard]] static const ExpressionRef &expression(const Matrix &matrix);
  [[nodiscard]] static const ExpressionRef &expression(const Formula &formula) { return formula.expression(); }
  [[nodiscard]] static ExpressionRef expression(Formula &&formula) { return std::move(formula).expression(); }
  // The scope of the match being made, or of the right side being written, on this thread; nullptr outside one.
  [[nodiscard]] static Scope *&currentScope() {
    thread_local Scope *scope = nullptr;
    return scope;
  }
};

class Coordinate {
public:
  constexpr explicit Coordinate(Axis side) : side_(side) {}
  constexpr operator Axis() const { return side_; }
  operator Formula() const;
  [[nodiscard]] Formula axis(std::size_t component = 0) const;
  [[nodiscard]] llvm::SmallVector<Formula> axes() const;
  [[nodiscard]] Range range() const;

private:
  Axis side_;
};

inline constexpr Coordinate row(Axis::row);
inline constexpr Coordinate column(Axis::column);

// A formula of index sort, such as a row coordinate.
struct Index : Formula {
  Index(std::initializer_list<Reading> readings = {});
  explicit Index(const Range &range);
  template <class... Remaining>
    requires(std::same_as<std::remove_cvref_t<Remaining>, Range> && ...)
  Index(const Range &first, const Range &second, Remaining &&...remaining)
      : Index(combine(first, second, std::forward<Remaining>(remaining)...)) {}
  [[nodiscard]] Formula value(std::string_view purpose = "index") const;
  [[nodiscard]] Formula axis(std::size_t component) const;
  explicit Index(FormulaCondition condition);
  [[nodiscard]] Range range(this const Index &index);
  template <class = void> Range range(this const Index &&);
  [[nodiscard]] llvm::SmallVector<Formula> axes() const;

private:
  static Range combine(const Range &first, const Range &second, auto &&...remaining);
};

template <class Choices> struct Any {};
struct LiteralChoices {};

template <> struct Any<LiteralChoices> {
  template <std::integral... Numbers>
  explicit Any(Numbers... numbers) : values{static_cast<std::int64_t>(numbers)...} {}
  llvm::SmallVector<std::int64_t> values;
};

template <std::integral... Numbers> Any(Numbers...) -> Any<LiteralChoices>;
Reading reads(const Index &index);
Reading does_not_read(const Index &index);

// A number literal, such as a coefficient.
struct Number : Formula {
  Number(std::initializer_list<Reading> readings = {});
  Number(Any<LiteralChoices> choices);
  explicit Number(FormulaCondition condition);
  explicit Number(FormulaCategory category);
  Number(FormulaCategory category, FormulaCondition condition);
  [[nodiscard]] std::optional<std::int64_t> literal() const;
};

template <class Value>
concept FormulaPlaceholder = std::derived_from<std::remove_cvref_t<Value>, Formula>;

// Comparisons may name the placeholder being initialized. Keep lvalues by address
// until the comparison is used, and own literals and temporary expressions.
class FormulaOperand {
public:
  template <FormulaPlaceholder Value> FormulaOperand(Value &&value) {
    if constexpr (std::is_lvalue_reference_v<Value>) {
      address_ = std::addressof(value);
      resolve_ = [](const void *address) -> const ExpressionRef & {
        return FrameworkAccess::expression(*static_cast<const std::remove_cvref_t<Value> *>(address));
      };
    } else {
      expression_ = FrameworkAccess::expression(std::forward<Value>(value));
    }
  }
  FormulaOperand(Coordinate coordinate) : FormulaOperand(static_cast<Formula>(coordinate)) {}
  FormulaOperand(std::int64_t number) : FormulaOperand(Formula(number)) {}
  explicit FormulaOperand(std::function<Formula()> operation) : operation_(std::move(operation)) {}

  [[nodiscard]] Formula formula() const {
    return operation_ ? operation_() : Formula(resolve_ ? resolve_(address_) : expression_);
  }
  operator Formula() const { return formula(); }
  [[nodiscard]] FormulaCondition empty() const {
    return FormulaCondition([value = *this] { return value.formula().empty(); });
  }

private:
  const void *address_ = nullptr;
  const ExpressionRef &(*resolve_)(const void *) = nullptr;
  ExpressionRef expression_;
  std::function<Formula()> operation_;
};

struct Condition {
  FormulaOperand left;
  FormulaOperand right;
  Relation comparison;
  operator bool() const;
};

// A relational operator captured by a bracket pattern.
class Comparison {
public:
  [[nodiscard]] Formula operator()(const Formula &left, const Formula &right) const;
  [[nodiscard]] Comparison reversed() const;

private:
  std::shared_ptr<std::optional<math::FormulaOp>> operation_ = std::make_shared<std::optional<math::FormulaOp>>();
};

// A matrix placeholder or expression, for example one operand of a product.
class Matrix {
public:
  Matrix(std::initializer_list<Reading> readings = {});
  explicit Matrix(FormulaCondition condition);
  explicit Matrix(ExpressionRef expression) : expression_(std::move(expression)) {}
  [[nodiscard]] bool empty() const;

private:
  // What a matrix holds is the framework's: a rule reads an operand only through matches, is_identity
  // and the other functions of this language, each of which reads it through readOperand (Matching.h), so that
  // reduction knows which operands a rule read and which it only carried.
  [[nodiscard]] const ExpressionRef &expression() const { return expression_; }
  friend struct FrameworkAccess;

  ExpressionRef expression_;
};

inline const ExpressionRef &FrameworkAccess::expression(const Matrix &matrix) { return matrix.expression(); }

using Term = Matrix;

struct MatrixShape {
  const Matrix *matrix;
  Axis side;
  [[nodiscard]] ShapeType shape() const;
  [[nodiscard]] auto getSizes() const { return shape().getSizes(); }
};

MatrixShape rows_of(const Matrix &matrix);
MatrixShape columns_of(const Matrix &matrix);
template <class = void> MatrixShape rows_of(const Matrix &&) {
  static_assert(false, "Pass a named matrix to rows_of.");
}
template <class = void> MatrixShape columns_of(const Matrix &&) {
  static_assert(false, "Pass a named matrix to columns_of.");
}
FormulaCondition parameter_free();
FormulaCondition parameter_free(const Matrix &matrix);
FormulaCondition parameter_free(MatrixShape rows, MatrixShape columns);

// A rectangular comprehension names its row and column coordinates with their extents.
struct RangeCondition {
  ExpressionRef index;
  Formula value;
  Formula low;
  Formula high;
};

struct Range {
  llvm::SmallVector<Formula> extents;
  std::optional<Axis> side;
  std::optional<Formula> low;
  Range(std::initializer_list<Formula> sizes) : extents(sizes) {}
  explicit Range(Formula size) { extents.push_back(std::move(size)); }
  Range(Formula lower, Formula upper);
  [[nodiscard]] static Range ofIndex(ExpressionRef subject);
  [[nodiscard]] ExpressionRef indexExpression() const;
  [[nodiscard]] Formula size() const;
  [[nodiscard]] std::optional<llvm::SmallVector<Formula>> values() const;
  [[nodiscard]] std::optional<Formula> lower_bound() const;

private:
  // A rule can name an index in its own initializer, before that index has an expression.
  // Construction ranges take their subject from an already initialized index.
  std::variant<std::monostate, const Index *, ExpressionRef> indexSource_;
  [[nodiscard]] const Range *shifted_range() const;
  [[nodiscard]] std::optional<llvm::SmallVector<Formula>> upper_bounds() const;

  friend class Formula;
  friend struct Index;
  friend FormulaCondition operator==(Range left, Range right);
};

template <class> Range Index::range(this const Index &&) { static_assert(false, "Call range() on a named index."); }

Range Index::combine(const Range &first, const Range &second, auto &&...remaining) {
  Range range{first.size(), second.size()};
  (range.extents.push_back(std::forward<decltype(remaining)>(remaining).size()), ...);
  return range;
}

FormulaCondition operator==(Range left, Range right);

Formula coordinate(const Range &range, Axis axis, std::size_t component = 0);
Matrix entry_comprehension(const Formula &entry, const Range &rows, const Range &columns);

struct ComprehensionCoordinates {
  std::optional<Axis> side;
  const Index *index = nullptr;

  ComprehensionCoordinates(Coordinate coordinate) : side(coordinate) {}
  ComprehensionCoordinates(const Index &bound) : index(&bound) {}
  template <class = void> ComprehensionCoordinates(const Index &&) {
    static_assert(false, "Pass a named index as a comprehension coordinate.");
  }
};

Matrix entry_comprehension(const Formula &entry, ComprehensionCoordinates rows, ComprehensionCoordinates columns);
Matrix identity(const Range &range);
Matrix identity(MatrixShape shape);
Matrix operator*(const Matrix &left, const Matrix &right);
Matrix kron(const Matrix &left, const Matrix &right);
Matrix kron(llvm::ArrayRef<Matrix> factors);
Matrix as_value(const Matrix &matrix);

Matrix reduced(const Matrix &matrix);
bool reads_only(const Formula &formula, const Index &index);
bool reads_only(const Formula &formula, Coordinate first, Coordinate second);

bool same_range(const ExpressionRef &left, const ExpressionRef &right);
FormulaCondition same_range(const Index &other);

struct IndexRename {
  Index from;
  Index to;
};
Matrix substitute(const Matrix &matrix, llvm::ArrayRef<IndexRename> renames);
Matrix substitute(const Matrix &matrix, const Index &from, const Index &to);

struct IndexBinding {
  std::string name;
  ShapeType shape;
  std::optional<math::ExprId> lower;
  bool operator==(const IndexBinding &) const = default;
};

using FormulaTransform = Formula (*)(const Formula &);
using MatrixRewrite = std::function<mlir::FailureOr<TermId>(Build &, TermId, const Env &)>;

struct Expression {
  Form form;
  FormulaCategory category = FormulaCategory::any;
  Form grouping = Form::formulaProduct;
  Kind matrixOperation = Kind::matmul;
  bool separate = false;
  // A placeholder that takes at least one part of a sum or product it stands in (a header's Matched placeholder).
  bool takesAPart = false;
  // The other uses of the same placeholder in a pattern: this one takes only a value they took, where they took one.
  llvm::SmallVector<std::weak_ptr<Expression>, 1> sameValueAs;
  bool acceptSingleton = false;
  bool lastBoundary = false;
  bool bindsRemainder = false;
  bool pairedParts = false;
  bool diagonal = false;
  bool primaryPinOnColumn = false;
  Scope *scope = nullptr;
  std::size_t firstFormula = 0;

  std::vector<ExpressionRef> operands;
  std::weak_ptr<Expression> recursive;
  std::vector<Reading> readings;
  ExpressionRef rowIndex;
  ExpressionRef columnIndex;
  std::optional<std::int64_t> literal;

  llvm::SmallVector<FormulaCondition> conditions;
  std::optional<FormulaCondition> choice;
  llvm::SmallVector<std::int64_t> choices;
  bool formulaBinder = false;
  std::optional<Range> declaredRange;
  std::optional<Axis> side;
  std::optional<std::size_t> axisComponent;
  bool firstOnly = false;
  // A First, or an Any, that takes, of the terms its pattern matches, the one first in value order (the canonical
  // order of marble_math's canonical forms), not the one written first or each in turn: a header's
  // first_in_fixed_order.
  bool byValue = false;
  bool oneOccurrence = false;
  // On a placeholder that takes one part an attempt: once it has its part, the case's condition can be asked, since
  // the condition reads no other placeholder of the sum or product (a header's deciding Any, HeaderTerms.h). The
  // matcher asks it then, before it gives the other parts their placeholders.
  bool decidesWhen = false;
  bool written = false;
  math::FormulaOp operation{};
  std::shared_ptr<std::optional<math::FormulaOp>> comparison;
  std::optional<math::ExprId> complementOf;
  std::shared_ptr<const ScalarOccurrences> occurrences;
  MatrixRewrite rewrite;
  FormulaTransform transform = nullptr;
  llvm::SmallVector<Axis, 2> replacedAxes;
  std::vector<FormulaPart> formulas;
  std::vector<Formula> formulaParts;
  std::vector<TermId> matrices;
  std::vector<Matrix> matrixParts;
  llvm::SmallVector<std::optional<TermId>, 1> boundaryIdentities;
  llvm::ArrayRef<TermId> matrixSlice;
  // A matrix placeholder bound to no factor of a product: the shape of the identity it stands for.
  std::optional<ShapeType> neutralShape;
  std::optional<MatrixType> matchedMatrixType;
  std::shared_ptr<const Env> environment;
  std::function<mlir::FailureOr<TermId>(Build &)> buildMatrix;
  std::optional<IndexBinding> index;
  std::optional<math::ExprId> otherPin;
  std::optional<std::uint32_t> position;
  std::optional<std::pair<TermId, bool>> withoutBoundary;

  [[nodiscard]] const Expression &matched() const;
  [[nodiscard]] llvm::ArrayRef<FormulaPart> boundFormulas() const & {
    const auto &bound = matched();
    return llvm::ArrayRef(bound.formulas).drop_front(bound.firstFormula);
  }
  [[nodiscard]] llvm::ArrayRef<TermId> boundMatrices() const & {
    const auto &bound = matched();
    return bound.matrices.empty() ? bound.matrixSlice : llvm::ArrayRef(bound.matrices);
  }
  [[nodiscard]] llvm::ArrayRef<FormulaPart> boundFormulas() const && = delete;
  [[nodiscard]] llvm::ArrayRef<TermId> boundMatrices() const && = delete;
  llvm::SmallVector<std::size_t> matrixPositions;
};

template <class... Tests>
  requires(sizeof...(Tests) > 1 && (std::convertible_to<Tests, FormulaCondition> && ...))
Formula::Formula(Tests &&...tests) : Formula() {
  (addCondition(static_cast<FormulaCondition>(std::forward<Tests>(tests))), ...);
}

template <> struct Any<Formula> : Formula {
  explicit Any(FormulaCondition condition) : Formula(std::move(condition)) {
    FrameworkAccess::expression(*this)->oneOccurrence = true;
  }
  Any() { FrameworkAccess::expression(*this)->oneOccurrence = true; }
  template <class... Patterns>
    requires(sizeof...(Patterns) > 0 && (std::constructible_from<Formula, Patterns> && ...))
  explicit Any(Patterns &&...patterns)
      : Formula(std::make_shared<Expression>(
            Expression{.form = Form::alternatives,
                       .operands = {FrameworkAccess::expression(Formula(std::forward<Patterns>(patterns)))...}})) {}
};

template <class FirstPattern, class... Rest>
  requires(std::derived_from<std::remove_cvref_t<FirstPattern>, Formula> ||
           (std::derived_from<std::remove_cvref_t<Rest>, Formula> || ...))
Any(FirstPattern &&, Rest &&...) -> Any<Formula>;

template <> struct Any<Matrix> : Matrix {
  template <class... Patterns>
  explicit Any(Patterns &&...patterns)
      : Matrix(std::make_shared<Expression>(
            Expression{.form = Form::alternatives,
                       .operands = {FrameworkAccess::expression(std::forward<Patterns>(patterns))...}})) {}
};

template <class FirstPattern, class... Rest>
  requires std::derived_from<std::remove_cvref_t<FirstPattern>, Matrix>
Any(FirstPattern &&, Rest &&...) -> Any<Matrix>;

template <bool ReadsRow, bool ReadsColumn> class FormulaRole : public Formula {
public:
  FormulaRole(std::initializer_list<Reading> readings = {}) : Formula(readings) {
    auto &heldReadings = FrameworkAccess::expression(*this)->readings;
    heldReadings.insert(heldReadings.begin(),
                        {{.axis = row, .required = ReadsRow}, {.axis = column, .required = ReadsColumn}});
  }
  explicit FormulaRole(Reading reading) : FormulaRole() {
    FrameworkAccess::expression(*this)->readings.push_back(std::move(reading));
  }
  FormulaRole(const Formula &pattern) : FormulaRole() {
    FrameworkAccess::expression(*this)->operands.push_back(FrameworkAccess::expression(pattern));
  }
  explicit FormulaRole(FormulaCondition condition) : FormulaRole() {
    FrameworkAccess::expression(*this)->conditions.push_back(std::move(condition));
  }
};

using Mask = FormulaRole<true, true>;
using Constant = FormulaRole<false, false>;

template <class Placeholder>
concept RepeatablePlaceholder = std::derived_from<Placeholder, Formula> || std::derived_from<Placeholder, Matrix>;

// A named capture, for example Matched<Formula> in a bracket pattern.
void assignPattern(const ExpressionRef &target, const ExpressionRef &pattern);

template <RepeatablePlaceholder Value> struct Matched : Value {
  using Value::Value;
  Matched() = default;
  Matched(const Value &pattern) : Value(pattern) {}
  Matched &operator=(const Value &pattern) {
    assignPattern(FrameworkAccess::expression(*this), FrameworkAccess::expression(pattern));
    return *this;
  }
};

template <> struct Matched<Index> : Index {
  Matched() { FrameworkAccess::expression(*this)->category = FormulaCategory::integral; }
  explicit Matched(const Formula &value);
  template <class... Conditions>
    requires(sizeof...(Conditions) > 0 && (std::same_as<std::remove_cvref_t<Conditions>, FormulaCondition> && ...))
  explicit Matched(Conditions &&...conditions) : Matched() {
    (FrameworkAccess::expression(*this)->conditions.push_back(std::forward<Conditions>(conditions)), ...);
  }
};

template <class Selection> class Each;

template <RepeatablePlaceholder Placeholder> class Each<Placeholder> : public Placeholder {
public:
  template <class... Arguments>
    requires std::constructible_from<Placeholder, Arguments...> &&
             (!((std::same_as<Placeholder, Formula> || std::same_as<Placeholder, Matrix>) &&
                sizeof...(Arguments) == 1 && (std::derived_from<std::remove_cvref_t<Arguments>, Placeholder> && ...)))
  explicit Each(Arguments &&...arguments) : Placeholder(std::forward<Arguments>(arguments)...) {
    FrameworkAccess::expression(*this)->separate = true;
  }

  explicit Each(llvm::SmallVector<Formula> values)
    requires std::same_as<Placeholder, Formula>
      : Formula() {
    initializeFormulaParts(std::move(values));
  }

  explicit Each(llvm::SmallVector<Matrix> values)
    requires std::same_as<Placeholder, Matrix>
      : Matrix() {
    initializeMatrixParts(std::move(values));
  }

  explicit Each(const Formula &pattern)
    requires std::same_as<Placeholder, Formula>
      : Formula(std::make_shared<Expression>(
            Expression{.form = Form::repeatedFormula, .operands = {FrameworkAccess::expression(pattern)}})) {}
  explicit Each(const Matrix &pattern)
    requires std::same_as<Placeholder, Matrix>
      : Matrix(std::make_shared<Expression>(
            Expression{.form = Form::repeatedMatrix, .operands = {FrameworkAccess::expression(pattern)}})) {}

  [[nodiscard]] auto begin() const & { return parts().begin(); }
  [[nodiscard]] auto end() const & { return parts().end(); }
  [[nodiscard]] const auto &front() const & { return parts().front(); }
  [[nodiscard]] std::size_t size() const { return parts().size(); }
  [[nodiscard]] const auto &operator[](std::size_t position) const & { return parts()[position]; }

  [[nodiscard]] auto begin() const && = delete;
  [[nodiscard]] auto end() const && = delete;
  [[nodiscard]] const auto &front() const && = delete;
  [[nodiscard]] const auto &operator[](std::size_t position) const && = delete;

private:
  void initializeFormulaParts(llvm::SmallVector<Formula> values);
  void initializeMatrixParts(llvm::SmallVector<Matrix> values);
  [[nodiscard]] auto parts() const {
    if constexpr (std::same_as<Placeholder, Matrix>) {
      return llvm::ArrayRef(FrameworkAccess::expression(*this)->matrixParts);
    } else {
      return llvm::ArrayRef(FrameworkAccess::expression(*this)->formulaParts)
          .drop_front(FrameworkAccess::expression(*this)->firstFormula);
    }
  }
};

template <> void Each<Formula>::initializeFormulaParts(llvm::SmallVector<Formula> values);
template <> void Each<Matrix>::initializeMatrixParts(llvm::SmallVector<Matrix> values);
Each(const Formula &) -> Each<Formula>;
Each(const Matrix &) -> Each<Matrix>;

// While checking a candidate, the matcher exposes one bound formula even when
// the placeholder has already collected other parts.
template <FormulaPlaceholder Placeholder, class Predicate>
FormulaCondition readEach(const Each<Placeholder> &parts, Predicate &&predicate) {
  return FormulaCondition([&parts, predicate = std::forward<Predicate>(predicate)](bool any) {
    if (FrameworkAccess::expression(parts)->boundFormulas().size() == 1) {
      return static_cast<bool>(std::invoke(predicate, static_cast<const Formula &>(parts)));
    }
    return any ? llvm::any_of(parts, predicate) : llvm::all_of(parts, predicate);
  });
}

template <FormulaPlaceholder Placeholder>
FormulaCondition reads_only(const Each<Placeholder> &parts, const Index &index) {
  return readEach(parts, [&index](const Formula &part) { return reads_only(part, index); });
}
template <FormulaPlaceholder Placeholder> FormulaCondition reads_only(const Each<Placeholder> &&, const Index &) {
  static_assert(false, "Pass named parts to reads_only.");
}
template <FormulaPlaceholder Placeholder> FormulaCondition reads_only(const Each<Placeholder> &, const Index &&) {
  static_assert(false, "Pass a named index to reads_only.");
}
template <FormulaPlaceholder Placeholder> FormulaCondition reads_only(const Each<Placeholder> &&, const Index &&) {
  static_assert(false, "Pass named parts to reads_only.");
}

Formula operator*(const Formula &left, const Formula &right);
Formula operator+(const Formula &left, const Formula &right);
Formula &operator+=(Formula &left, const Formula &right);
Formula operator-(const Formula &left, const Formula &right);
Formula operator!(const Formula &condition);
Formula disjunction(const Formula &left, const Formula &right);
Formula bracket(const Formula &condition);
Formula bracket(const Condition &condition);
Formula operator-(const Formula &operand);
Formula operator/(const Formula &numerator, const Formula &denominator);
Formula operator&(const Formula &left, const Formula &right);
Formula operator^(const Formula &left, const Formula &right);
Formula operator>>(const Formula &value, const Formula &shift);
Formula power(const Formula &base, const Formula &exponent);
Formula phase(const Formula &exponent, const Formula &modulus);
Formula exp(const Formula &exponent);
// The constants π and the imaginary unit (`pi` and `im` in a program).
Formula pi();
Formula im();
Formula product_over(const Each<Formula> &parts, const Formula &body);
Formula mod(const Formula &value, const Formula &modulus);
template <FormulaPlaceholder Value> FormulaOperand mod(Value &&value, std::int64_t modulus) {
  return FormulaOperand(
      [value = FormulaOperand(std::forward<Value>(value)), modulus] { return mod(value.formula(), Formula(modulus)); });
}
Formula parity(const Formula &value);
Formula product_over(const Formula &size, const Formula &body);
Formula product_over(const Index &index, const Formula &body);
Formula sum(llvm::ArrayRef<Formula> parts);
Formula product(llvm::ArrayRef<Formula> parts);

llvm::SmallVector<Formula> factors_of(const Formula &formula, bool solveEquations = true);
enum class SummandView : std::uint8_t { written, distributed };
// Expand only if a written summand reads both row and column.
llvm::SmallVector<Formula> summands_of(const Formula &formula, SummandView view = SummandView::written);
llvm::SmallVector<Formula> subformulas_of(const Formula &formula);
bool same_as_written(const Formula &left, const Formula &right);
bool is_bracket(const Formula &formula);
Matrix diagonal_with_entry(const Formula &weight, const Range &range);
Matrix diagonal_with_entry(const Formula &weight);
bool is_map(const Formula &entry, bool imagesMustReadInput = false);

// The groups of axes coupled by the entry, numbered rows before columns.
struct AxisGrouping {
  llvm::ArrayRef<std::vector<std::size_t>> groups;
  bool canWrite = false;
  [[nodiscard]] std::size_t size() const { return groups.size(); }
};
AxisGrouping groups_of_axes_sharing_a_term(const Formula &entry);
bool in_axis_order(const Formula &entry);
Matrix kron(const Formula &entry, const AxisGrouping &groups);
bool is_diagonal(const Formula &entry);
Formula as_value(const Formula &weight, const Index &index);
struct FormulaReplacement {
  Formula from;
  Formula to;
};
std::optional<Formula> substitute(const Formula &formula, llvm::ArrayRef<FormulaReplacement> replacements);
struct Degree {
  std::optional<math::Integer> exact;
  [[nodiscard]] bool operator<=(std::int64_t bound) const { return exact && *exact <= math::Integer(bound); }
};
Degree degree(const Formula &formula, Axis axis);
bool parameter_free(const Formula &entry);
bool parameter_free(Axis rows, Axis columns);
Formula entry_formula();
Formula as_value(const Formula &formula);
Formula exact_value(const Formula &formula);
Formula as_value(const Formula &formula, FormulaTransform transform);

Formula literal_in(const Formula &formula, std::int64_t value);
Matrix written(const Matrix &pattern);
bool contains(const Matrix &body, const Matrix &pattern);
Matrix substitute(const Matrix &body, const Matrix &pattern, const Matrix &replacement);
bool contains(const Formula &entry, const Formula &pattern);
// Whether a part of `entry` matches `pattern`, which may leave parts open; nothing the match took is kept.
bool contains_a_match(const Formula &entry, const Formula &pattern);
bool contains_exactly_one(const Formula &entry, const Formula &pattern);
Formula substitute(const Formula &entry, const Formula &pattern, const Formula &replacement);
Formula substitute(const Formula &entry, const Any<Formula> &selected, const Formula &replacement);
Formula substitute(const Formula &entry, const Formula &pattern, const Index &replacement);

Formula substitute(const Formula &entry, const Index &index, const Formula &value);
Formula substitute(const Formula &entry, Coordinate side, const Index &replacement);
Matrix operator*(const Formula &factor, const Matrix &body);
Matrix operator+(const Matrix &left, const Matrix &right);
Matrix kron(const Matrix &before, const Matrix &middle, const Matrix &after);
Matrix sum_over(const Matrix &part, const Matrix &body);
Matrix direct_sum_over(const Index &index, const Matrix &body);
bool matches(const Matrix &matrix, const Matrix &pattern);
Matrix written_scale(const Formula &factor, const Matrix &matrix);
Matrix as_written(const Matrix &matrix);
FormulaCondition matches(const Each<Matrix> &parts, const Matrix &pattern);
Matrix product(const Each<Matrix> &operands);
Matrix entry_comprehension(const Formula &entry);
Matrix entry_comprehension(const Index &selector, const Matrix &factors);
Formula as_written(const Formula &parts);
Formula sum_over(const Formula &part, const Formula &body);
Formula sum_over(const Index &index, const Formula &body);
Matrix sum_over(const Index &index, const Matrix &body);
Formula bracket(const Condition &condition);
Formula bracket(const RangeCondition &condition);
bool reads(const Formula &formula, const Index &index);
Matrix product_over(const Matrix &part, const Matrix &body);
Matrix product_over(const Each<Formula> &part, const Matrix &body);
Formula product(llvm::ArrayRef<Formula> factors);
Matrix product(llvm::ArrayRef<Term> operands);
Matrix kron(llvm::ArrayRef<Term> factors);
Matrix kron_over(const Matrix &part, const Matrix &body);
Matrix kron(const Each<Matrix> &factors);
Matrix product(const Matrix &left, const Matrix &right);
Matrix deferred_matrix(std::function<mlir::FailureOr<TermId>(Build &)> build);
template <class Builder, class... Arguments>
  requires(sizeof...(Arguments) > 0)
Matrix deferred_matrix(Builder &&build, Arguments &&...arguments) {
  return deferred_matrix([write = std::forward<Builder>(build), ... bound = std::forward<Arguments>(arguments)](
                             Build &builder) { return std::invoke(write, builder, bound...); });
}

template <RepeatablePlaceholder Placeholder> class First : public Placeholder {
public:
  template <class... Arguments>
    requires std::constructible_from<Placeholder, Arguments...> &&
             (!(sizeof...(Arguments) == 1 && ((std::same_as<Placeholder, Formula> &&
                                               (std::derived_from<std::remove_cvref_t<Arguments>, Formula> && ...)) ||
                                              (std::same_as<Placeholder, Matrix> &&
                                               (std::derived_from<std::remove_cvref_t<Arguments>, Matrix> && ...)))))
  explicit First(Arguments &&...arguments) : Placeholder(std::forward<Arguments>(arguments)...) {
    FrameworkAccess::expression(*this)->firstOnly = true;
  }

  explicit First(const Each<Matrix> &parts)
    requires std::same_as<Placeholder, Matrix>
      : Matrix(parts.size() ? parts.front() : Matrix{}) {}

  explicit First(const Each<Formula> &parts)
    requires std::same_as<Placeholder, Formula>
      : Formula(parts.size() ? parts.front() : Formula{}) {}

  explicit First(const Matrix &pattern)
    requires std::same_as<Placeholder, Matrix>
      : Matrix(std::make_shared<Expression>(
            Expression{.form = Form::first, .operands = {FrameworkAccess::expression(pattern)}})) {}

  explicit First(const Formula &pattern)
    requires std::same_as<Placeholder, Formula>
      : Formula(std::make_shared<Expression>(
            Expression{.form = Form::first, .operands = {FrameworkAccess::expression(pattern)}})) {}
};

First(const Formula &) -> First<Formula>;
First(const Each<Formula> &) -> First<Formula>;
First(const Matrix &) -> First<Matrix>;
First(const Each<Matrix> &) -> First<Matrix>;

Condition operator==(Coordinate left, Coordinate right);
Matrix sum_over(const Formula &part, const Matrix &body);
Matrix product(llvm::ArrayRef<Matrix> operands);
Matrix sum(llvm::ArrayRef<Matrix> summands);

enum class ReadingView : std::uint8_t { semantic, written };
bool reads(const Formula &formula, Axis axis, ReadingView view = ReadingView::semantic);
template <FormulaPlaceholder Placeholder>
FormulaCondition reads(const Each<Placeholder> &parts, Axis side, ReadingView view = ReadingView::semantic) {
  return readEach(parts, [side, view](const Formula &part) { return reads(part, side, view); });
}
template <FormulaPlaceholder Placeholder>
FormulaCondition reads(const Each<Placeholder> &&, Axis, ReadingView = ReadingView::semantic) {
  static_assert(false, "Pass named parts to reads.");
}
template <FormulaPlaceholder Placeholder> FormulaCondition reads(const Each<Placeholder> &parts, const Index &index) {
  return readEach(parts, [&index](const Formula &part) { return reads(part, index); });
}
template <FormulaPlaceholder Placeholder> FormulaCondition reads(const Each<Placeholder> &&, const Index &) {
  static_assert(false, "Pass named parts to reads.");
}
template <FormulaPlaceholder Placeholder> FormulaCondition reads(const Each<Placeholder> &, const Index &&) {
  static_assert(false, "Pass a named index to reads.");
}
template <FormulaPlaceholder Placeholder> FormulaCondition reads(const Each<Placeholder> &&, const Index &&) {
  static_assert(false, "Pass named parts to reads.");
}
bool reads_axis(const Formula &formula, const Formula &index);
template <class Value>
  requires std::same_as<std::remove_cvref_t<Value>, Formula>
bool reads(const Formula &formula, Value &&index) {
  return reads_axis(formula, std::forward<Value>(index));
}
bool does_not_read(const Formula &formula, Axis axis);
template <FormulaPlaceholder Placeholder> FormulaCondition does_not_read(const Each<Placeholder> &parts, Axis side) {
  return !reads(parts, side);
}
template <FormulaPlaceholder Placeholder> FormulaCondition does_not_read(const Each<Placeholder> &&, Axis) {
  static_assert(false, "Pass named parts to does_not_read.");
}
Condition operator==(FormulaOperand left, FormulaOperand right);
Condition operator!=(FormulaOperand left, FormulaOperand right);
Condition operator<(FormulaOperand left, FormulaOperand right);
Condition operator>(FormulaOperand left, FormulaOperand right);
Condition operator>=(FormulaOperand left, FormulaOperand right);
Condition operator<=(FormulaOperand left, FormulaOperand right);
FormulaCondition proves(Condition condition);
FormulaCondition proves(const RangeCondition &condition);
struct AxisReplacement {
  Axis axis;
  Formula value;
};
Formula substitute(const Formula &formula, llvm::ArrayRef<AxisReplacement> replacements);
Formula substitute(const Formula &formula, Axis axis, const Formula &value);
inline Formula substitute(const Formula &formula, Coordinate side, const Formula &value) {
  return substitute(formula, static_cast<Axis>(side), value);
}
bool matches(const Formula &formula, const Formula &pattern);
bool can_be_written_as(const Formula &formula, const Formula &pattern);
FormulaCondition can_be_written_as(const Formula &pattern);
bool can_be_written_as(const Each<Formula> &formula, const Formula &pattern);
FormulaCondition matches(const Matched<Formula> &part, const Formula &pattern);
FormulaCondition matches(const Each<Formula> &parts, const Formula &pattern);
Each<Formula> where(const Each<Formula> &parts, const FormulaCondition &condition);
Each<Formula> factors_of(const Each<Formula> &parts);
Each<Formula> summands_of(const Each<Formula> &parts);
Formula sum(const Each<Formula> &parts);
Formula product(const Each<Formula> &parts);
struct FormulaGroups {
  llvm::SmallVector<Formula> sums;
  bool removedEvenSummand = false;
};
FormulaGroups groups_of_axes_sharing_a_term(const Formula &subject, const Each<Formula> &parts);
FormulaGroups groups_of_axes_sharing_a_term(const Each<Formula> &parts);
Each<Formula> summands_of(const Formula &subject, FormulaGroups groups);
Each<Formula> summands_of(const Formula &subject, const Formula &pattern);
bool contains(const Each<Formula> &parts, const Formula &value);

Each<Formula> operator-(const Each<Formula> &left, const Each<Formula> &right);
Each<Formula> operator-(const Each<Formula> &parts, const Formula &part);
Each<Formula> substitute(const Each<Formula> &parts, const Formula &from, const Formula &replacement);
Formula choose(FormulaCondition test, const Formula &whenTrue, const Formula &whenFalse);
Matrix choose(FormulaCondition test, const Matrix &whenTrue, const Matrix &whenFalse);
Formula where(const Formula &pattern, FormulaCondition condition);
FormulaCondition matches(const Formula &pattern);

FormulaCondition depends_on(Coordinate coordinate);
FormulaCondition depends_on(const Index &index);
FormulaCondition depends_on(FormulaOperand formula, Coordinate coordinate);
FormulaCondition depends_on(FormulaOperand formula, const Index &index);
FormulaCondition depends_on(const Matrix &matrix, const Index &index);
FormulaCondition depends_on(const Each<Matrix> &parts, const Index &index);
FormulaCondition depends_on_no_index_except(const Index &index);
FormulaCondition depends_on_no_index_except(Coordinate coordinate);

struct IndexDependence {
  bool expected;
  operator FormulaCondition() const;
  FormulaCondition operator()(std::initializer_list<Coordinate> coordinates) const;
  FormulaCondition operator()(FormulaOperand formula, std::initializer_list<Coordinate> coordinates) const;
  FormulaCondition operator()(FormulaOperand formula) const;
};
inline constexpr IndexDependence depends_on_no_index{.expected = false};
inline constexpr IndexDependence depends_on_at_least_one_index{.expected = true};

template <FormulaPlaceholder Placeholder>
FormulaCondition depends_on(const Each<Placeholder> &parts, Coordinate coordinate) {
  return readEach(parts, [coordinate](const Formula &part) { return depends_on(part, coordinate); });
}
template <FormulaPlaceholder Placeholder>
FormulaCondition depends_on(const Each<Placeholder> &parts, const Index &index) {
  return readEach(parts, [&index](const Formula &part) { return depends_on(part, index); });
}
template <FormulaPlaceholder Value> FormulaCondition matches(Value &&formula, std::int64_t literal) {
  return FormulaCondition([formula = FormulaOperand(std::forward<Value>(formula)), literal] {
    return matches(formula.formula(), Formula(literal));
  });
}
template <FormulaPlaceholder Value> FormulaCondition matches(Value &&formula, const Number &pattern) {
  return FormulaCondition([formula = FormulaOperand(std::forward<Value>(formula)), pattern] {
    return matches(formula.formula(), static_cast<const Formula &>(pattern));
  });
}
bool is_identity(const Matrix &matrix);
FormulaCondition is_identity(const Each<Matrix> &parts);
llvm::SmallVector<Matrix> where(const Each<Matrix> &parts, const FormulaCondition &condition);

bool reads(const Matrix &matrix, const Index &index);
FormulaCondition reads(const Each<Matrix> &parts, const Index &index);
template <class = void> FormulaCondition reads(const Each<Matrix> &&, const Index &) {
  static_assert(false, "Pass named parts to reads.");
}
template <class = void> FormulaCondition reads(const Each<Matrix> &, const Index &&) {
  static_assert(false, "Pass a named index to reads.");
}
template <class = void> FormulaCondition reads(const Each<Matrix> &&, const Index &&) {
  static_assert(false, "Pass named parts to reads.");
}

} // namespace marble::normalize::declaration
