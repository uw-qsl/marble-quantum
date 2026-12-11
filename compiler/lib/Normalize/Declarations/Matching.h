#pragma once

#include <array>
#include <tuple>

#include "Normalize/Declarations/LegacyLanguage.h"
#include "Normalize/Rule.h"
#include "llvm/ADT/Any.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::normalize::declaration {

// The term and lexical scope shared by all the bindings in one application.
struct TermAnswers;
inline const Env emptyEnvironment;

bool bindKroneckerSides(const Each<Matrix> &factors, const Expression &pattern);

using PublishEquivalent = llvm::function_ref<mlir::LogicalResult(TermId, TermId, const Env &)>;
struct CountedSummand {
  TermId term;
  math::Integer copies;
};

using FlattenedSum = llvm::function_ref<llvm::SmallVector<CountedSummand>()>;
using MatrixClass = llvm::function_ref<std::optional<std::uint32_t>(TermId, const Env &)>;

// The members of a class a rule may read, as they arrived (append-only, so that a reader keeps how many it has read).
// An arrival that precedes the members before it goes in front: the class's order is the preceding arrivals, the last
// first, then the others as they arrived (forEachInOrder).
struct AvailableMatrices {
  struct Arrival {
    TermId term;
    bool precedes;
  };

  void add(TermId term, bool precedes = false) { arrivals.push_back({.term = term, .precedes = precedes}); }
  template <class Visit> void forEachInOrder(Visit &&visit) const {
    for (const auto &arrival : llvm::reverse(arrivals)) {
      if (arrival.precedes) {
        visit(arrival.term);
      }
    }
    for (const auto &arrival : arrivals) {
      if (!arrival.precedes) {
        visit(arrival.term);
      }
    }
  }

  llvm::SmallVector<Arrival, 1> arrivals;
};

using MatrixChoices = llvm::function_ref<std::shared_ptr<const AvailableMatrices>(TermId, const Env &)>;

struct MatrixGroup {
  ExpressionRef scale;
  ExpressionRef body;
  ExpressionRef common;
  llvm::SmallVector<TermId> shared;
  std::optional<std::size_t> position;
  llvm::SmallVector<FormulaPart> scales;
  llvm::SmallVector<TermId> bodies;
  llvm::SmallVector<std::optional<math::ExprId>, 2> copies;
};

struct MatrixGroupReading {
  llvm::SmallVector<MatrixGroup, 1> groups;
  std::vector<TermId> remainder;
  llvm::SmallVector<std::size_t> remainderPositions;
};

class GroupBindings {
public:
  explicit GroupBindings(const MatrixGroup &group);
  ~GroupBindings();
  GroupBindings(const GroupBindings &) = delete;
  GroupBindings &operator=(const GroupBindings &) = delete;
  GroupBindings(GroupBindings &&) = delete;
  GroupBindings &operator=(GroupBindings &&) = delete;

private:
  ExpressionRef scale_;
  ExpressionRef body_;
  ExpressionRef common_;
  std::vector<TermId> previousCommon_;
  std::vector<FormulaPart> previousScales_;
  std::vector<TermId> previousBodies_;
};

// The operands of a matched term equal to one term (a product of k copies of one block: k positions), and what a
// read of that term which knows no position recorded at all of them, so that reading it again records nothing again.
struct EqualOperands {
  llvm::SmallVector<std::uint32_t, 1> positions;
  std::optional<OperandUse> recorded;                           // the strongest use recorded at every position
  std::optional<llvm::SmallVector<std::uint32_t, 1>> notNormal; // the positions not known normal, once asked
};

// Matcher slots are keys. Only the matcher writes them, before the adapter takes the snapshot.
using ConstructionBindings = llvm::DenseMap<const Expression *, std::pair<ExpressionRef, Expression>>;

struct ConstructionMatch {
  TermId entry;
  MatrixType type;
  ConstructionBindings bindings;
};

struct EquivalentOperation {
  llvm::SmallVector<math::ExprId, 2> arguments;
  // An exact fallback for the last argument when its written form differs.
  bool (*matchesLastArgument)(Scope &, math::ExprId, const Expression &);
};

using FormulaProjection = std::optional<bool> (*)(Scope &, math::ExprId, const ExpressionRef &);

// Which placeholder each term of an entry's sum or product went to, by its position, while one Any is tried at each of
// its terms (fillChoices): a term a placeholder without conditions took goes to the same placeholder every time, so it
// is read once.
struct TermAssignment {
  llvm::DenseMap<std::uint32_t, std::uint32_t> placeholderOf;
};

class HeaderReading;

// What the readings of one case of a rule header share while the case is tried at each candidate of one piece
// (LegacyRule.h, fillChoices): the first attempt's reading reads, for every attempt, the parts of the header that no
// candidate changes (CaseTerms::constants), so a list the condition makes of the whole entry is made once a piece.
struct SharedReading {
  // The first attempt, kept while the candidates are tried, and its reading.
  std::shared_ptr<const void> attempt;
  HeaderReading *reader = nullptr;
  // The expressions those parts read as: attached to the scope until the last candidate is tried, whichever attempts
  // match in between (a match releases the scope's other bindings to its redex).
  std::vector<std::weak_ptr<Expression>> attached;
};

// A number no other scope of this process has had (Scope::serial).
std::uint64_t nextScopeSerial();

struct Scope {
  Queries &queries;
  TermId term;
  const Env &env = emptyEnvironment;
  std::string_view workReason;
  llvm::function_ref<mlir::FailureOr<TermId>(TermId, const Env &)> reduce;
  MatrixChoices matrixChoices;
  MatrixClass matrixClass;
  FlattenedSum flattenedSum;
  PublishEquivalent publishEquivalent;
  FormulaProjection projectFormula = nullptr;
  SubjectOrientation orientation = SubjectOrientation::asWritten;
  ExpressionRef groupRemainder;
  llvm::SmallVector<MatrixGroupReading, 1> groupReadings;
  llvm::ArrayRef<MatrixGroup> matchedGroups;
  bool failed = false;
  bool attemptUndecided = false;
  bool sawUndecided = false;
  bool inspect = false;
  std::optional<std::string_view> patternRefusal;
  std::optional<std::uint32_t> matrixPosition;
  std::optional<std::size_t> selectedOccurrence;
  TermAssignment *termAssignment = nullptr;
  SharedReading *sharedReading = nullptr;
  // Where set, a header case records here a term one several-term placeholder with requirements took in a match while
  // another of the same sum or product also accepts it (requirementOverlapAt, HeaderRule.h).
  std::optional<std::string_view> *requirementOverlap = nullptr;
  std::optional<std::size_t> selectedCase;
  // Cases of the same declaration share their outer condition in each view.
  std::optional<math::Tri> *caseCondition = nullptr;
  std::size_t operandsRead = 0;
  const llvm::SmallDenseMap<const Expression *, math::ExprId, 4> *fixedFormulas = nullptr;
  std::optional<math::ExprId> conditionFormula;
  const Expression *selectedPart = nullptr;
  std::optional<std::size_t> formulaOrdinal;
  ExpressionRef conditionMatrix;
  const Expression *conditionIndex = nullptr;
  std::vector<std::uint32_t> positions;
  TermAnswers *answers = nullptr;
  const TermAnswers *answersBeforeCheck = nullptr;
  std::vector<std::weak_ptr<Expression>> bindings;
  std::optional<TermId> comprehension;
  std::optional<Env> boundEnvironment;
  std::optional<std::uint32_t> selectedFactor;
  std::shared_ptr<const std::vector<math::ExprId>> entryFactors;
  // How the rule may read the operands of `term`, and what it read of them so far (readOperand).
  Operands operands = Operands::readAsTheyStand;
  OperandReads operandReads;
  // The rule's left side is marked written(...): it reads the operands of `term` as the program wrote them.
  bool leftSideWritten = false;
  // The current attempt (one case, at one position) had to read an operand not yet normal: its redex is not kept.
  bool attemptNotedAnOperand = false;
  // Some attempt did: the answer is not the one the rule gives where operands are read as they stand.
  bool notedAnOperand = false;
  // An earlier attempt found a redex without noting an operand: a later attempt's notes no longer make the rule's
  // answer unknown (they only drop that attempt's redex).
  bool foundRedexWithoutNotes = false;
  // Every read of an operand so far, in order: each redex keeps how many came before it (Redex::operandUses).
  std::shared_ptr<std::vector<OperandRead>> readsInOrder;
  // The operands of `term` equal to one term, by that term, and the families around them: made once per scope where
  // readOperand needs them, so that reading n operands costs n.
  std::optional<llvm::DenseMap<std::uint32_t, EqualOperands>> equalOperands;
  std::optional<OperandEnvs> operandEnvs;

  const ConstructionMatch *constructionMatch = nullptr;
  // The member being checked can report a reason when a proof remains undecided.
  std::string_view *undecidedConstructionReason = nullptr;
  // Construction matchers may read an operation through an exact equivalent formula.
  llvm::function_ref<std::optional<EquivalentOperation>(Scope &, math::ExprId, const Expression &)> equivalentOperation;
  // This scope among all scopes, never reused: what a reading keeps for the scope it read under (HeaderReading's
  // constants) is told from what another scope at the same address would read.
  std::uint64_t serial = nextScopeSerial();

  [[nodiscard]] const normalize::Term &entry() const {
    return queries.terms().at(constructionMatch ? constructionMatch->entry : comprehension.value_or(term));
  }
  [[nodiscard]] MatrixType type() const {
    return constructionMatch ? constructionMatch->type : queries.terms().at(term).type;
  }
  [[nodiscard]] ConstructionMatch captureConstructionMatch() const;

  void attach(const ExpressionRef &expression);
  [[nodiscard]] std::vector<ExpressionRef> releaseBindings();

  TermAnswers &saved();
  const llvm::Any *semanticReading(const void *question, llvm::function_ref<mlir::FailureOr<llvm::Any>()> ask,
                                   std::optional<math::ExprId> subject = std::nullopt);
  // A reading of `subject` that reads nothing of the term but its scope (its row and column, their shapes, and the
  // environment) and the subject: remembered once for every term of that scope, so that a term written again with the
  // same factors finds what an earlier term of the scope read (a reading kept per term is kept again for each copy).
  // `question` names the reading, its address its key. In builds with assertions a kept reading is asked again for
  // this term in a development check, and a different answer (a reading that read more) is an internal error.
  template <class Reading>
  const Reading *scopedReading(const char *question, math::ExprId subject,
                               llvm::function_ref<mlir::FailureOr<Reading>()> ask) {
    const llvm::Any *kept = keptScopedReading(
        question, subject,
        [&]() -> mlir::FailureOr<llvm::Any> {
          mlir::FailureOr<Reading> read = ask();
          if (mlir::failed(read)) {
            return mlir::failure();
          }
          return llvm::Any(*std::move(read));
        },
        [&](const llvm::Any &found) {
          const mlir::FailureOr<Reading> again = ask();
          return mlir::failed(again) || *again == *llvm::any_cast<Reading>(&found);
        });
    return kept != nullptr ? llvm::any_cast<Reading>(kept) : nullptr;
  }
  const llvm::Any *keptScopedReading(const char *question, math::ExprId subject,
                                     llvm::function_ref<mlir::FailureOr<llvm::Any>()> ask,
                                     llvm::function_ref<bool(const llvm::Any &)> readsAgain);
  // The answers a question reads first (the compilation's, while a check runs; else none) and those it adds to (the
  // check's own while one runs, else the compilation's): a check never adds to the compilation's answers.
  std::pair<const SavedAnswers *, SavedAnswers *> answerStores();
  [[nodiscard]] std::optional<math::ExprId>
  formulaReading(FormulaTransform transform, math::ExprId value,
                 llvm::function_ref<mlir::FailureOr<std::optional<math::ExprId>>()> ask);
  [[nodiscard]] const std::vector<math::ExprId> *factors(math::ExprId value, bool solved = false);
  [[nodiscard]] const Queries::Opened *openedBinder(math::ExprId value);
  [[nodiscard]] const std::vector<math::ExprId> *summands(math::ExprId value);
  [[nodiscard]] std::optional<std::vector<math::Axis>> reads(math::ExprId value);
  [[nodiscard]] std::optional<math::Reading> reading(math::ExprId value);
  [[nodiscard]] std::optional<bool> identity(TermId value);
  [[nodiscard]] std::optional<bool> equal(math::ExprId left, math::ExprId right);
  [[nodiscard]] std::optional<math::Tri> nonnegative(math::ExprId value);

  template <class Answer> std::optional<Answer> answer(mlir::FailureOr<Answer> result) {
    failed = failed || mlir::failed(result);
    return static_cast<std::optional<Answer> &&>(result);
  }
};

// What a reader wants of an operand: only whether it is a sum and what its summands are, or anything else about it.
enum class ReadFor : std::uint8_t { itsSummands, anything };

// The one place where a pattern, a condition or a right side reads a term bound in `scope`: `value`, an
// operand of the matched term, a part of one, or a term the rule built. `position`, where the caller knows it, is the
// operand `value` is or lies in; otherwise every operand equal to `value`. It records how the rule used the operand
// (OperandUse) and answers whether the rule may read `value` now: always where the caller lets it read operands as
// they stand; where it lets it read an operand only once normal, when the operand is known to be normal
// (Queries::knownIrreducible), when it is a written sum read for its summands only (no reduction rule's left side is a
// sum, so the normal form of a sum is the sum of its summands' normal forms), or when the left side is marked
// written(...). Otherwise the operand is noted as not yet normal and the reader answers "no", an answer never used: the
// attempt's redex is dropped, and the rule's answer is not known (OperandReads::known). A part of an operand is read
// only once a pattern has looked into the operand, which read it; a term the rule built is its own to read.
bool readOperand(Scope &scope, TermId value, ReadFor wanted, std::optional<std::uint32_t> position = std::nullopt);
// The first operand of `scope.term` equal to `term`, if one is (the lookup readOperand makes, once per scope).
std::optional<std::uint32_t> firstOperandEqualTo(Scope &scope, TermId term);
// Adds what a nested match at the same term read (a rule's applies<Other>()) to `scope`'s operandReads.
void addNestedReads(Scope &scope, const OperandReads &nested);
// After a rule's attempts at `scope.term`, where operands are read only once normal: an operand it carried to a right
// side as written must be normal all the same where its normal form depends on where it stands, as one that reads a
// family's index does (Queries.h, Family), and where the term keeps its operands flat, as a ⊗ does (Terms::make splices
// an operand whose normal form is a ⊗). Those not known to be normal are added to `reads.notYetNormal`.
void requireNormalWhereCarriedAsWritten(Scope &scope, OperandReads &reads);
// Whether `left`, a rule's left side, is a sum (no reduction rule's may be), or is marked written(...).
bool isSumPattern(const Matrix &left);
inline bool isSumPattern(const Formula &) { return false; }
bool isMarkedWritten(const Matrix &left);
inline bool isMarkedWritten(const Formula &) { return false; }
inline thread_local llvm::SmallVector<ExpressionRef> *literalChoices = nullptr;

std::optional<std::size_t> formulaOccurrences(Scope &scope, const Matrix &pattern);
// The term of the entry that the Any of `pattern` takes in attempt `occurrence` (formulaOccurrences), where that Any
// stands in first_in_fixed_order(...); none for any other pattern.
std::optional<math::ExprId> termTakenInFixedOrder(Scope &scope, const Matrix &pattern, std::size_t occurrence);

// Preserve placeholders while trying a pattern. Matrix slices borrow from immutable terms.
class PatternBindings {
public:
  explicit PatternBindings(const ExpressionRef &pattern,
                           llvm::SmallDenseMap<const Expression *, math::ExprId, 4> *fixed = nullptr);
  void restore();

private:
  struct Saved {
    ExpressionRef expression;
    Scope *scope;
    Form grouping;
    std::size_t firstFormula;
    std::vector<FormulaPart> formulas;
    std::vector<Formula> formulaParts;
    std::optional<IndexBinding> index;
    bool formulaBinder;
    bool pairedParts;
    std::optional<math::ExprId> complement;
    std::optional<std::uint32_t> position;
    llvm::SmallVector<std::size_t> matrixPositions;
    Kind matrixOperation;
    llvm::ArrayRef<TermId> matrixSlice;
    std::optional<ShapeType> neutralShape;
    std::optional<MatrixType> matchedMatrixType;
    std::vector<TermId> matrices;
    std::vector<Matrix> matrixParts;
    std::shared_ptr<const Env> environment;
    std::optional<std::pair<TermId, bool>> withoutBoundary;
  };
  llvm::SmallVector<Saved, 4> saved_;
};

// `rule`'s answer at `scope.term`, remembered for the term under its families where it found no redex (one that found
// redexes is found afresh each time it is asked: Answers.cpp). An answer that is not known is not remembered. Where
// operands are read only once normal, a remembered answer serves only if every operand it read is known to be normal
// now; otherwise the rule is asked again.
mlir::FailureOr<normalize::Matched> savedMatch(Scope &scope, const normalize::Rule *rule,
                                               llvm::function_ref<Matches()> match);
bool matchesMatrix(Scope &scope, TermId subject, const Matrix &pattern, llvm::function_ref<bool()> when);
struct MatrixAlternatives {
  std::size_t positions;
  bool firstOnly = false;
};
std::optional<MatrixAlternatives> matrixAlternatives(const Scope &scope, const Matrix &pattern);
bool matchFormula(Scope &scope, math::ExprId subject, const Formula &pattern, bool retainBindings = true);
bool matches(Scope &scope, const Matrix &pattern, llvm::function_ref<bool()> when);
bool matches(Scope &scope, const Formula &pattern, llvm::function_ref<bool()> when);
bool matchFamily(Scope &scope, const ExpressionRef &pattern, llvm::function_ref<bool()> when);
struct EntryBinder {
  ExpressionRef sum;
  bool first = false;
  // The sum factor the pattern takes is the one first in value order of those it matches (first_in_fixed_order).
  bool byValue = false;
  llvm::SmallVector<ExpressionRef> beside;
};
std::optional<EntryBinder> entryBinder(const Matrix &pattern);
bool matchEntryBinder(Scope &scope, const EntryBinder &pattern, llvm::function_ref<bool()> when);
void keepPossibleBinders(Scope &scope, const EntryBinder &pattern, llvm::SmallVectorImpl<std::uint32_t> &positions);
bool matchFactors(Scope &scope, llvm::ArrayRef<ExpressionRef> placeholders, llvm::ArrayRef<math::ExprId> parts,
                  std::optional<std::uint32_t> omit = std::nullopt);
bool matchAt(Scope &scope, const ExpressionRef &placeholder, math::ExprId subject, std::size_t position,
             Form grouping = Form::formulaProduct);
// Whether the matcher gives `value`, a term of a sum or product, to `placeholder`: its kind, readings and conditions
// accept it.
bool acceptsTerm(Scope &scope, const Formula &placeholder, math::ExprId value);
// Charges `operations` to the meter in force, under the scope's reason, before the matcher does that much work of its
// own: one for each part of a sum or product it gives a placeholder, each term a list word asks its condition of, each
// node of a header's terms it reads and each term of a list a node reads as. False where the meter refuses: the scope
// has failed, as it does where a question it asks is refused, so the attempt ends as a refusal of its budget.
[[nodiscard]] bool charge(Scope &scope, std::size_t operations);
// Whether `value`, the coefficient of a scaled matrix, is accepted by `placeholder`: its category, the indices it reads
// (a coefficient reads no row or column, so its readings name indices) and its conditions.
bool acceptsScale(Scope &scope, Expression &placeholder, math::ExprId value);
bool matchBoundSum(Scope &scope, const ExpressionRef &pattern, math::ExprId subject);
llvm::SmallVector<std::uint32_t> formulaSumFactors(Scope &scope);
Matrix replaceEntryFactor(Scope &scope, const Formula &replacement);
// The terms of the product of the sums `sums` (values, in matched order): one for every choice of one summand from
// each, the last sum's summand changing fastest; none where a summand or a product cannot be read.
Each<Formula> multipliedOut(Scope &scope, llvm::ArrayRef<math::ExprId> sums);
mlir::FailureOr<std::optional<TermId>> kroneckerFactors(Build &build, TermId input, const Env &env);
Formula writtenFactors(Scope &scope, llvm::ArrayRef<math::ExprId> factors);
bool omitRangeGuard();
bool groupedSummandPattern(const Matrix &aggregate);
bool matchMatrixGroups(Scope &scope, const ExpressionRef &sum, llvm::function_ref<bool()> when);
std::size_t boundOccurrences(const Matrix &matrix);
// How a formula is written: as a rule's right side writes it, each product's bounds deciding its brackets and sums
// (narrowSumsByBounds), or as matched, to be read by a rule's condition (`before * sum * after` keeps the sum it
// matched, whatever its bounds decide).
enum class Written : std::uint8_t { tightened, asMatched };
mlir::FailureOr<math::ExprId> write(Build &build, const Formula &formula, Written how = Written::tightened,
                                    bool *missingRange = nullptr);
mlir::FailureOr<math::ExprId> tightenProduct(Build &build, math::ExprId value);
// SummandBounds.cpp: a product's bounds on an index decide its brackets and its sum factors' summands; the product as
// written where they decide none.
mlir::FailureOr<math::ExprId> narrowSumsByBounds(Build &build, math::ExprId value);
mlir::FailureOr<TermId> write(Build &build, const Scope &scope, const Matrix &expression,
                              std::optional<std::size_t> occurrence = std::nullopt);
mlir::FailureOr<Built> writeRightSide(Build &build, const Redex &redex, const Env &env);
mlir::FailureOr<llvm::SmallVector<std::uint32_t, 4>> applicationPositions(Queries &queries, const Redex &redex,
                                                                          const Env &env);
Formula readFormula(Scope &scope, math::ExprId value);
std::optional<math::ExprId> valueOf(Scope &scope, const Formula &formula, bool *missingRange = nullptr);
Matrix readMatrix(Scope &scope, TermId value);
Matrix compose(const Matrix &matrix, MatrixRewrite rewrite);
std::vector<ExpressionRef> operands(const ExpressionRef &expression, Form form);
Scope *scopeOf(const ExpressionRef &expression);

// Remember a reading with multiple formula results using only the written IDs.
// Each use reads the saved results in its own scope.
template <auto Parts> auto as_value(const Formula &formula) {
  using Result = decltype(Parts(formula));
  using Written = std::array<math::ExprId, std::tuple_size_v<Result>>;
  static constexpr char question = 0;
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!value) {
    return Result{};
  }
  const auto compute = [&]() -> mlir::FailureOr<llvm::Any> {
    const auto parts = Parts(formula);
    Written written{};
    for (const auto &[part, output] : llvm::zip_equal(parts, written)) {
      const auto id = valueOf(*scope, part);
      if (!id) {
        return mlir::failure();
      }
      output = *id;
    }
    return llvm::Any(written);
  };
  const auto *saved = llvm::any_cast<Written>(scope->semanticReading(&question, compute, value));
  Result result{};
  if (saved) {
    for (const auto &[part, id] : llvm::zip_equal(result, *saved)) {
      part = readFormula(*scope, id);
    }
  }
  return result;
}

} // namespace marble::normalize::declaration
