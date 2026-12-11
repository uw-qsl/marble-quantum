#pragma once

#include "Normalize/Declarations/Language.h"
#include "Normalize/Declarations/Matching.h"
#include "marble/math/IntervalPartitionValues.h"

namespace marble::construct {
struct MatchContext;
struct PredicatePlan;
struct DiagonalWeight;
} // namespace marble::construct
namespace marble::construct::declaration {
class FoundValue;
} // namespace marble::construct::declaration

namespace marble::normalize::declaration {

// Reads typed declaration terms through the compiler's shared formula and entry views.
class DeclarationReading {
public:
  DeclarationReading(Scope &scope, const marble::declaration::detail::Arena &arena, construct::MatchContext &match,
                     math::ExactExprs &exact)
      : scope_(scope), arena_(arena), match_(match), exact_(exact) {}

  using Term = marble::declaration::detail::NodeId;
  using Node = marble::declaration::detail::Node;

  [[nodiscard]] const Node &node(Term term) const { return *arena_.find(term); }
  [[nodiscard]] llvm::ArrayRef<Term> operands(Term term) const { return arena_.operands(node(term)); }
  [[nodiscard]] Matrix pattern(Term term);
  [[nodiscard]] bool symmetricPattern(Term term) const;
  [[nodiscard]] Formula formula(Term term);
  [[nodiscard]] Range range(Term term);
  [[nodiscard]] std::optional<math::XId> exactValue(Term term,
                                                    llvm::function_ref<math::XId(math::ExprId)> scopedValue = nullptr);
  [[nodiscard]] std::optional<math::XId> normalization(Term term, Build &build);
  [[nodiscard]] ConditionAnswer decide(Term term);
  [[nodiscard]] bool holds(Term term);
  [[nodiscard]] bool provedNonzero(math::XId value) const { return nonzero_.contains(value.value); }
  [[nodiscard]] bool fault(std::string_view message, std::source_location source);

  // The factors of the weight matched by a diagonal pattern, none where the weight reads an index outside its entry.
  [[nodiscard]] const construct::DiagonalWeight *weightFactors(Term term);
  [[nodiscard]] std::optional<math::XId> closedProduct(Term factors);

  struct IntervalSupport {
    math::XId lower;
    math::XId upper;
  };
  [[nodiscard]] std::optional<IntervalSupport> intervalSupport(Term term);

  struct PartitionReading {
    math::ScaledPartitions partitions;
    math::XId maximum;
  };
  [[nodiscard]] std::shared_ptr<const PartitionReading> intervalPartitions(Term term);

  [[nodiscard]] std::shared_ptr<const construct::PredicatePlan> predicateSupport(Term term);
  // The varying factors of a weight (the factors term) as Boolean tests of comparisons of the coordinates with closed
  // thresholds (construct::readPredicatePlan), in the factors' order; none where a factor is no such test or the
  // closed product has no value. The readers of all_tests_are_comparisons / all_tests_are_conjunctions and the plan a
  // compute of test_of(varying_factor(factors, f)) reads.
  [[nodiscard]] std::shared_ptr<const construct::PredicatePlan> predicatePlan(Term factors);
  // Every test of predicatePlan(factors) is one comparison or comparisons joined by and.
  [[nodiscard]] bool testsAreConjunctions(Term factors);

  // The readers of EntryReaders.h's and DeclarationFormula.h's loaded-value words (EntryReaderValues.cpp): a value
  // (maximum_over, magnitude_bound, a step function's first value), a condition (is_real, the coordinates a formula
  // reads exist, a step function exists), a formula (varying_product, unread_count); nothing where the term is none of
  // them. stepsReading gives a steps_of term's scaled partitions (the step function's cuts and values).
  [[nodiscard]] std::optional<std::optional<math::XId>> entryReaderValue(Term term);
  [[nodiscard]] std::optional<ConditionAnswer> entryReaderCondition(Term term);
  [[nodiscard]] ExpressionRef entryReaderExpression(Term term);
  [[nodiscard]] std::shared_ptr<const PartitionReading> stepsReading(Term steps);
  [[nodiscard]] std::shared_ptr<const PartitionReading> stepsOf(Term subject);
  // The coordinates a formula reads (coordinates_read_by): the enclosing families' indices it reads (env positions,
  // outermost first) and whether it reads the entry's row (or its column, the same on a diagonal).
  struct CoordinatesRead {
    std::vector<std::size_t> families;
    bool row = false;
  };
  [[nodiscard]] std::optional<CoordinatesRead> coordinatesRead(Term formula);
  // The math formula of a Formula term.
  [[nodiscard]] std::optional<math::ExprId> formulaValue(Term term);
  // The bound of a weight that has none by its form: a value found when lowering writes the circuit.
  [[nodiscard]] std::optional<math::XId> foundMaximum(Term weight, math::ExprId value);
  // The values found at the target that the readings made (a magnitude bound without a closed form), each once, for
  // the step list that reads them to note (StepBuilder::noteFound).
  [[nodiscard]] std::vector<std::shared_ptr<const construct::declaration::FoundValue>> foundValues() const {
    std::vector<std::shared_ptr<const construct::declaration::FoundValue>> out;
    for (const auto &[id, value] : foundMade_)
      out.push_back(value);
    return out;
  }

  [[nodiscard]] bool hasCommonCoordinateLayout() const { return commonCoordinateLayout_; }
  void clearMatchViews();
  // The term reads as `formula` from here on. A Value term bound so (a weight read at a code: its axes substituted by
  // the binders' parameters) is read by exactValue at points only, as ONE opaque leaf of its formula
  // (ExactExprs::opaque_scalar), never as its exact operations; an Index term (a binder) keeps its polynomial.
  void bind(Term term, Formula formula);

private:
  [[nodiscard]] bool usesMatchedDiagonalWeight(Term term);
  // A written integer, a coordinate's number of axes or a count of weight factors.
  [[nodiscard]] std::optional<std::int64_t> knownInteger(Term term);
  // The whole number an expression's formula is (a written integer, a binder bound to one), none otherwise.
  [[nodiscard]] std::optional<std::int64_t> wholeNumber(const ExpressionRef &expression);
  // Both sides of a comparison in which each is a known integer and one is not a written integer.
  [[nodiscard]] std::optional<std::pair<std::int64_t, std::int64_t>> comparedKnownIntegers(Term comparison);
  [[nodiscard]] ExpressionRef read(Term term);
  [[nodiscard]] ExpressionRef readNode(Term term);
  [[nodiscard]] ExpressionRef slot(Term term);
  [[nodiscard]] ExpressionRef substituteValue(Term term);
  [[nodiscard]] Condition comparison(Term term);
  [[nodiscard]] std::optional<Axis> side(Term term) const;
  [[nodiscard]] bool isCoordinateRange(Term term) const;

  Scope &scope_;
  const marble::declaration::detail::Arena &arena_;
  construct::MatchContext &match_;
  math::ExactExprs &exact_;
  llvm::DenseMap<std::size_t, std::optional<IntervalSupport>> intervalSupports_;
  llvm::DenseMap<std::size_t, std::shared_ptr<const PartitionReading>> partitionProducts_;
  llvm::DenseMap<std::size_t, std::shared_ptr<const construct::PredicatePlan>> predicateSupports_;
  llvm::DenseMap<std::size_t, std::shared_ptr<const construct::DiagonalWeight>> weightFactors_;
  llvm::DenseMap<std::size_t, std::optional<math::XId>> closedProducts_;
  llvm::DenseMap<std::uint32_t, std::shared_ptr<const construct::declaration::FoundValue>> foundMade_;
  llvm::DenseMap<std::size_t, std::shared_ptr<const PartitionReading>> stepReadings_;
  llvm::DenseMap<std::uint32_t, std::optional<math::XId>> magnitudeBounds_; // by the weight's formula
  std::optional<Term> matchedDiagonalWeight_;
  bool commonCoordinateLayout_ = false;
  llvm::DenseMap<std::size_t, ExpressionRef> expressions_;
  llvm::DenseMap<std::size_t, Range> ranges_;
  llvm::DenseMap<std::size_t, llvm::SmallVector<std::size_t, 2>> expressionUsers_;
  llvm::DenseSet<std::size_t> registeredExpressions_;
  llvm::DenseSet<std::uint32_t> nonzero_;
  // The Value terms bound by bind(): exactValue reads each as one opaque leaf.
  llvm::DenseSet<std::size_t> boundValues_;
};

FormulaCondition powerOfTwo(const Formula &number);

// An exact alternate spelling shared by declaration patterns: a sign pattern power(-1, e) takes a subject not written
// as a power whose value is an integer phase of modulus 2 (IntegerPhase.h), such as phase(e, 2) or exp(pi * im * e).
std::optional<EquivalentOperation> readEquivalentOperation(Scope &scope, math::ExprId subject,
                                                           const Expression &pattern);

} // namespace marble::normalize::declaration
