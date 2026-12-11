#pragma once

// One attempt of a case of a rule header, read from its terms (HeaderTerms.h): its left side as the matcher's pattern,
// with a placeholder for each Matched, Any and Each; its condition, asked of what the pattern matched; its right side,
// written from the same placeholders.
//
// The terms of a sum or product take their placeholders by their requirements: each term goes to
// the placeholder whose requirements it meets, a placeholder without requirements takes the terms that meet no other's,
// and only an Any gives a choice. The pattern lists an Any first, then the terms that are patterns themselves, then
// the placeholders with requirements, then the one without, so that the matcher's first acceptor is the one the
// requirements decide (they do not overlap: Scope::requirementOverlap).

#include "Normalize/Declarations/HeaderTerms.h"
#include "Normalize/Declarations/IndexImages.h"
#include "Normalize/Declarations/Matching.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <forward_list>
#include <optional>
#include <source_location>
#include <string>
#include <string_view>

namespace marble::normalize::declaration {

class HeaderReading {
public:
  HeaderReading(const HeaderTerms &header, const CaseTerms &terms);
  HeaderReading(const HeaderReading &) = delete;
  HeaderReading &operator=(const HeaderReading &) = delete;

  [[nodiscard]] const Formula &leftFormula() const { return *left_.formula; }
  [[nodiscard]] const Matrix &leftMatrix() const { return *left_.matrix; }
  // Whether the case applies to what its left side matched: each Matched<Formula> took a term, every use of a
  // placeholder that matches one value matched the same value, every requirement asked after matching holds, when() is
  // proved (of each group, under each_group, where the matcher asks it) and every if_ and abs of the right side is
  // decided.
  [[nodiscard]] bool holds();
  [[nodiscard]] Formula rightFormula();
  [[nodiscard]] Matrix rightMatrix();
  // The message that names `rule`, `caseName` and the first construct of the case the matcher does not read, with
  // where it is written; none where it reads them all. Its left side, condition and right side are each read once, as
  // an attempt reads them, and an Any must be a term of the sum or product of a left side entry_comprehension(...),
  // one Any there at most (an Any takes the term selected for each attempt, Matching.cpp).
  [[nodiscard]] static std::optional<std::string> unreadConstruct(std::string_view rule, std::string_view caseName,
                                                                  const HeaderTerms &header, const CaseTerms &terms);

private:
  using NodeId = ::marble::declaration::detail::NodeId;
  using Node = ::marble::declaration::detail::Node;

  // What one node reads as. Every object lives in this reading's storage, a std::forward_list of each kind (each object
  // allocated on its own, where a std::deque takes 4 KB for its first): the matcher keeps their addresses.
  struct Value {
    Formula *formula = nullptr; // a formula, an index, a condition read as a bracket's inside, or a list of terms
    Index *index = nullptr;
    Each<Formula> *terms = nullptr;
    Matrix *matrix = nullptr;
    Each<Matrix> *matrixParts = nullptr;
    Matrix *capturedMatrix = nullptr;
    Range *range = nullptr;
    FormulaGroups *groups = nullptr;
  };
  // A construct the matcher does not read (how the author writes it), or a fault of the header (a sentence), and where.
  struct Unread {
    std::string_view text;
    std::source_location source;
    bool sentence = false;
  };
  // A left side reorders a sum's or product's terms (above); a condition or right side keeps them as written.
  enum class Mode : std::uint8_t { pattern, written };
  // The several-term placeholders with requirements of one sum or product of the left side.
  struct Receivers {
    bool sum = false;
    llvm::SmallVector<const Formula *, 2> placeholders;
  };

  [[nodiscard]] const Node &node(NodeId id) const;
  [[nodiscard]] llvm::ArrayRef<NodeId> operands(const Node &node) const;
  Value read(NodeId id, Mode mode);
  Value readSlot(NodeId id, const Node &node);
  Value makeSlot(const Node &slot, NodeId id);
  void addRequirements(const Node &slot, const Value &value);
  // The requirements of a matrix placeholder: reads of a bound index asked of each matrix it takes; reads,
  // does_not_read and has_fixed_size asked of the matrix (of each matrix, for a list); contains(pattern) and
  // matches(pattern) asked once the left side has matched.
  void addMatrixRequirements(const Node &slot, Matrix &value);
  [[nodiscard]] std::optional<llvm::SmallVector<std::int64_t>> literalChoicesOf(const Node &slot) const;
  [[nodiscard]] llvm::DenseSet<std::size_t> slotsIn(NodeId id) const;
  [[nodiscard]] bool holdsAnAny(NodeId id) const;
  [[nodiscard]] bool holdsAWildcard(NodeId id) const;
  [[nodiscard]] bool isNumberLiteral(NodeId id) const;
  void checkFirstInFixedOrderPlacement(NodeId left);
  [[nodiscard]] static bool sameValue(const Value &first, const Value &later);
  void checkOverlap();
  Value readUncached(NodeId id, const Node &node, Mode mode);
  // readUncached, charged (Matching.h's charge): the node it reads, then each term of a list the node reads as.
  Value readCharged(NodeId id, const Node &node, Mode mode);
  // A node that reads nothing a match binds (CaseTerms::constants), read once and kept; and the reading that reads
  // such nodes: the one the attempts at a piece share (Scope::sharedReading) where it reads this case, else this one.
  Value readConstant(NodeId id, const Node &node);
  HeaderReading &constantsReader();
  std::optional<Value> readRuleWord(const Node &node, Mode mode);
  // The number of axes of the row, the column or an index a sum or product runs over (x.axes().size()), as the match
  // reads it.
  std::int64_t axesCount(const Node &axes, Mode mode);
  std::optional<ComprehensionCoordinates> coordinates(NodeId side, Mode mode);
  void findRightSideChoices();
  void readChoiceSlots();
  void askConditionOfEachGroup();
  [[nodiscard]] bool choicesDecided();
  IndexImages &imagesOf(NodeId id, Mode mode);
  Formula &formula(NodeId id, Mode mode);
  Matrix &matrix(NodeId id, Mode mode);
  Each<Matrix> &matrixParts(NodeId id, Mode mode);
  Value readMatrixWord(NodeId id, const Node &node, Mode mode);
  std::optional<FormulaCondition> testMatrixWord(NodeId id);
  std::optional<Axis> coordinate(NodeId id);
  Range &range(NodeId id, Mode mode);
  Each<Formula> &terms(NodeId id, Mode mode);
  Each<Formula> termsOf(NodeId id, Mode mode);
  const Index &index(NodeId id, Mode mode);
  Formula readTerms(const Node &node, Mode mode, bool sum);
  std::optional<Formula> productInMatchedOrder(NodeId product,
                                               std::optional<std::pair<NodeId, NodeId>> substitution = std::nullopt);
  Formula insideOfBracket(NodeId id, Mode mode);
  FormulaCondition requirement(NodeId id, const Formula &self);
  FormulaCondition test(NodeId id);
  FormulaCondition testComparison(const Node &comparison);
  [[nodiscard]] bool readsMatrixCount(NodeId id) const;
  std::optional<FormulaCondition> forEveryTerm(const Node &comparison);
  std::optional<FormulaCondition> forSomeMatrix(const Node &comparison);
  std::optional<FormulaCondition> forSomeTerm(const Node &comparison);
  std::optional<FormulaCondition> ruleWordTest(const Node &node);
  std::optional<std::int64_t> count(NodeId id);
  Condition comparison(const Node &node, Mode mode);
  void unsupported(const Node &node);
  void unread(std::string_view construct, std::source_location source);
  void fault(std::string_view sentence, std::source_location source);
  void checkAnyPlacement();
  void checkMatrixWindows();
  void checkGroupPlacement();
  void findBoundIndicesAndLists();

  Formula &keep(Formula value);
  Index &keep(Index value);
  Matrix &keep(Matrix value);

  const HeaderTerms &header_;
  const CaseTerms &terms_;
  Value left_;
  // The placeholders and the left side's nodes, read once; the condition's and right side's nodes, read anew each time.
  llvm::DenseMap<std::size_t, Value> pattern_;
  llvm::DenseMap<std::size_t, Value> written_;
  // The nodes that read nothing a match binds, read once: no match forgets them, a right side does.
  llvm::DenseMap<std::size_t, Value> constant_;
  // The scope they were read under (Scope::serial).
  std::uint64_t constantScope_ = 0;
  // The attempt whose reading read such nodes for this one (constantsReader), kept while this reading stands.
  std::shared_ptr<const void> sharedAttempt_;
  llvm::SmallVector<const Formula *, 4> takeATerm_;
  llvm::SmallVector<Receivers, 1> receivers_;
  bool unsupported_ = false;
  std::optional<Unread> unread_;
  // While the left side is read: a later use of a placeholder that matches one value is a placeholder of its own.
  bool readingLeft_ = false;
  bool writingRight_ = false;
  // A substituted index is read as a variable for the surrounding sum or product to bind.
  bool indexVariables_ = false;
  bool inGroupPattern_ = false;
  bool readingListCondition_ = false;
  // The indices a sum or product binds: their later uses are the bound index itself.
  llvm::DenseSet<std::size_t> boundIndices_;
  // The Each placeholders a sum or product runs over: they keep their terms apart.
  llvm::DenseSet<std::size_t> listSlots_;
  // Each later use and the first use it must agree with.
  llvm::SmallVector<std::pair<Value, Value>, 2> sameValues_;
  // While a condition is asked of one term of a list (forEveryTerm): the list's node, which reads as that term.
  struct OneTerm {
    std::size_t list;
    Formula *term;
  };
  std::optional<OneTerm> oneTerm_;
  // The Each<Matrix> placeholders a sum, product or Kronecker product over a list runs over: in its body each stands
  // for one matrix of the list, never for a run of a product's factors.
  llvm::DenseSet<std::size_t> matrixListSlots_;
  // The Each<Matrix> placeholders that are terms of a sum of matrices: they take the terms no other part takes.
  llvm::DenseSet<std::size_t> matrixSumTerms_;
  // Decisions and partial values of the right side, with the list whose terms they read.
  struct RightSideChoice {
    NodeId node;
    std::optional<NodeId> list;
  };
  llvm::SmallVector<RightSideChoice, 2> rightSideChoices_;
  // Requirements asked once the left side has matched: contains(pattern) of a matrix placeholder.
  llvm::SmallVector<FormulaCondition, 1> afterMatching_;
  // Under each_group the matcher asks when() of each group (askConditionOfEachGroup), so holds() does not.
  bool conditionPerGroup_ = false;
  std::forward_list<IndexImages> images_;
  std::forward_list<Formula> formulas_;
  std::forward_list<Index> indices_;
  std::forward_list<Each<Formula>> lists_;
  struct ScaledParts {
    Each<Formula> scales;
    Each<Matrix> bodies;
    bool hasScales = false;
  };
  struct MatchedPadding {
    Matrix before;
    Matrix after;
    bool exists = false;
  };
  struct AlignedGroups {
    Each<Matrix> left;
    Each<Matrix> right;
  };
  ScaledParts &scaledParts(NodeId id);
  MatchedPadding &paddingOf(NodeId id);
  AlignedGroups &alignedGroupsOf(NodeId id);
  std::forward_list<ScaledParts> readScales_;
  llvm::DenseMap<std::size_t, ScaledParts *> scaledParts_;
  std::forward_list<MatchedPadding> readPaddings_;
  llvm::DenseMap<std::size_t, MatchedPadding *> matchedPaddings_;
  std::forward_list<AlignedGroups> readAlignedGroups_;
  llvm::DenseMap<std::size_t, AlignedGroups *> alignedGroups_;
  llvm::DenseMap<std::size_t, Value> matchedMatrixLists_;
  std::forward_list<Matrix> matrices_;
  std::forward_list<Each<Matrix>> matrixLists_;
  std::forward_list<Range> ranges_;
  std::forward_list<FormulaGroups> groups_;
};

} // namespace marble::normalize::declaration
