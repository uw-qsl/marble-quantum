#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <atomic>
#include <concepts>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <source_location>
#include <string_view>
#include <type_traits>
#include <utility>

namespace marble::declaration::detail {

enum class Sort : std::uint8_t {
  index,
  formula,
  condition,
  range,
  qubit,
  qubits,
  matrix,
  pattern,
  circuit,
  reversibleCircuit,
  groups,
  intervalSupport,
  intervalPartitions,
  predicateSupport,
  indexImages,
  alignedGroups,
  kroneckerPadding,
  weightFactors,
  // ---- Sorts of loaded-values ----
  stepFunction,
  coordinateList,
};

// Wider than a byte: the five vocabulary groups and the two node hosts add their operations in blocks below.
// NOLINTNEXTLINE(performance-enum-size): a byte holds today's 230 and not the next group's, which must not fail here
enum class Operation : std::uint16_t {
  integer,
  wildcard,
  truth,
  row,
  column,
  slot,
  eachSlot,
  anySlot,
  noIndex,
  anyIndex,
  reads,
  applies,
  rewrittenBy,
  add,
  subtract,
  multiply,
  kronecker,
  scaleMatrix,
  divide,
  modulo,
  shiftRight,
  bitXor,
  bitAnd,
  bitwiseAndXorOf,
  baseTwoLogarithm,
  isZero,
  equal,
  unequal,
  less,
  atMost,
  greater,
  atLeast,
  conjunction,
  disjunction,
  negation,
  power,
  parity,
  phase,
  exponential,
  magnitude,
  sign,
  matches,
  bracket,
  containsExactlyOne,
  substitute,
  factors,
  summands,
  axisGroups,
  splitIntoAxisGroups,
  axisGroupsInOrder,
  kroneckerByAxisGroups,
  partsBySidesRead,
  factorsOfTerms,
  degreeIn,
  enclosingMatrix,
  isSum,
  scaledBracketSum,
  fewProductTerms,
  wholeNumber,
  size,
  sum,
  product,
  asWritten,
  interval,
  ofIndex,
  indexOfRange,
  in,
  powerOfTwo,
  axes,
  comprehension,
  diagonal,
  diagonalWeightFactors,
  thoseWhere,
  firstOf,
  withoutFactors,
  powerBase,
  integerExponent,
  identity,
  isDiagonal,
  isRational,
  isEven,
  typedAsValue,
  groupedBySharedIndex,
  eachTerm,
  multipliedOut,
  firstInFixedOrder,
  oneOf,
  reduced,
  exactValue,
  pairOfIndices,
  anyParameter,
  eachGroup,
  exchange,
  readsOnly,
  containsPart,
  oneToOne,
  imagesFillTheOtherSide,
  fixedSize,
  signKnown,
  pattern,
  qubits,
  width,
  lowest,
  from,
  where,
  qubitAt,
  wireIs,
  binder,
  temporary,
  repeat,
  sequence,
  branch,
  inverse,
  controlled,
  computeUseUncompute,
  keptStorage,
  relativePhaseAnd,
  h,
  x,
  z,
  cx,
  parityInto,
  amplitude,
  applyPhase,
  readIntervalSupport,
  hasIntervalSupport,
  closedProduct,
  intervalLimits,
  encodePartitionWeights,
  readPredicateSupport,
  hasPredicateSupport,
  closedCount,
  postselectPredicates,
  postselect,
  exactNumber,
  placedRegisters,
  directSum,
  kroneckerOver,
  orderedWindow,
  productBoundary,
  isIdentity,
  isMatrixOfAFunction,
  indexImages,
  indexMap,
  isSumThroughScales,
  filterMatrices,
  firstMatrix,
  hasScalesAndNoSumFactors,
  matrixScales,
  withoutScales,
  asOneEntry,
  identityPadding,
  paddingExists,
  paddingSide,
  alignedGroups,
  alignedSide,
  productOrFallback,
  matrixFactors,
  productFactors,
  matchesAndNotes,
  closedAndVaryingFactors,
  varyingCount,
  // The circuit vocabulary of Construct/CircuitWords.h and the conditions on a register's value it reads.
  registerIn,
  registerOneOf,
  registerEquals,
  registerAtLeast,
  above,
  below,
  joined,
  widthOfRange,
  argument,
  arccosine,
  piConstant,
  imaginaryUnit,
  fractionOfTurn,
  eachValue,
  freshQubits,
  alternatives,
  circuitOf,
  prepareState,
  postselectZero,
  addTo,
  copyTo,
  computeInto,
  swapQubits,
  lookupInto,
  rotate,
  phaseBy,
  fourierTransform,
  gather,
  changeModeBasis,
  unitaryCompletion,
  s,
  y,
  rotateAbout,
  pauliWord,
  assignTo,
  moveOnto,
  subtractFrom,
  multiplyBy,
  component,
  uncontrolled,
  permuteQubits,
  valueAt,
  qubitsHolding, // qubits_holding(i): the qubits that hold an index (an enclosing family's)
  heldValue,     // q.value(): the index a list of qubits holds
  // ---- Operations of phases-bits ----
  bitMonomials,
  monomialBits,
  monomialCoefficient,
  explicitMatrix,
  maximum,
  // ---- Operations of loaded-values ----
  testOf,
  varyingFactor,
  allTestsAreComparisons,
  allTestsAreConjunctions,
  selectFormula,
  isReal,
  substituteValues,
  maximumOver,
  magnitudeBound,
  coordinatesReadBy,
  coordinatesNotRead,
  hasCoordinates,
  stepsOf,
  hasSteps,
  stepsFirst,
  stepsChanges,
  stepsCut,
  stepsValue,
  stepsValueBefore,
  varyingProduct,
  // ---- Operations of transforms-bases ----
  unitaryCircuitOf,
  // ---- Operations of many-body ----
  // diagonal_in_basis(matrix, basis, k) of Construct/CircuitWords.h.
  diagonalInBasis,
  // ---- Operations of parts words ----
  everySummand, // a sum each of whose summands matches the pattern with values of its own (Construct/PartsWords.h)
};

struct NodeId {
  std::uint64_t arena = 0;
  std::size_t position = 0;
  friend bool operator==(NodeId, NodeId) = default;
};

struct Literal {
  std::uint64_t magnitude = 0;
  bool negative = false;
  friend bool operator==(Literal, Literal) = default;

  template <std::integral Integer> static Literal from(Integer value) {
    static_assert(sizeof(Integer) <= sizeof(magnitude));
    const auto bits = static_cast<std::uint64_t>(value);
    return value < 0 ? Literal{.magnitude = std::uint64_t{0} - bits, .negative = true}
                     : Literal{.magnitude = bits, .negative = false};
  }
};

// The operand slice and node are immutable after append. Every edge points to an earlier node.
struct Node {
  Operation operation;
  Sort sort;
  std::size_t firstOperand;
  std::size_t operandCount;
  Literal literal;
  std::source_location source;
  const void *rule;
};

// The first error in a declaration, at the author expression that produced it.
struct DeclarationIssue {
  std::string_view message;
  std::source_location source;
};

class Arena {
public:
  Arena() : identity_(++lastIdentity_) {}
  Arena(const Arena &) = delete;
  Arena &operator=(const Arena &) = delete;

  NodeId append(Operation operation, Sort sort, llvm::ArrayRef<NodeId> operands, std::source_location source,
                Literal literal = {}, const void *rule = nullptr) {
    for (const NodeId operand : operands) {
      if (!find(operand)) {
        reportIssue("term belongs to a different declaration", source);
        return {};
      }
    }
    const auto firstOperand = operands_.size();
    llvm::append_range(operands_, operands);
    const auto position = nodes_.size();
    nodes_.push_back({.operation = operation,
                      .sort = sort,
                      .firstOperand = firstOperand,
                      .operandCount = operands.size(),
                      .literal = literal,
                      .source = source,
                      .rule = rule});
    return {.arena = identity_, .position = position};
  }

  [[nodiscard]] const Node *find(NodeId id) const {
    return id.arena == identity_ && id.position < nodes_.size() ? &nodes_[id.position] : nullptr;
  }

  // Readers call this after finding the node. The returned slice is valid until the next append.
  [[nodiscard]] llvm::ArrayRef<NodeId> operands(const Node &node) const {
    return llvm::ArrayRef(operands_).slice(node.firstOperand, node.operandCount);
  }

  void reportIssue(std::string_view message, std::source_location source) {
    if (!issue_) {
      issue_.emplace(message, source);
    }
  }

  [[nodiscard]] const std::optional<DeclarationIssue> &issue() const { return issue_; }

private:
  static inline std::atomic<std::uint64_t> lastIdentity_ = 0;
  const std::uint64_t identity_;
  llvm::SmallVector<Node, 32> nodes_;
  llvm::SmallVector<NodeId, 64> operands_;
  std::optional<DeclarationIssue> issue_;
};

// Building a header installs a scope for its small immutable handles. Nested builds restore the outer scope.
class DeclarationBuild {
public:
  explicit DeclarationBuild(Arena &arena) : previous_(std::exchange(active_, &arena)) {}
  ~DeclarationBuild() { active_ = previous_; }
  DeclarationBuild(const DeclarationBuild &) = delete;
  DeclarationBuild &operator=(const DeclarationBuild &) = delete;

  static NodeId append(Operation operation, Sort sort, llvm::ArrayRef<NodeId> operands, std::source_location source,
                       Literal literal = {}, const void *rule = nullptr) {
    return active_ ? active_->append(operation, sort, operands, source, literal, rule) : NodeId{};
  }

  static void reportIssue(std::string_view message, std::source_location source) {
    if (active_) {
      active_->reportIssue(message, source);
    }
  }

private:
  static inline thread_local Arena *active_ = nullptr;
  Arena *const previous_;
};

struct Access;

template <Sort SortOfValue> class Value {
  friend struct Access;

protected:
  explicit Value(NodeId id) : id_(id) {}

private:
  const NodeId id_;
};

struct Access {
  template <Sort sort> static NodeId id(Value<sort> value) { return value.id_; }

  template <class T> static T value(NodeId id) { return T(id); }
};

template <class T>
[[nodiscard]] T make(Operation operation, std::initializer_list<NodeId> operands, std::source_location source,
                     Literal literal = {}, const void *rule = nullptr) {
  return Access::value<T>(DeclarationBuild::append(operation, T::sort, operands, source, literal, rule));
}

template <class T>
concept Integer = std::integral<T> && !std::same_as<T, bool>;

} // namespace marble::declaration::detail
