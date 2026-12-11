#pragma once

#include <expected>
#include <variant>

#include "Normalize/Declarations/DeclarationReading.h"
#include "Select/Inventory.h"

#include "marble/Circuit/Builder.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

namespace marble::circuit::passes {
enum class Kind : std::uint8_t;
}

namespace marble::construct {
struct LowerContext;
}

namespace marble::construct::declaration {

using namespace normalize::declaration;

class Circuit;
class Qubit {
public:
  friend bool operator==(const Qubit &, const Qubit &) = default;

private:
  friend class Circuit;
  // A loop identifier distinguishes the representative of a symbolic loop from a fixed qubit in the register.
  Qubit(Circuit &circuit, unsigned reg, std::uint64_t position, std::size_t loop = 0)
      : circuit_(&circuit), register_(reg), position_(position), loop_(loop) {}
  Circuit *circuit_;
  unsigned register_;
  std::uint64_t position_;
  std::size_t loop_;
  math::XId positionInRepeat_{};
  math::XId indexInSlice_{};
  math::XId sliceWidth_{};
};

struct QubitEquals {
  Qubit qubit;
  int value;
  friend bool operator==(const QubitEquals &, const QubitEquals &) = default;
};

inline QubitEquals operator==(Qubit qubit, int value) { return {.qubit = qubit, .value = value}; }

class Circuit {
public:
  Circuit(Scope &scope, math::ExactExprs &exact, math::XId width, bool transpose = false,
          bool commonCoordinateLayout = false);
  class Plan;
  void interpret(normalize::declaration::DeclarationReading &reading, marble::declaration::detail::NodeId circuit);
  // Whether interpret() takes every word of the circuit; a circuit it does not is read into the step list.
  [[nodiscard]] static bool reads(const normalize::declaration::DeclarationReading &reading,
                                  marble::declaration::detail::NodeId circuit);
  [[nodiscard]] Plan takePlan() &&;
  [[nodiscard]] static mlir::LogicalResult write(const Plan &plan, LowerContext &lower,
                                                 llvm::ArrayRef<circuit::Qubit> in, llvm::ArrayRef<circuit::Qubit> out);
  [[nodiscard]] std::expected<select::Inventory, std::string_view> count();
  [[nodiscard]] bool failed() const { return failed_; }
  [[nodiscard]] mlir::FailureOr<bool> hasUnitaryBlock();
  [[nodiscard]] bool boundsCounts() const { return boundsCounts_; }
  [[nodiscard]] std::size_t visitedGates() const { return visitedGates_; }
  void postselect(const RangeCondition &condition);

private:
  Circuit(MatrixType type, LowerContext &lower, llvm::ArrayRef<circuit::Qubit> in, llvm::ArrayRef<circuit::Qubit> out,
          bool transpose, bool sharedCoordinates);
  struct Register {
    math::XId width;
    llvm::SmallVector<circuit::Qubit> qubits;
    mlir::Value allocated;
    llvm::SmallVector<mlir::Value, 0> priorAllocations;
    bool temporary = false;
    unsigned concreteWidth = 0;
  };
  [[nodiscard]] unsigned coordinateRegister(Axis axis) const;
  unsigned allocate(math::XId width, bool temporary);
  unsigned writtenWidth(math::XId width);
  void allocateWritten(Register &reg);
  math::XId scalar(const Formula &formula);
  math::XId scalar(math::ExprId value);
  [[nodiscard]] math::XId integer(std::int64_t value) { return exact_.number(math::Rational(value)); }
  void reject(std::string_view reason);
  std::size_t beginRepeat(math::XId count, math::XId first, std::optional<unsigned> registerId);
  Formula indexValue(const math::Integer &value, std::size_t loop);
  mlir::FailureOr<math::Integer> planCountAt(math::XId value, llvm::StringRef purpose);
  mlir::FailureOr<std::uint64_t> planIndexAt(math::XId value, llvm::StringRef purpose);
  mlir::FailureOr<math::XId> planValueAt(math::XId value, llvm::StringRef purpose);
  void bindPosition(std::size_t loop, std::optional<math::Integer> position);

  void endRepeat();
  [[nodiscard]] circuit::Qubit written(Qubit qubit);
  enum class Gate : std::uint8_t { x, z, h, ry, rz, gphase, computeAnd, uncomputeAnd };
  // An interval of controls, such as every data qubit below the top one.
  struct ControlSlice {
    unsigned registerId;
    math::XId start;
    math::XId width;
    friend bool operator==(const ControlSlice &, const ControlSlice &) = default;
  };
  struct Instruction {
    Gate gate;
    std::optional<Qubit> target;
    llvm::SmallVector<QubitEquals, 2> controls;
    std::optional<math::XId> angle;
    bool cancelsOutsideControls;
    bool phasePresenceUnproved = false;
    llvm::SmallVector<ControlSlice, 1> controlSlices;
  };
  struct RegisterLifetime {
    unsigned registerId;
    bool opens;
  };
  struct FullRangeProjection {
    Axis axis;
    ShapeType shape;
    bool checksUntouchedInput = false;
  };
  struct IntervalProjection {
    Axis axis;
    math::XId low;
    math::XId high;
    bool clipsToSupport = false;
  };
  struct RejectAll {};
  using ProjectionTest = std::variant<QubitEquals, FullRangeProjection, IntervalProjection, RejectAll>;
  struct ProjectionComparison {
    math::XId width;
    math::XId threshold;
    math::XId compares;
    math::XId rejects;
    std::optional<unsigned> component;
    bool rejectsAtLeast;
  };
  struct ProjectionAlias {
    std::size_t loop;
    std::uint64_t position;
  };
  struct Projection {
    ProjectionTest accept;
    llvm::SmallVector<QubitEquals, 4> controls;
    bool inheritsControls;
    bool reusesSource = false;
    llvm::SmallVector<ProjectionComparison, 2> comparisons;
    unsigned additionalBitControls = 0;
    std::optional<ProjectionAlias> alias;
    bool priceNeedsPlacement = false;
    math::XId kept;
    math::XId scratch;
  };
  [[nodiscard]] static auto wireKey(const QubitEquals &control) {
    const auto &wire = control.qubit;
    return std::tuple(wire.register_, wire.positionInRepeat_ == math::XId{} ? wire.loop_ : 0, wire.position_,
                      wire.positionInRepeat_.value);
  }
  [[nodiscard]] static bool varies(Qubit wire) { return wire.loop_ != 0 || wire.positionInRepeat_ != math::XId{}; }
  [[nodiscard]] math::XId positionOf(Qubit wire);
  [[nodiscard]] std::optional<math::XId> constantPositionDifference(Qubit left, Qubit right);
  [[nodiscard]] std::optional<llvm::SmallVector<QubitEquals, 4>> effectiveControls();
  void project(ProjectionTest accept);
  void rejectUnderControls();
  void countProjection(const Projection &projection, math::XId copies, bool withoutOutsideControls);
  void writeProjection(const Projection &projection);
  void writeLifetime(RegisterLifetime lifetime);
  void trackLifetime(RegisterLifetime lifetime);
  static circuit::passes::Kind circuitKind(Gate gate, bool reversed);
  void emitControlledX(Qubit control, Qubit target);
  void emit(Gate gate, std::optional<Qubit> target, std::optional<math::XId> angle = std::nullopt);
  void writeGate(const Instruction &instruction, bool reversed = false);

  // Both runs refer to each instruction and nested sequence by its position in the arena.
  // A default undo visits the same sequence in the opposite direction.
  struct SequenceView {
    std::size_t node = 0;
    bool reversed = false;
    friend bool operator==(const SequenceView &, const SequenceView &) = default;
  };
  struct SequenceParts {
    llvm::SmallVector<SequenceView, 2> parts;
  };
  struct WithoutOutsideControls {
    friend bool operator==(WithoutOutsideControls, WithoutOutsideControls) = default;
  };
  using SequenceCondition = std::variant<math::XId, WithoutOutsideControls>;
  struct SequenceChoice {
    SequenceCondition condition;
    SequenceView yes;
    SequenceView no;
  };
  struct SequenceRepeat {
    SequenceView body;
    math::XId copies;
    std::size_t loop;
    math::XId start;
    std::optional<unsigned> fullRegister;
  };
  struct SequencePlacement {
    SequenceView view;
    std::size_t loop;
    math::XId position;
  };
  struct PhasePower {
    SequenceView unit;
    math::XId copies;
  };
  struct ThresholdRotations {
    Axis axis;
    std::shared_ptr<const normalize::declaration::DeclarationReading::PartitionReading> plan;
    math::XId comparisons;
    math::XId ands;
    math::XId flips;
    math::XId scratch;
  };
  void
  recordThresholdRotations(Axis axis,
                           std::shared_ptr<const normalize::declaration::DeclarationReading::PartitionReading> plan);
  void countThresholdRotations(const ThresholdRotations &plan, math::XId copies);
  void writeThresholdRotations(const ThresholdRotations &plan);

  struct PredicateProjection {
    Axis axis;
    ShapeType shape;
    std::shared_ptr<const construct::PredicatePlan> plan;
    select::Inventory price;
  };
  void recordPredicateProjection(Axis axis, std::shared_ptr<const construct::PredicatePlan> plan);
  void countPredicateProjection(const PredicateProjection &projection, math::XId copies);
  void writePredicateProjection(const PredicateProjection &projection);

  struct SequenceNode {
    std::variant<SequenceParts, Instruction, RegisterLifetime, Projection, SequenceChoice, SequenceRepeat,
                 SequencePlacement, ThresholdRotations, PredicateProjection>
        contents;
    bool mayBeEmpty = false;
    bool reversible = true;
    bool lifetimeOnly = false;
    bool controlDependent = false;
    // A barrier whose inventory already prices zero when the barrier is absent.
    std::optional<math::XId> barrierPresent;
    std::optional<PhasePower> phasePower;
  };
  class SequenceJoin;
  class Interpreter;
  SequenceView recordProjection(Projection projection);
  [[nodiscard]] std::optional<SequenceView> partitionProjection(SequenceView view, std::size_t loop);
  void reuseProjectionSources(SequenceView root);
  struct SequenceFrame {
    llvm::SmallVector<SequenceView, 2> pending;
  };
  struct Repeat {
    math::XId bound;
    math::XId first;
    std::string variable;
    bool usesIndex = false;
    std::optional<unsigned> fullRegister;
  };

  void beginSequenceFrame();
  SequenceView endSequenceFrame();
  SequenceView recordGate(Instruction instruction);
  SequenceView recordPhase(Instruction phase, std::optional<math::XId> presence);
  SequenceView recordLifetime(RegisterLifetime lifetime);
  SequenceView reduceLocalControls(SequenceView root);
  SequenceView reduceControlSpans(llvm::ArrayRef<SequenceView> parts);
  SequenceView expandConjunction(const Instruction &instruction);
  void appendSequence(SequenceView view);
  SequenceView finishRecording();
  void writeSequence(llvm::ArrayRef<SequenceNode> nodes, SequenceView view);
  void endSequenceRepeat(std::size_t id);
  bool countSequences();
  void countStorage(SequenceView root);
  bool countSequenceAt(SequenceView root, bool withoutOutsideControls);
  void countGate(const Instruction &instruction, math::XId copies, bool reversed);
  [[nodiscard]] math::XId controlSliceWidth(const Instruction &instruction);
  [[nodiscard]] math::XId controlWorkspace(const Instruction &instruction);
  SequenceView concatenate(llvm::ArrayRef<SequenceView> parts);
  SequenceView choose(const SequenceCondition &condition, SequenceView yes, SequenceView no);
  SequenceView repeated(SequenceRepeat repeat);
  SequenceView placed(SequencePlacement placement);
  math::XId present(math::XId count);
  math::XId sequenceIsPresent(SequenceView view, bool withoutOutsideControls);
  bool areInverseWords(SequenceView left, SequenceView right);
  [[nodiscard]] std::size_t primitivePeriod(llvm::ArrayRef<SequenceView> word);
  [[nodiscard]] bool emptyAtPlacement(llvm::ArrayRef<SequenceNode> nodes, SequenceView view,
                                      llvm::DenseMap<std::size_t, bool> &memo);
  math::XId sameOperands(const Instruction &before, const Instruction &after);
  [[nodiscard]] std::optional<math::XId> angleOf(const Instruction &instruction, bool reversed);

  Scope *scope_;
  MatrixType type_;
  math::ExactExprs &exact_;
  LowerContext *lower_ = nullptr;
  select::Inventory inventory_;
  llvm::SmallVector<Register> registers_;
  llvm::SmallVector<Repeat> loopBounds_;
  llvm::SmallVector<std::size_t> repeats_;
  llvm::SmallVector<SequenceNode, 1> sequenceNodes_;
  std::array<llvm::DenseMap<std::size_t, math::XId>, 2> sequencePresence_;
  llvm::SmallVector<SequenceFrame> sequenceFrames_;
  std::optional<SequenceView> root_;
  llvm::SmallVector<std::optional<math::Integer>> boundPositions_;
  llvm::SmallVector<QubitEquals, 2> controls_;
  llvm::SmallVector<ControlSlice, 1> controlSlices_;
  llvm::StringMap<std::size_t> indicesInScope_;
  llvm::ArrayRef<std::string> boundNames_;
  std::optional<math::Names> bindings_;
  // The compact price needs a binding proof for an iteration-dependent value or wire.
  bool needsBindings_ = false;
  bool boundsCounts_ = false;
  std::size_t visitedGates_ = 0;
  bool inputMayHaveChanged_ = false;
  bool outsideControls_ = true;
  bool failed_ = false;
  bool transpose_ = false;
  bool sharedCoordinates_ = false;
};

class Circuit::Plan {
public:
  Plan(Plan &&) = default;
  Plan &operator=(Plan &&) = delete;
  [[nodiscard]] bool sharesCoordinateRegister() const { return sharedCoordinates_; }

private:
  friend class Circuit;
  Plan() = default;
  MatrixType type_;
  llvm::SmallVector<SequenceNode, 1> nodes_;
  llvm::SmallVector<Register> registers_;
  SequenceView root_;
  llvm::SmallVector<std::string> boundNames_;
  bool transpose_ = false;
  bool sharedCoordinates_ = false;
};

} // namespace marble::construct::declaration
