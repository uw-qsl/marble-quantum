#pragma once

// The step list of a Pattern header: a header matched by its lhs() pattern, whose when(), subnormalization() and
// circuit() are read by DeclarationReading. Its circuit, written in CircuitWords.h's verbs, is read into the one step
// list (StepList.h) through the symbolic reader below; the adapter (ConstructionAdapter.cpp) routes a circuit there
// when CircuitPlacement does not read every word of it, and makes the leaf.

#include "Construct/RegisterCircuit.h"
#include "Construct/StepList.h"
#include "Normalize/Declarations/DeclarationReading.h"

namespace marble::construct::steps {

// Operands of a Pattern header's circuit. Values are DeclarationReading's exact values (a binder of an enclosing
// repeat or for_each_value_of reads as the binder's exact parameter); row.qubits() and column.qubits() are the
// coordinate registers: the input where both coordinates share it (a square entry, or a common layout; the input
// moves onto the output after the steps), else the rows the output and the columns the input; shapes are the scope's;
// a table's amplitudes are exact values with their angles; a condition is decided where the list is built.
class SymbolicReader final : public OperandReader {
public:
  SymbolicReader(normalize::declaration::DeclarationReading &reading, normalize::declaration::Scope &scope,
                 MatchContext &match, Value rowWidth, Value columnWidth, bool sharedCoordinates)
      : reading_(reading), scope_(scope), match_(match), rowWidth_(rowWidth), columnWidth_(columnWidth),
        shared_(sharedCoordinates) {}
  // The builder whose binders the values read (set once, when the builder exists).
  void attach(StepBuilder &builder) { builder_ = &builder; }

  std::optional<Value> value(Term term) override;
  std::optional<Wires> wires(Term term) override;
  std::vector<ChildCircuit> circuitsOf(Term) override { return {}; }
  std::optional<StatePreparation> state(Term prepareState, const Wires &q) override;
  std::optional<ShapeType> shape(Term range) override;
  std::optional<bool> decided(Term condition) override;
  std::optional<Wires> coordinateWires(Term coordinate) override;
  std::optional<llvm::SmallVector<Value, 2>> coordinateExtents(Term coordinate) override;
  // A condition on the row as comparisons of its axes with exact bounds (literalsOf: one comparison of a component
  // with a closed threshold is one or two of them), joined by and / or / not; else a parity of its bits; or decided on
  // every value of the row.
  std::optional<CoordinateTest> coordinateTest(Term condition) override;
  // The range's size, DeclarationReading's.
  std::optional<Value> extent(Term range) override;
  // The binder bound in the reading to the number.
  bool readAt(Term binder, Value value) override;
  std::optional<std::vector<Value>> stepArguments(Term steps) override;

private:
  // Binds every binder the term reads to its exact parameter in the reading; false where the term reads a binder
  // no enclosing step bound (its value is then not read: DeclarationReading has no meaning for it).
  [[nodiscard]] bool bindBinders(Term term);
  // The register of row or column, and its shape.
  [[nodiscard]] std::optional<Wires> coordinate(Term side) const;
  [[nodiscard]] Wires coordinate(bool rows) const;
  [[nodiscard]] std::optional<ShapeType> shapeOf(Term side) const;
  // The axes of a coordinates_read_by list, most significant first (the enclosing families it reads, the innermost
  // first, then the row; each coordinate's axes in order, the last lowest): the loader's slots (Loader.cpp decode).
  struct ListAxis {
    std::string name;   // the variable; the row's axes name the column too (a diagonal's column is its row)
    std::string column; // the column's variable for the row's axes, else empty
    std::vector<std::uint32_t> path; // the axis (1-based) of a coordinate of several axes, else empty
    Value extent;
  };
  struct ListCoordinates {
    std::vector<ListAxis> axes;
    Wires wires; // the registers joined, lowest first: the row, then the families outermost first
  };
  [[nodiscard]] std::optional<ListCoordinates> listCoordinates(Term list);
  // Each substituting(f, coordinates, values) in the term bound in the reading to f with each coordinate's axes
  // replaced by the binders' exact parameters (one per axis); false where one cannot be.
  [[nodiscard]] bool bindSubstitutions(Term term);

  normalize::declaration::DeclarationReading &reading_;
  normalize::declaration::Scope &scope_;
  MatchContext &match_;
  Value rowWidth_;
  Value columnWidth_;
  bool shared_;
  StepBuilder *builder_ = nullptr;
  // Terms whose binders are all bound in the reading.
  llvm::DenseSet<std::size_t> checked_;
  // Binders read at a number (readAt).
  llvm::DenseSet<std::size_t> fixed_;
  // substituting terms bound in the reading to their substituted formula.
  llvm::DenseSet<std::size_t> substituted_;
};

// A list as the adapter's register circuit plan (StepRegisters.cpp): priced once at match, written per size.
[[nodiscard]] mlir::FailureOr<declaration::RegisterCircuitPrice> priceRegisterCircuit(const StepPlan &plan,
                                                                                      MatchContext &match);
[[nodiscard]] mlir::LogicalResult writeRegisterCircuit(const StepPlan &plan, LowerContext &lower,
                                                       llvm::ArrayRef<circuit::Qubit> input,
                                                       llvm::ArrayRef<circuit::Qubit> output);

// The lists of a Pattern header's circuit (one per alternative).
[[nodiscard]] mlir::FailureOr<std::vector<StepList>>
readPatternSteps(normalize::declaration::DeclarationReading &reading, normalize::declaration::Scope &scope,
                 MatchContext &match, const marble::declaration::detail::Arena &terms, Term circuit,
                 std::string_view header, bool fallback, Value rowWidth, Value columnWidth, bool sharedCoordinates);

// Whether the list is a unitary on the coordinates with the matrix as its block (CircuitPlacement's
// hasUnitaryBlock): a square entry, no fresh or shared register, no qubit kept and no temporaries in `inventory` (a
// temporary AND is uncomputed by a measurement; a kind that projects inside its own gates counts the qubits it
// projects among those it keeps), no projection that runs (a repeat proved to run 0 times runs none) and no part,
// every extent of the rows a power of two. Then the matrix is α times that unitary: σ₁ = α.
[[nodiscard]] mlir::FailureOr<bool> unitaryBlock(const StepList &list, const select::Inventory &inventory,
                                                 MatrixType type, math::ExactExprs &exact, normalize::Queries &queries);

} // namespace marble::construct::steps
