#pragma once

// The match selection hands a construction read at an e-graph class (PartsWords.h): per summand, the values its
// placeholders took, bound by their order in the construction's pattern; and the found values the construction's
// readers return as leaves of the declaration arena (a class's circuit as a Matrix, qubits of the class's registers as
// Qubits, an exact number as a Formula), which the circuit's interpreter reads back from here.

#include <optional>
#include <vector>

#include "Construct/ChildCircuit.h"
#include "Construct/PartsWords.h"
#include "Construct/RegisterCircuit.h"
#include "Select/Schur.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::declaration::detail {
// What subnormalization_of(matrix) is where a class is being read (ClassMatch::active).
[[nodiscard]] Formula subnormalizationAtClass(Matrix matrix);
} // namespace marble::declaration::detail

namespace marble::construct::declaration {

using marble::declaration::detail::NodeId;

// One placeholder's value as a selection loop matched it: an Index, a Formula (closed factors multiplied; none is 1),
// a Matrix (one child) or an Each<Matrix>'s run (its children in order).
struct ClassValue {
  enum class Kind : std::uint8_t { index, formula, matrix, matrices };
  Kind kind = Kind::index;
  std::int64_t index = 0;
  std::vector<math::ExprId> factors;
  std::vector<ChildCircuit> matrices;
};

// A part's rows and columns as counts of the class's data unit (the largest block of qubits every part spans whole).
struct UnitCounts {
  unsigned rows = 0;
  unsigned columns = 0;
};

// What selection supplies to a construction read at a class: its parts' circuits, made where they are first read, and
// the facts of the class those readers need. An answer that is none declines; failure() follows a diagnostic.
class ClassParts {
public:
  ClassParts() = default;
  ClassParts(const ClassParts &) = delete;
  ClassParts &operator=(const ClassParts &) = delete;
  virtual ~ClassParts() = default;
  // The subnormalization of the child's circuit, made once; a closed number where it reads no size.
  virtual mlir::FailureOr<math::XId> subnormalization(const ChildCircuit &child) = 0;
  // A selected circuit's rows and columns in whole units of the class's data register; none for a composition.
  virtual std::optional<UnitCounts> units(const ChildCircuit &child) = 0;
  // The width of one unit, and of the class's input (columns) or output (rows) register.
  virtual mlir::FailureOr<math::XId> unitWidth() = 0;
  virtual mlir::FailureOr<math::XId> registerWidth(marble::declaration::Side side) = 0;
  // The values of the class's block register (its levels); none where they read a parameter.
  virtual std::optional<unsigned> blockValues() = 0;
  // Whether the block register is the lowest qubits of the class's register (else the highest).
  virtual bool blockRegisterIsLowest() { return false; }
  // The certified Schur test of distinct entries (rows[k], columns[k]) with closed weights[k] > 0 below `levels`.
  virtual mlir::FailureOr<std::optional<select::Schur>> schurTest(unsigned levels, const std::vector<unsigned> &rows,
                                                                  const std::vector<unsigned> &columns,
                                                                  const std::vector<math::XId> &weights) = 0;
};

// Qubits of a class's register: an exact span of its input (columns) or output (rows).
struct RegisterSpan {
  marble::declaration::Side side = marble::declaration::Side::columns;
  math::XId start;
  math::XId width;
};

class ClassMatch {
public:
  static inline thread_local ClassMatch *active = nullptr;

  ClassMatch(RegisterMatch &exact, ClassParts &parts) : exact_(exact), parts_(parts) {}

  // Binds the placeholders of `pattern`, in the order they first stand in it, to each summand's values; false where
  // their number or sorts differ.
  bool bind(marble::declaration::Matrix pattern, const std::vector<std::vector<ClassValue>> &summands);
  [[nodiscard]] std::size_t summandCount() const { return bound_.size(); }
  [[nodiscard]] std::optional<NodeId> value(std::size_t summand, NodeId placeholder) const;
  [[nodiscard]] const std::vector<NodeId> *values(std::size_t summand, NodeId placeholder) const;

  // Found values as arena leaves.
  marble::declaration::Matrix matrix(ChildCircuit child);
  marble::declaration::Formula formula(math::XId value, std::vector<math::ExprId> factors = {});
  marble::declaration::Qubits qubits(std::vector<RegisterSpan> spans);

  // Read back: the child a Matrix term stands for (a found leaf, a found formula times one, a Kronecker product of
  // them), the exact value of a Formula, the spans of a found Qubits leaf or of `column.qubits()` / `row.qubits()`
  // (the class's whole input / output register).
  [[nodiscard]] std::optional<ChildCircuit> child(NodeId matrix) const;
  [[nodiscard]] std::optional<math::XId> number(marble::declaration::Formula value) const {
    return exact_.exact_value(value);
  }
  [[nodiscard]] std::optional<std::vector<RegisterSpan>> spans(NodeId qubits) const;
  // A number of qubits a term states: a list's width, sums and differences of such, or an exact number.
  [[nodiscard]] std::optional<math::XId> amount(NodeId count) const;
  // The closed factors a found formula was matched as (none: 1 as written); null for another formula.
  [[nodiscard]] const std::vector<math::ExprId> *writtenFactors(NodeId formula) const;

  [[nodiscard]] RegisterMatch &exact() const { return exact_; }
  [[nodiscard]] ClassParts &parts() const { return parts_; }

private:
  RegisterMatch &exact_;
  ClassParts &parts_;
  struct Bound {
    llvm::DenseMap<std::size_t, NodeId> one;
    llvm::DenseMap<std::size_t, std::vector<NodeId>> runs;
  };
  std::vector<Bound> bound_;
  llvm::DenseMap<std::size_t, ChildCircuit> matrices_;
  llvm::DenseMap<std::size_t, std::vector<math::ExprId>> factors_;
  llvm::DenseMap<std::size_t, std::vector<RegisterSpan>> qubits_;
};

} // namespace marble::construct::declaration
