#pragma once

#include "Construct/CircuitPlacement.h"

namespace marble::construct::declaration {

using marble::declaration::detail::Operation;
using marble::declaration::detail::Sort;
using Term = marble::declaration::detail::NodeId;
using Reading = normalize::declaration::DeclarationReading;

class Circuit::Interpreter {
public:
  Interpreter(Circuit &placement, Reading &reading) : placement_(placement), reading_(reading) {}

  SequenceView read(Term circuit);

private:
  // A register slice keeps its exact width until the writer has a target.
  struct RegisterSlice {
    unsigned reg;
    math::XId start;
    math::XId width;
    std::optional<llvm::SmallVector<std::uint64_t>> selected;
  };

  using Operand = std::variant<math::XId, RegisterSlice>;
  [[nodiscard]] Operand readOperand(Term term);
  [[nodiscard]] RegisterSlice qubits(Term term);
  struct Threshold {
    Term bound;
    bool prefix;
    bool afterEndpoint;
  };
  [[nodiscard]] std::optional<Threshold> threshold(Term selection) const;
  [[nodiscard]] RegisterSlice clip(RegisterSlice slice, const Threshold &threshold, math::XId bound);
  [[nodiscard]] RegisterSlice filter(Term selection, RegisterSlice slice);
  [[nodiscard]] RegisterSlice slice(Term selection, RegisterSlice base, math::XId index);
  [[nodiscard]] Qubit qubit(Term term);
  [[nodiscard]] math::XId scalar(Term term);
  [[nodiscard]] Qubit wire(const RegisterSlice &slice, math::XId bit);
  [[nodiscard]] std::optional<QubitEquals> wireTest(Term term);
  void amplitude(Term term, std::source_location source);
  void emitList(const RegisterSlice &primary, std::optional<RegisterSlice> secondary, Gate gate, bool parity);
  [[nodiscard]] std::optional<std::uint64_t> natural(math::XId value) const;
  [[nodiscard]] std::optional<Axis> coordinate(Term term) const;

  bool addControl(QubitEquals control);
  void restoreControls(std::size_t count);
  void addControlSlice(ControlSlice slice);

  Circuit &placement_;
  Reading &reading_;
  llvm::DenseMap<std::size_t, unsigned> registersInScope_;
  llvm::DenseMap<std::size_t, std::size_t> activeRepeats_;
  std::size_t nextScope_ = 0;
  std::size_t scope_ = 0;
  using WireKey = decltype(wireKey(std::declval<QubitEquals>()));
  llvm::DenseMap<WireKey, int> activeControls_;
  llvm::DenseMap<std::tuple<std::size_t, WireKey, int>, std::size_t> bitScopes_;
  llvm::DenseMap<std::tuple<std::size_t, unsigned, unsigned, unsigned>, std::size_t> sliceScopes_;
  struct Interpreted {
    SequenceView view;
    bool changedInput;
  };
  llvm::DenseMap<std::pair<std::size_t, std::size_t>, std::array<std::optional<Interpreted>, 2>> interpreted_;
};

} // namespace marble::construct::declaration
