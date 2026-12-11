#pragma once

// The circuit passes track each qubit's value as an affine form over GF(2) in symbols, a symbol being a qubit's value
// where it was first seen or allocated, or a value a gate wrote that is no such form. X adds 1, a CNOT (one control,
// of either value) adds its control's form, a SWAP exchanges two forms, a diagonal gate changes none; any other write
// is a new symbol. Equal forms are equal values on every input, so what a pass knew of a qubit holds again once CNOTs
// restore it, as when an adder writes a register's bits and then restores them.

#include <cstdint>
#include <vector>

#include "llvm/ADT/DenseMap.h"

#include "PassGates.h"

namespace marble::circuit::passes {

// An affine form over GF(2): its constant term and its symbols, sorted. Equal forms are equal values.
struct Form {
  bool one = false;
  std::vector<std::uint64_t> symbols;
  friend bool operator==(const Form &, const Form &) = default;
};

// Each qubit's form, as the gates read in order leave it. A gate costs the size of its forms, and a form holds only
// the symbols XOR-ed into it: CNOT networks on a few qubits keep forms small (a multiplexed rotation's Gray-code
// CNOTs: at most its number of controls), and only a chain of nonlinear writes, each XOR-ed on, grows one.
class Values {
public:
  // q's current value; q must have been seen (see()).
  [[nodiscard]] const Form &form(const Qubit &q) const;
  // g's qubits tracked from here, each unseen one a new symbol.
  void see(const Gate &g);
  // g's targets' values after it.
  void apply(const Gate &g);
  // q allocated or freed: a new symbol.
  void renew(const Qubit &q);

private:
  Form fresh();

  llvm::DenseMap<QubitKey, Form> forms_;
  std::uint64_t symbols_ = 0;
};

} // namespace marble::circuit::passes
