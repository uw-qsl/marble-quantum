// Naming the registers of a circuit's OpenQASM file (QasmNames.h).

#include "QasmNames.h"

#include <algorithm>
#include <format>
#include <set>
#include <unordered_set>

#include "marble/Circuit/Count.h"

namespace marble::circuit::qasm {
namespace {

constexpr std::string_view kDataName = "data";
constexpr std::string_view kAncilla = "a";
constexpr std::string_view kTemporary = "tmp"; // `t` is a gate's name

} // namespace

// All temporary qubits share one register, `tmp`. A freed qubit (a temporary's, or a ladder's once its gate has run)
// serves any later temporary of any width, the least first, so tmp is as wide as the most temporaries live at once,
// Count's peak, and the file declares exactly the qubits the count reports.
Names nameRegisters(CircuitOp circuit) {
  Names out;
  std::set<std::size_t> free;
  std::size_t temporaries = 0;
  llvm::DenseMap<mlir::Value, std::vector<std::size_t>> held; // a temporary register's qubits in tmp
  const auto take = [&] {
    if (free.empty()) {
      free.insert(temporaries++);
    }
    return free.extract(free.begin()).value();
  };
  const auto declare = [&](mlir::Value reg, std::string name) {
    const unsigned width = mlir::cast<RegisterType>(reg.getType()).getWidth();
    for (unsigned k = 0; k < width; ++k) {
      out.of[reg].push_back(std::format("{}[{}]", name, k));
    }
    out.declared.emplace_back(std::move(name), width);
  };
  std::size_t ancillas = 0;
  mlir::Operation *output = nullptr;
  for (mlir::Operation &op : circuit.getBody().front()) {
    if (auto in = mlir::dyn_cast<InputOp>(op)) {
      declare(in.getReg(), std::string(kDataName));
      out.input = out.of[in.getReg()];
    } else if (auto alloc = mlir::dyn_cast<AllocOp>(op); alloc && !alloc.getTemporary()) {
      declare(alloc.getReg(), std::format("{}{}", kAncilla, ancillas++));
    } else if (alloc) {
      for (unsigned k = 0; k < mlir::cast<RegisterType>(alloc.getReg().getType()).getWidth(); ++k) {
        held[alloc.getReg()].push_back(take());
        out.of[alloc.getReg()].push_back(std::format("{}[{}]", kTemporary, held[alloc.getReg()].back()));
      }
    } else if (auto freed = mlir::dyn_cast<FreeOp>(op)) { // only temporaries are freed (the circuit's verifier)
      const std::vector<std::size_t> &places = held[freed.getReg()];
      free.insert(places.begin(), places.end());
    } else if (mlir::isa<UnandOp>(op)) {
      out.measures = true;
    } else if (mlir::isa<OutputOp>(op)) {
      output = &op;
    } else if (const std::size_t extra = impliedTemporaries(&op); extra > 0) {
      out.measures = true; // the ladder's uncomputes
      std::vector<std::size_t> places(extra);
      std::ranges::generate(places, take);
      free.insert(places.begin(), places.end()); // free again once the gate has run
      std::vector<std::string> &taken = out.ladders[&op];
      for (const std::size_t at : places) {
        taken.push_back(std::format("{}[{}]", kTemporary, at));
      }
    }
  }
  if (temporaries > 0) {
    out.declared.emplace_back(std::string(kTemporary), temporaries);
  }
  OutputOp outputOp = mlir::cast<OutputOp>(output);
  for (unsigned k = 0; k < outputOp.getRegs().size(); ++k) {
    out.output.push_back(out.of[outputOp.getRegs()[k]][outputOp.getBits()[k]]);
  }
  // every qubit still held: the data input's and the ancillas' (every temporary is freed: the circuit's verifier)
  const std::unordered_set<std::string> outputs(out.output.begin(), out.output.end());
  for (const auto &[name, width] : out.declared) {
    for (unsigned k = 0; name != kTemporary && k < width; ++k) {
      if (std::string qubit = std::format("{}[{}]", name, k); !outputs.contains(qubit)) {
        out.postselected.push_back(std::move(qubit));
      }
    }
  }
  return out;
}

} // namespace marble::circuit::qasm
