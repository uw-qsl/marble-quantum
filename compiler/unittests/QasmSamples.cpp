// marble_qasm_samples OUT COUNT SEED (test-only; tests/test_qasm.py runs it): COUNT random small circuits written with
// CircuitBuilder, each with its OpenQASM 3 text (cK.qasm) and the block the C++ simulator computes (cK.block: rows,
// columns, then one line `re im` per entry, row-major), so that a second simulator, of the emitted text alone, can be
// held to the first. The circuits have the shapes lowering writes: gates under controls of either value, angles of
// every kind (a long one among them, which becomes a const, and a complex value's modulus and argument), swaps, global
// phases, ANDs with gates under them, and an output of qubits from several registers.

#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <random>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"

#include "marble/Circuit/Builder.h"
#include "marble/Circuit/Qasm.h"
#include "marble/Circuit/Simulate.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"

namespace marble::circuit {
namespace {

constexpr unsigned kMaxData = 3;     // qubits of the data input: 1 to this
constexpr unsigned kMaxAncillas = 2; // registers allocated besides it
constexpr unsigned kMaxWidth = 2;    // qubits of an ancilla register
constexpr unsigned kMinSteps = 6;    // steps of a circuit: this to kMaxSteps
constexpr unsigned kMaxSteps = 14;
constexpr unsigned kMaxControls = 2; // controls of one gate besides the AND's under it

class Sample {
public:
  Sample(mlir::MLIRContext &context, mlir::ModuleOp module, unsigned seed)
      : context_(context), module_(module), rng_(seed) {}

  CircuitOp make(unsigned k) {
    mlir::OpBuilder builder(&context_);
    builder.setInsertionPointToEnd(module_.getBody());
    CircuitBuilder b(builder, mlir::UnknownLoc::get(&context_), "c" + std::to_string(k));
    std::vector<Qubit> qubits;
    const mlir::Value data = b.input(1 + below(kMaxData));
    qubits = CircuitBuilder::qubits(data);
    std::vector<mlir::Value> ancillas;
    for (unsigned a = below(kMaxAncillas + 1); a > 0; --a) {
      ancillas.push_back(b.alloc(1 + below(kMaxWidth)));
      for (const Qubit &q : CircuitBuilder::qubits(ancillas.back())) {
        qubits.push_back(q);
      }
    }
    for (unsigned steps = kMinSteps + below(kMaxSteps - kMinSteps + 1); steps > 0; --steps) {
      step(b, qubits);
    }
    std::shuffle(qubits.begin(), qubits.end(), rng_);
    qubits.resize(1 + below(std::min<std::size_t>(qubits.size(), kMaxData + 1)));
    b.output(qubits);
    for (const mlir::Value a : ancillas) {
      b.postselect(a);
    }
    return b.circuit();
  }

private:
  unsigned below(unsigned n) { return std::uniform_int_distribution<unsigned>(0, n - 1)(rng_); }
  math::ExactExprs &exact() { return MarbleDialect::of(&context_).exact(); }
  math::XId rational(std::int64_t p, std::int64_t q) {
    return exact().number(*math::Rational::fraction(math::Integer(p), math::Integer(q)));
  }
  math::XId angle() {
    switch (below(6)) {
    case 0:
      return exact().mul(rational(1, 1 + static_cast<std::int64_t>(below(8))), exact().pi());
    case 1:
      return exact().mul(rational(2, 1), exact().acos(exact().sqrt(rational(1 + below(3), 4 + below(4)))));
    case 2:
      return exact().mul(rational(-3, 8), exact().pi());
    case 3: { // longer than any angle is allowed to stay in place
      math::XId sum = exact().mul(rational(2, 1), exact().acos(exact().sqrt(rational(5, 7))));
      for (const std::int64_t d : {11, 13, 17, 19}) {
        sum = exact().add(sum, exact().mul(rational(2, 1), exact().acos(exact().sqrt(rational(3, d)))));
      }
      return sum;
    }
    case 4: { // a loader's angles of a complex value z = (1 + k) + e^(2πir), 2·arccos(|z| / 4) and
              // arg z, written by z's parts
      const math::XId z = exact().add(
          rational(1 + below(3), 1),
          exact().root(*math::Rational::fraction(math::Integer(1 + below(4)), math::Integer(5 + below(4)))));
      return below(2) == 0 ? exact().mul(rational(2, 1), exact().acos(exact().quotient(exact().abs(z), rational(4, 1))))
                           : exact().arg(z);
    }
    default:
      return exact().mul(rational(1, 1), exact().pi());
    }
  }
  // k distinct qubits of `from` other than those in `avoid`, as controls of random value.
  std::vector<Control> controlsFrom(std::vector<Qubit> from, const std::vector<Qubit> &avoid, unsigned k) {
    std::erase_if(from, [&](const Qubit &q) { return std::ranges::find(avoid, q) != avoid.end(); });
    std::shuffle(from.begin(), from.end(), rng_);
    std::vector<Control> out;
    for (unsigned i = 0; i < k && i < from.size(); ++i) {
      out.push_back(Control{.qubit = from[i], .value = below(2) == 0});
    }
    return out;
  }
  Qubit pick(const std::vector<Qubit> &from, const std::vector<Qubit> &avoid) {
    std::vector<Qubit> rest = from;
    std::erase_if(rest, [&](const Qubit &q) { return std::ranges::find(avoid, q) != avoid.end(); });
    return rest[below(static_cast<unsigned>(rest.size()))];
  }

  // One gate on a qubit not among `held`, under controls not among them either.
  void gate(CircuitBuilder &b, const std::vector<Qubit> &qubits, const std::vector<Qubit> &held) {
    const Qubit t = pick(qubits, held);
    std::vector<Qubit> avoid = held;
    avoid.push_back(t);
    const std::vector<Control> own = controlsFrom(qubits, avoid, below(kMaxControls + 1));
    switch (below(13)) {
    case 0:
      b.x(t, own);
      break;
    case 1:
      b.z(t, own);
      break;
    case 2:
      b.h(t, own);
      break;
    case 3:
      b.s(t, own);
      break;
    case 4:
      b.sdg(t, own);
      break;
    case 5:
      b.ry(t, angle(), own);
      break;
    case 6:
      b.rz(t, angle(), own);
      break;
    case 7:
      b.phase(t, angle(), own);
      break;
    case 8:
      b.gphase(angle(), own);
      break;
    case 9:
    case 10: {
      if (qubits.size() - held.size() < 2 + own.size()) {
        b.x(t, own);
        break;
      }
      std::vector<Qubit> pair = {t};
      for (const Control &c : own) {
        pair.push_back(c.qubit);
      }
      b.swap(t,
             pick(qubits,
                  [&] {
                    auto v = held;
                    v.insert(v.end(), pair.begin(), pair.end());
                    return v;
                  }()),
             own);
      break;
    }
    default:
      b.h(t, own);
      break;
    }
  }

  void step(CircuitBuilder &b, const std::vector<Qubit> &qubits) {
    if (below(4) != 0 || qubits.size() < 3) {
      gate(b, qubits, {});
      return;
    }
    // an AND of two qubits into a temporary, a gate or two on the others under it, and its uncompute
    const std::vector<Control> pair = controlsFrom(qubits, {}, 2);
    const mlir::Value reg = b.temporary(1);
    const Qubit target{.reg = reg, .bit = 0};
    b.andGate(target, pair[0], pair[1]);
    for (unsigned k = 1 + below(2); k > 0; --k) {
      const CircuitBuilder::Controlled branch(b, {Control{.qubit = target, .value = below(2) == 0}});
      gate(b, qubits, {pair[0].qubit, pair[1].qubit});
    }
    b.unand(target, pair[0], pair[1]);
    b.free(reg);
  }

  mlir::MLIRContext &context_;
  mlir::ModuleOp module_;
  std::mt19937 rng_;
};

} // namespace
} // namespace marble::circuit

int main(int argc, const char *const *argv) {
  using namespace marble;
  if (argc != 4) {
    std::println(stderr, "usage: marble_qasm_samples OUT COUNT SEED");
    return 2;
  }
  mlir::DialectRegistry registry;
  registerCircuitDialect(registry);
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadDialect<circuit::CircuitDialect, MarbleDialect>();
  const mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));
  const std::filesystem::path out = argv[1];
  std::filesystem::create_directories(out);
  circuit::Sample sample(context, *module, static_cast<unsigned>(std::stoul(argv[3])));
  for (unsigned k = 0; k < std::stoul(argv[2]); ++k) {
    const circuit::CircuitOp circuit = sample.make(k);
    const auto qasm = circuit::emitQasm(circuit);
    const auto block = circuit::simulate(circuit);
    if (!qasm || !block) {
      std::println(stderr, "circuit {}: {}", k, !qasm ? qasm.error() : block.error());
      return 1;
    }
    std::ofstream(out / ("c" + std::to_string(k) + ".qasm")) << qasm->text;
    std::ofstream file(out / ("c" + std::to_string(k) + ".block"));
    file << block->rows << ' ' << block->cols << '\n';
    for (const auto &entry : block->entries) {
      file << std::format("{:.17g} {:.17g}\n", entry.real(), entry.imag());
    }
  }
  return 0;
}
