// Circuits written (Builder.h), counted (Count.h) and simulated (Simulate.h): blocks of small circuits against their
// matrices, controlled forms, the AND under controls in force, the counting rows, and the simulator's checks
// of a circuit's own contracts.

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <numbers>
#include <random>
#include <ranges>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/Compiler.h"

#include "marble/Circuit/Builder.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Simulate.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"

#if LLVM_ADDRESS_SANITIZER_BUILD
#include <sanitizer/asan_interface.h> // __asan_default_options
#endif

namespace marble::circuit {
namespace {

class CircuitTest : public ::testing::Test {
protected:
  CircuitTest() : context_(registry()), module_(mlir::ModuleOp::create(mlir::UnknownLoc::get(&context_))) {
    context_.loadDialect<CircuitDialect, MarbleDialect>();
  }
  static mlir::DialectRegistry registry() {
    mlir::DialectRegistry out;
    registerCircuitDialect(out);
    return out;
  }
  CircuitBuilder make(llvm::StringRef name) {
    builder_ = std::make_unique<mlir::OpBuilder>(&context_);
    builder_->setInsertionPointToEnd(module_->getBody());
    return CircuitBuilder(*builder_, mlir::UnknownLoc::get(&context_), name);
  }
  math::ExactExprs &exact() { return MarbleDialect::of(&context_).exact(); }
  math::XId pi_times(std::int64_t p, std::int64_t q) {
    return exact().mul(exact().number(*math::Rational::fraction(math::Integer(p), math::Integer(q))), exact().pi());
  }
  static void expectBlock(const Block &block, const std::vector<std::vector<std::complex<double>>> &want) {
    ASSERT_EQ(block.rows, want.size());
    for (std::uint64_t r = 0; r < block.rows; ++r) {
      ASSERT_EQ(block.cols, want[r].size());
      for (std::uint64_t c = 0; c < block.cols; ++c) {
        EXPECT_NEAR(std::abs(block.at(r, c) - want[r][c]), 0.0, 1e-12) << r << ", " << c;
      }
    }
  }

  mlir::MLIRContext context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  std::unique_ptr<mlir::OpBuilder> builder_;
};

TEST_F(CircuitTest, AHadamardIsItsMatrix) {
  CircuitBuilder b = make("h");
  const mlir::Value x = b.input(1);
  b.h({.reg = x, .bit = 0});
  b.output(x);
  const double h = 1 / std::numbers::sqrt2;
  expectBlock(*simulate(b.circuit()), {{h, h}, {h, -h}});
  EXPECT_EQ(count(b.circuit()), (Counts{.cliffords = 1, .gates = 1, .qubits = 1, .depth = 1}));
}

TEST_F(CircuitTest, AdjacentInversesCancelWithTheirControls) {
  CircuitBuilder b = make("inverse_pairs");
  const auto qubits = CircuitBuilder::qubits(b.input(2));
  const Control on{.qubit = qubits[1], .value = true};
  const Control off{.qubit = qubits[1], .value = false};
  b.h(qubits[0]);
  b.x(qubits[0], {on});
  b.s(qubits[0], {on});
  b.sdg(qubits[0], {on});
  b.x(qubits[0], {on});
  b.h(qubits[0]);
  b.ry(qubits[0], pi_times(1, 3), {off});
  b.ry(qubits[0], pi_times(-1, 3), {off});
  b.z(qubits[0], {off});
  b.z(qubits[0], {on});
  b.output(qubits);
  EXPECT_EQ(count(b.circuit()).gates, 2U);
  expectBlock(*simulate(b.circuit()), {{1, 0, 0, 0}, {0, -1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, -1}});
}

// A gate cancels or merges with the gate before it, and once a pair is gone that is the gate before the pair: the
// builder must reach it, never the pair. Random words over every gate that cancels or merges (X, Z, H, SWAP, S and S†,
// rotations at ±π/3, Ry(2π) whose square is the identity, phases and global phases at ±π/4 and π, which merge), each
// letter alone or under a control, written both ways the builder runs: erasing a pair at once, and keeping the pairs
// for the count and discarding them after. A word followed by its inverse leaves no gate; a word alone leaves the same
// gates both ways, with the matrix of the word as written.
TEST_F(CircuitTest, EveryCancellingGateReachesTheGateBeforeAnErasedPair) {
  struct Letter {
    std::size_t kind;
    bool inverse;
    bool controlled;
  };
  using Write = std::function<void(CircuitBuilder &, mlir::Value, bool, llvm::ArrayRef<Control>)>;
  const auto at = [](mlir::Value r, unsigned bit) { return Qubit{.reg = r, .bit = bit}; };
  const auto turn = [&](bool inverse, std::int64_t p, std::int64_t q) { return pi_times(inverse ? -p : p, q); };
  const std::vector<Write> writers{
      [&](CircuitBuilder &b, mlir::Value r, bool, llvm::ArrayRef<Control> c) { b.x(at(r, 0), c); },
      [&](CircuitBuilder &b, mlir::Value r, bool, llvm::ArrayRef<Control> c) { b.z(at(r, 0), c); },
      [&](CircuitBuilder &b, mlir::Value r, bool, llvm::ArrayRef<Control> c) { b.h(at(r, 0), c); },
      [&](CircuitBuilder &b, mlir::Value r, bool inverse, llvm::ArrayRef<Control> c) {
        b.swap(at(r, inverse ? 2 : 0), at(r, inverse ? 0 : 2), c);
      },
      [&](CircuitBuilder &b, mlir::Value r, bool inverse, llvm::ArrayRef<Control> c) {
        inverse ? b.sdg(at(r, 0), c) : b.s(at(r, 0), c);
      },
      [&](CircuitBuilder &b, mlir::Value r, bool inverse, llvm::ArrayRef<Control> c) {
        b.ry(at(r, 0), turn(inverse, 1, 3), c);
      },
      [&](CircuitBuilder &b, mlir::Value r, bool inverse, llvm::ArrayRef<Control> c) {
        b.rz(at(r, 0), turn(inverse, 1, 3), c);
      },
      [&](CircuitBuilder &b, mlir::Value r, bool, llvm::ArrayRef<Control> c) { b.ry(at(r, 0), pi_times(2, 1), c); },
      [&](CircuitBuilder &b, mlir::Value r, bool inverse, llvm::ArrayRef<Control> c) {
        b.phase(at(r, 0), turn(inverse, 1, 4), c);
      },
      [&](CircuitBuilder &b, mlir::Value r, bool, llvm::ArrayRef<Control> c) { b.phase(at(r, 0), pi_times(1, 1), c); },
      [&](CircuitBuilder &b, mlir::Value, bool inverse, llvm::ArrayRef<Control> c) {
        b.gphase(turn(inverse, 1, 4), c);
      },
  };
  const auto blockOf = [](CircuitOp circuit) {
    std::expected<Block, std::string> block = simulate(circuit);
    EXPECT_TRUE(block.has_value()) << (block.has_value() ? "" : block.error());
    return block.value_or(Block{});
  };
  // The letters written on a fresh circuit, the pairs retained or not; `asWritten` receives the block before the
  // retained pairs are discarded, the word as written.
  const auto write = [&](const std::vector<Letter> &word, bool retain, Block *asWritten) {
    CircuitBuilder b = make(retain ? "retained" : "erased");
    if (retain) {
      b.retainInversePairsForCount();
    }
    const mlir::Value r = b.input(3);
    const Control on{.qubit = at(r, 1), .value = true};
    for (const Letter &letter : word) {
      writers[letter.kind](b, r, letter.inverse, letter.controlled ? llvm::ArrayRef(on) : llvm::ArrayRef<Control>());
    }
    b.output(r);
    if (asWritten != nullptr) {
      *asWritten = blockOf(b.circuit());
    }
    if (retain) {
      b.discardInversePairs();
    }
    return b.circuit();
  };
  const auto expectSameBlock = [](const Block &a, const Block &b) {
    ASSERT_EQ(a.rows, b.rows);
    ASSERT_EQ(a.entries.size(), b.entries.size());
    for (std::size_t k = 0; k < a.entries.size(); ++k) {
      EXPECT_NEAR(std::abs(a.entries[k] - b.entries[k]), 0.0, 1e-12) << k;
    }
  };
  std::mt19937 draw(12345); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int trial = 0; trial < 300; ++trial) {
    std::vector<Letter> word(1 + (draw() % 6));
    std::string spelled;
    for (Letter &letter : word) {
      letter = {.kind = draw() % writers.size(), .inverse = draw() % 2 == 1, .controlled = draw() % 2 == 1};
      spelled += std::to_string(letter.kind) + (letter.inverse ? "'" : "") + (letter.controlled ? "c " : " ");
    }
    SCOPED_TRACE(spelled);
    Block written;
    const CircuitOp erased = write(word, false, nullptr);
    const CircuitOp retained = write(word, true, &written);
    EXPECT_EQ(count(erased).gates, count(retained).gates);
    expectSameBlock(blockOf(erased), written);
    expectSameBlock(blockOf(retained), written);
    std::vector<Letter> thereAndBack = word;
    for (const Letter &letter : std::views::reverse(word)) {
      thereAndBack.push_back({.kind = letter.kind, .inverse = !letter.inverse, .controlled = letter.controlled});
    }
    EXPECT_EQ(count(write(thereAndBack, false, nullptr)).gates, 0U);
    EXPECT_EQ(count(write(thereAndBack, true, nullptr)).gates, 0U);
  }
}

// Our attributes and MLIR's share one storage pool, and the toolchain's MLIR is built without AddressSanitizer. When
// one of ours opens a block of that pool, an address-sanitized build marks the block unreadable but for its own piece,
// and MLIR's code, which marks nothing, stores its next attributes there: reading them misuses no memory. The build's
// own sanitizer options (math/lib/SanitizerDefaults.cpp) keep it from being reported, however the binary is run.
TEST_F(CircuitTest, AttributesMlirStoresBesideOursReadCleanly) {
#if LLVM_ADDRESS_SANITIZER_BUILD
  const std::string defaults = __asan_default_options();
  EXPECT_NE(defaults.find("allow_user_poisoning=0"), std::string::npos) << defaults;
  EXPECT_NE(defaults.find("detect_stack_use_after_return=1"), std::string::npos) << defaults;
#endif
  math::ExactExprs &x = exact();
  std::int64_t read = 0;
  std::int64_t want = 0;
  for (std::int64_t k = 0; k < 4096; ++k) {
    static_cast<void>(AngleAttr::get(&context_, x.number(math::Rational(math::Integer(k))))); // ours, a new one
    const auto pair = mlir::DenseI64ArrayAttr::get(&context_, {k, k + 1});                    // MLIR's, a new one
    read += pair[0] + pair[1];
    want += (2 * k) + 1;
  }
  EXPECT_EQ(read, want);
}

// The simulation reads an angle as the file writes it, and refuses one the file cannot write, as compile does: never
// an enclosure's midpoint (1/(e^(10^−400) − 1) has no decided turn; an arg ball across the cut had the midpoint 0)
TEST_F(CircuitTest, TheSimulatorRefusesAnAngleTheFileCannotWrite) {
  math::ExactExprs &x = exact();
  const math::XId tiny =
      x.quotient(x.number(math::Rational(1)), x.pow(x.number(math::Rational(10)), x.number(math::Rational(400))));
  const math::XId undecided = x.quotient(x.number(math::Rational(1)), x.sub(x.exp(tiny), x.number(math::Rational(1))));
  for (const bool phase : {false, true}) {
    CircuitBuilder b = make(phase ? "no_turn_phase" : "no_turn");
    const mlir::Value r = b.input(1);
    if (phase) {
      b.gphase(undecided);
    } else {
      b.ry({.reg = r, .bit = 0}, undecided);
    }
    b.output(r);
    const std::expected<Block, std::string> block = simulate(b.circuit());
    ASSERT_FALSE(block.has_value());
    EXPECT_NE(block.error().find("not decided"), std::string::npos) << block.error();
  }
  // a rotation by −π/2 (written π/2 between two Paulis) and a phase of 3π/2 (written reduced): their own matrices
  CircuitBuilder b = make("signs");
  const mlir::Value r = b.input(1);
  b.ry({.reg = r, .bit = 0}, pi_times(-1, 2));
  b.gphase(pi_times(3, 2));
  b.output(r);
  const double h = 1 / std::numbers::sqrt2;
  const std::complex<double> minus_i(0, -1);
  expectBlock(*simulate(b.circuit()), {{minus_i * h, minus_i * h}, {-minus_i * h, minus_i * h}});
}

// A register of 40 qubits: its block, 2^80 entries, is refused, and its columns are each column's
// nonzeros, in row order, read off the sparse state.
TEST_F(CircuitTest, AWideRegisterBySparseColumns) {
  CircuitBuilder b = make("wide");
  const mlir::Value x = b.input(40);
  b.h({.reg = x, .bit = 0});
  b.x({.reg = x, .bit = 39});
  b.output(x);
  const std::expected<Block, std::string> whole = simulate(b.circuit());
  ASSERT_FALSE(whole.has_value());
  EXPECT_NE(whole.error().find("simulate it by columns"), std::string::npos) << whole.error();
  const math::Integer top = math::power2(39);
  const std::expected<Columns, std::string> run =
      simulateColumns(b.circuit(), {math::Integer(0), math::Integer(1), top + math::Integer(1)});
  ASSERT_TRUE(run.has_value()) << run.error();
  EXPECT_EQ(run->rowWidth, 40U);
  ASSERT_EQ(run->nonzeros.size(), 3U);
  const double h = 1 / std::numbers::sqrt2;
  const auto expectColumn = [&](std::size_t k, const math::Integer &first, double second) {
    ASSERT_EQ(run->nonzeros[k].size(), 2U) << k;
    EXPECT_EQ(run->nonzeros[k][0].first, first) << k; // row order
    EXPECT_EQ(run->nonzeros[k][1].first, first + math::Integer(1)) << k;
    EXPECT_NEAR(std::abs(run->nonzeros[k][0].second - h), 0.0, 1e-12) << k;
    EXPECT_NEAR(std::abs(run->nonzeros[k][1].second - second), 0.0, 1e-12) << k;
  };
  expectColumn(0, top, h);               // |0⟩ → H on bit 0, X on bit 39
  expectColumn(1, top, -h);              // |1⟩
  expectColumn(2, math::Integer(0), -h); // |2^39 + 1⟩: bit 39 back to 0
  EXPECT_LE(run->writes, 3U * 2U * 2U);  // each gate writes the column's at most two states: no row enumerated
}

// The simulator's refusal names the limit it enforces: a register as wide as the number in its message simulates, and
// one qubit wider is refused.
TEST_F(CircuitTest, TheSimulatorsRefusalNamesTheLimitItEnforces) {
  const auto run = [&](unsigned width) {
    CircuitBuilder b = make("width" + std::to_string(width));
    const mlir::Value x = b.input(width);
    b.x({.reg = x, .bit = 0});
    b.output(x);
    return simulateColumns(b.circuit(), {math::Integer(0)});
  };
  const std::expected<Columns, std::string> refused = run(4096);
  ASSERT_FALSE(refused.has_value());
  const std::size_t at = refused.error().find("more than ");
  ASSERT_NE(at, std::string::npos) << refused.error();
  const auto limit = static_cast<unsigned>(std::stoul(refused.error().substr(at + 10)));
  const std::expected<Columns, std::string> fits = run(limit);
  EXPECT_TRUE(fits.has_value()) << fits.error();
  EXPECT_FALSE(run(limit + 1).has_value());
}

// A register past 64 qubits (the stars at L = 8: 128 modes): its columns and rows are basis states of any width, its
// block refused whole; a column of bit 129 set and a Hadamard's pair
TEST_F(CircuitTest, ARegisterPast64QubitsByColumns) {
  CircuitBuilder b = make("wider");
  const mlir::Value x = b.input(130);
  b.h({.reg = x, .bit = 0});
  b.x({.reg = x, .bit = 129});
  b.output(x);
  EXPECT_FALSE(simulate(b.circuit()).has_value());
  const math::Integer top = math::power2(129);
  const math::Integer past = math::power2(128) + math::Integer(1);
  const std::expected<Columns, std::string> run = simulateColumns(b.circuit(), {past, top});
  ASSERT_TRUE(run.has_value()) << run.error();
  EXPECT_EQ(run->colWidth, 130U);
  ASSERT_EQ(run->nonzeros.size(), 2U);
  ASSERT_EQ(run->nonzeros[0].size(), 2U);
  EXPECT_EQ(run->nonzeros[0][0].first, top + math::power2(128)); // bit 129 set, bit 0 cleared and set
  EXPECT_EQ(run->nonzeros[0][1].first, top + past);
  EXPECT_EQ(run->nonzeros[1][0].first, math::Integer(0));
  EXPECT_EQ(run->nonzeros[1][1].first, math::Integer(1));
  EXPECT_FALSE(simulateColumns(b.circuit(), {math::power2(130)}).has_value()); // past the input's columns
}

// A state that spreads (H on each of k qubits holds 2^k basis states) ends the column with the support budget's error
// before the gates that follow are written; a budget that holds it, or none, runs it.
TEST_F(CircuitTest, AColumnPastTheSupportBudgetIsRefused) {
  CircuitBuilder b = make("spread");
  const mlir::Value x = b.input(10);
  for (unsigned k = 0; k < 10; ++k) {
    b.h({.reg = x, .bit = k});
  }
  b.output(x);
  const std::expected<Columns, std::string> refused = simulateColumns(b.circuit(), {math::Integer(0)}, 100);
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(refused.error().find("support budget"), std::string::npos) << refused.error();
  EXPECT_NE(refused.error().find("more than 100 basis states"), std::string::npos) << refused.error();
  const std::expected<Columns, std::string> held = simulateColumns(b.circuit(), {math::Integer(0)}, 1024);
  ASSERT_TRUE(held.has_value()) << held.error();
  EXPECT_EQ(held->nonzeros[0].size(), 1024U);
  const std::expected<Columns, std::string> free = simulateColumns(b.circuit(), {math::Integer(0)});
  ASSERT_TRUE(free.has_value());
  EXPECT_EQ(free->writes, held->writes);
}

TEST_F(CircuitTest, ABranchControlIsOnEveryGate) {
  CircuitBuilder b = make("controlled");
  const mlir::Value x = b.input(2); // bit 1 is the branch, bit 0 the data
  {
    const CircuitBuilder::Controlled branch(b, {Control{.qubit = {.reg = x, .bit = 1}, .value = true}});
    b.x({.reg = x, .bit = 0}); // a CNOT
    b.ry({.reg = x, .bit = 0}, pi_times(1, 2));
  }
  b.output(x);
  const Block block = *simulate(b.circuit());
  // Branch 0: the identity on the data; branch 1: Ry(π/2)·X.
  const double h = 1 / std::numbers::sqrt2;
  expectBlock(block, {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, -h, h}, {0, 0, h, h}});
  const Counts counts = count(b.circuit());
  EXPECT_EQ(counts.t, 2U); // a controlled Ry(π/2): two rotations at ±π/4
  EXPECT_EQ(counts.r, 0U);
}

TEST_F(CircuitTest, AnAndUnderControlsInForceIsAChain) {
  CircuitBuilder b = make("chain");
  const mlir::Value x = b.input(5); // the target's AND of all four: bits 0 to 3; bit 4 receives it
  const mlir::Value t = b.temporary(1);
  {
    const CircuitBuilder::Controlled branch(b, {Control{.qubit = {.reg = x, .bit = 2}, .value = true},
                                                Control{.qubit = {.reg = x, .bit = 3}, .value = false}});
    b.andGate({.reg = t, .bit = 0}, Control{.qubit = {.reg = x, .bit = 0}, .value = true},
              Control{.qubit = {.reg = x, .bit = 1}, .value = true});
    b.x({.reg = x, .bit = 4}, {Control{.qubit = {.reg = t, .bit = 0}, .value = true}});
    b.unand({.reg = t, .bit = 0}, Control{.qubit = {.reg = x, .bit = 0}, .value = true},
            Control{.qubit = {.reg = x, .bit = 1}, .value = true});
  }
  b.free(t);
  b.output(x);
  const Block block = *simulate(b.circuit());
  for (std::uint64_t c = 0; c < 32; ++c) {
    const bool all = (c & 1U) != 0 && (c & 2U) != 0 && (c & 4U) != 0 && (c & 8U) == 0;
    // The X on bit 4 is under the branch too: it fires where the AND, and the branch, hold.
    EXPECT_NEAR(std::abs(block.at(all ? c ^ 16U : c, c) - 1.0), 0.0, 1e-12) << c;
  }
  const Counts counts = count(b.circuit());
  // The chain: p, u and the target (one AND more for each control in force); then the X under the branch has three
  // controls, the two in force and t: two ANDs more.
  EXPECT_EQ(counts.ands, 3U + 2U);
}

TEST_F(CircuitTest, TheCountingRows) {
  CircuitBuilder b = make("rows");
  const mlir::Value x = b.input(3);
  const mlir::Value t = b.temporary(1);
  b.andGate({.reg = t, .bit = 0}, Control{.qubit = {.reg = x, .bit = 0}, .value = true},
            Control{.qubit = {.reg = x, .bit = 1}, .value = false});                  // 4 T
  b.h({.reg = x, .bit = 2}, {Control{.qubit = {.reg = t, .bit = 0}, .value = true}}); // a controlled H: 2 T
  b.phase({.reg = x, .bit = 2}, pi_times(1, 2),
          {Control{.qubit = {.reg = t, .bit = 0}, .value = true}}); // controlled S: three rotations at π/4, 3 T
  b.ry({.reg = x, .bit = 2},
       exact().acos(exact().number(*math::Rational::fraction(math::Integer(1), math::Integer(3)))),
       {Control{.qubit = {.reg = t, .bit = 0}, .value = true}}); // a controlled Ry at an angle no multiple of π/4: 2 R
  b.unand({.reg = t, .bit = 0}, Control{.qubit = {.reg = x, .bit = 0}, .value = true},
          Control{.qubit = {.reg = x, .bit = 1}, .value = false}); // 0 T
  b.free(t);
  b.ry({.reg = x, .bit = 0}, pi_times(1, 2)); // Clifford
  b.ry({.reg = x, .bit = 0}, pi_times(1, 4)); // 1 T
  b.x({.reg = x, .bit = 2},
      {Control{.qubit = {.reg = x, .bit = 0}, .value = true},
       Control{.qubit = {.reg = x, .bit = 1}, .value = true}}); // two controls: 1 AND, and its temporary
  b.output(x);
  const Counts counts = count(b.circuit());
  EXPECT_EQ(counts.t, 4U + 2U + 3U + 1U + 4U);
  EXPECT_EQ(counts.r, 2U);
  EXPECT_EQ(counts.cliffordRotations, 1U);
  EXPECT_EQ(counts.ands, 2U);
  EXPECT_EQ(counts.qubits, 3U + 1U); // the data, and one temporary at a time
  EXPECT_EQ(counts.undecided, 0U);
}

// Depth (Count.h): each operation one layer on the qubits it reads or writes, as early as they allow. Gates on separate
// qubits share a layer; a control is a qubit the gate reads; an uncontrolled global phase takes none.
TEST_F(CircuitTest, TheDepthIsTheLayers) {
  CircuitBuilder b = make("depth");
  const mlir::Value x = b.input(3);
  b.h({.reg = x, .bit = 0}); // layer 1
  b.h({.reg = x, .bit = 1}); // layer 1
  b.h({.reg = x, .bit = 2}); // layer 1
  EXPECT_EQ(count(b.circuit()).depth, 1U);
  b.x({.reg = x, .bit = 1}, {Control{.qubit = {.reg = x, .bit = 0}, .value = true}}); // reads 0 and 1: layer 2
  b.z({.reg = x, .bit = 2});                                                          // layer 2
  b.gphase(pi_times(1, 4));                                                           // none
  EXPECT_EQ(count(b.circuit()).depth, 2U);
  const mlir::Value t = b.temporary(1);
  b.andGate({.reg = t, .bit = 0}, Control{.qubit = {.reg = x, .bit = 1}, .value = true},
            Control{.qubit = {.reg = x, .bit = 2}, .value = true});                   // reads 1, 2, writes t: layer 3
  b.x({.reg = x, .bit = 0}, {Control{.qubit = {.reg = t, .bit = 0}, .value = true}}); // layer 4
  b.unand({.reg = t, .bit = 0}, Control{.qubit = {.reg = x, .bit = 1}, .value = true},
          Control{.qubit = {.reg = x, .bit = 2}, .value = true}); // after the gate on t: layer 5
  b.free(t);
  b.output(x);
  EXPECT_EQ(count(b.circuit()).depth, 5U);
}

TEST_F(CircuitTest, PostselectionReadsTheBlock) {
  // Rank one, J on Range 2: the column's uniform state unprepared and
  // postselected, the rows' prepared on a fresh register: J/2.
  CircuitBuilder b = make("rank_one");
  const mlir::Value col = b.input(1);
  const mlir::Value row = b.alloc(1);
  b.h({.reg = col, .bit = 0});
  b.h({.reg = row, .bit = 0});
  b.postselect(col);
  b.output(row);
  expectBlock(*simulate(b.circuit()), {{0.5, 0.5}, {0.5, 0.5}});
}

TEST_F(CircuitTest, TheSimulatorChecksTheContracts) {
  CircuitBuilder b = make("dirty");
  const mlir::Value x = b.input(1);
  const mlir::Value t = b.temporary(1);
  b.x({.reg = t, .bit = 0}, {Control{.qubit = {.reg = x, .bit = 0}, .value = true}}); // a temporary left holding x
  b.free(t);
  b.output(x);
  const auto out = simulate(b.circuit());
  ASSERT_FALSE(out.has_value());
  EXPECT_NE(out.error().find("not |0⟩ when it is freed"), std::string::npos);
}

// The simulator's work is the amplitudes its gates write (a sparse state): H on each of three qubits writes 1, 2 and 4
// for each of the 8 columns, 56. A branch holding 1 on a qubit outside the output that no later step changes is dropped
// (the final ⟨0| there discards it): after a flag set by H and left, the gates write 1 basis state, not 2, and the
// block is unchanged.
TEST_F(CircuitTest, TheSimulatorCountsItsWritesAndDropsDeadBranches) {
  CircuitBuilder b = make("h3");
  const mlir::Value x = b.input(3);
  for (unsigned bit = 0; bit < 3; ++bit) {
    b.h({.reg = x, .bit = bit});
  }
  b.output(x);
  const auto all = simulate(b.circuit());
  ASSERT_TRUE(all.has_value()) << all.error();
  EXPECT_EQ(all->writes, 56U);
  const auto one = simulate(b.circuit(), std::vector<std::uint64_t>{5});
  ASSERT_TRUE(one.has_value());
  EXPECT_EQ(one->writes, 7U); // one column

  CircuitBuilder f = make("flag");
  f.retainInversePairsForCount(); // exercise the simulator’s work on the raw sequence
  const mlir::Value y = f.input(1);
  const mlir::Value flag = f.alloc(1);
  f.h({.reg = flag, .bit = 0}); // its |1⟩ branch is dead from here: nothing changes the flag again
  for (int k = 0; k < 4; ++k) {
    f.x({.reg = y, .bit = 0});
  }
  f.postselect(flag);
  f.output(y);
  const auto flagged = simulate(f.circuit());
  ASSERT_TRUE(flagged.has_value()) << flagged.error();
  // each column: H writes 1; the four X's, one run: the one basis state read for where basis states differ, 1, the
  // four steps read once, 4, the one step they make walked for the one pattern, 1, and the basis state written, 1 (20
  // with the dead branch kept: its two basis states read and written)
  EXPECT_EQ(flagged->writes, 16U);
  const double h = 1 / std::numbers::sqrt2;
  expectBlock(*flagged, {{h, 0}, {0, h}});
}

// A loader's uniformly controlled rotation, as lowering writes it: a CNOT onto the target from one control, an Rz on
// the target, again and again, every gate of it acting on every basis state. Its frequent controls are the column's
// qubits, the same in every basis state of a column; its rare ones, here a CNOT from each of s qubits under H, tell the
// basis states apart (k = 2^(s + 1) of them, with the target's two values). The simulator reads the column's
// controls once and makes the gates between the rare ones one gate, so its work is G + k·log k, not G·k: quadrupling
// both the gates and the basis states at most multiplies the work by 8 (G + k·log k: by about 5; G·k: by 16).
TEST_F(CircuitTest, ARunOfGatesThatMoveOrPhaseBasisStatesCostsItsGatesPlusTheState) {
  const auto work = [&](unsigned spectators, unsigned pairs) -> std::uint64_t {
    CircuitBuilder b = make("run_" + std::to_string(spectators) + "_" + std::to_string(pairs));
    const mlir::Value x = b.input(3); // the run's frequent controls
    const mlir::Value s = b.alloc(spectators);
    const mlir::Value t = b.alloc(1); // the run's target
    for (unsigned q = 0; q < spectators; ++q) {
      b.h({.reg = s, .bit = q});
    }
    b.h({.reg = t, .bit = 0});
    const unsigned stride = pairs / spectators;
    for (unsigned j = 0; j < pairs; ++j) {
      b.x({.reg = t, .bit = 0}, {Control{.qubit = {.reg = x, .bit = j % 3}, .value = true}});
      b.rz({.reg = t, .bit = 0}, pi_times(1, 3 + (j % 5)));
      if ((j + 1) % stride == 0) { // a rare control: each spectator once
        b.x({.reg = t, .bit = 0}, {Control{.qubit = {.reg = s, .bit = ((j + 1) / stride) - 1}, .value = true}});
      }
    }
    std::vector<Qubit> rows = CircuitBuilder::qubits(x);
    for (const Qubit &q : CircuitBuilder::qubits(s)) {
      rows.push_back(q);
    }
    rows.push_back({.reg = t, .bit = 0});
    b.output(rows);
    const std::expected<Columns, std::string> run = simulateColumns(b.circuit(), {math::Integer(5)});
    EXPECT_TRUE(run.has_value()) << run.error();
    if (!run.has_value()) {
      return 0;
    }
    const std::uint64_t k = std::uint64_t{1} << (spectators + 1);
    EXPECT_EQ(run->nonzeros[0].size(), k); // every basis state kept, each of modulus 1/√k
    for (const auto &[row, amplitude] : run->nonzeros[0]) {
      EXPECT_NEAR(std::abs(amplitude), 1 / std::sqrt(static_cast<double>(k)), 1e-12) << row.text();
    }
    return run->writes;
  };
  const std::uint64_t small = work(4, 32);  // G = 68, k = 32
  const std::uint64_t large = work(6, 128); // G = 262, k = 128
  ASSERT_GT(small, 0U);
  EXPECT_LE(large, 8 * small) << small << " then " << large;
}

// A run of gates that move or phase basis states, under controls of either value (X, Z, S, T, a phase, an Rz, a swap,
// a global phase), on a state of many basis states, some under a control no gate changes (bit 4, a column's) and some
// in a row on one target: its block is the block of the same gates kept apart, each followed by an AND and its
// uncompute on a temporary (which change nothing).
TEST_F(CircuitTest, ARunGivesTheBlockOfItsGatesOneAtATime) {
  const auto circuit = [&](llvm::StringRef name, bool apart) {
    CircuitBuilder b = make(name);
    const mlir::Value x = b.input(5);
    const mlir::Value t = b.temporary(1);
    const auto q = [&](unsigned bit) { return Qubit{.reg = x, .bit = bit}; };
    const auto on = [&](unsigned bit, bool value) { return Control{.qubit = q(bit), .value = value}; };
    const auto gap = [&] {
      if (apart) {
        b.andGate({.reg = t, .bit = 0}, on(0, true), on(3, false));
        b.unand({.reg = t, .bit = 0}, on(0, true), on(3, false));
      }
    };
    b.h(q(0));
    b.h(q(2));
    b.ry(q(3), pi_times(1, 3));
    for (int round = 0; round < 3; ++round) {
      b.x(q(1), {on(0, true)});
      gap();
      b.rz(q(1), pi_times(1, 5));
      gap();
      b.phase(q(2), pi_times(1, 4), {on(1, false)}); // a T
      gap();
      b.x(q(3), {on(2, true), on(0, false)});
      gap();
      b.phase(q(0), pi_times(2, 7), {on(3, true)});
      gap();
      b.swap(q(0), q(2), {on(1, true)});
      gap();
      b.s(q(3));
      gap();
      b.z(q(1), {on(2, false)});
      gap();
      b.gphase(pi_times(1, 9), {on(3, false)});
      gap();
      b.x(q(2));
      gap();
      b.x(q(3), {on(4, true)});
      gap();
      b.rz(q(3), pi_times(3, 7), {on(4, false)});
      gap();
      b.gphase(pi_times(1, 11));
      gap();
      b.phase(q(3), pi_times(1, 6));
      gap();
      b.swap(q(1), q(3), {on(4, true), on(0, false)});
      gap();
    }
    b.h(q(1));
    b.free(t);
    b.output(x);
    return b.circuit();
  };
  const std::expected<Block, std::string> whole = simulate(circuit("run_whole", false));
  const std::expected<Block, std::string> apart = simulate(circuit("run_apart", true));
  ASSERT_TRUE(whole.has_value()) << whole.error();
  ASSERT_TRUE(apart.has_value()) << apart.error();
  ASSERT_EQ(whole->entries.size(), apart->entries.size());
  for (std::size_t e = 0; e < whole->entries.size(); ++e) {
    EXPECT_NEAR(std::abs(whole->entries[e] - apart->entries[e]), 0.0, 1e-12) << e;
  }
}

} // namespace
} // namespace marble::circuit

namespace marble::circuit {
namespace {

// An uncompute is of an AND computed so: the same target and controls, under the same controls in force:
// one that matched none read past the end of the ladders, and one under fewer controls read past a ladder.
TEST_F(CircuitTest, AnUncomputeMatchesItsAnd) {
  const auto misuse = [&](bool computed, unsigned inForceThen, unsigned inForceNow,
                          std::array<unsigned, 2> bits = {0, 1}, std::array<bool, 2> polarities = {true, false}) {
    CircuitBuilder b = make("unand");
    const std::vector<Qubit> x = CircuitBuilder::qubits(b.input(5));
    const mlir::Value t = b.temporary(1);
    const Control a{.qubit = x[0], .value = true};
    const Control c{.qubit = x[1], .value = false};
    std::vector<Control> held;
    held.reserve(3);
    for (unsigned k = 0; k < 3; ++k) {
      held.push_back(Control{.qubit = x[2 + k], .value = true});
    }
    if (computed) {
      const CircuitBuilder::Controlled under(b, llvm::ArrayRef(held).take_front(inForceThen));
      b.andGate({.reg = t, .bit = 0}, a, c);
    }
    const CircuitBuilder::Controlled under(b, llvm::ArrayRef(held).take_front(inForceNow));
    const auto before = b.circuit().getBody().front().getOperations().size();
    b.unand({.reg = t, .bit = 0}, {.qubit = x[bits[0]], .value = polarities[0]},
            {.qubit = x[bits[1]], .value = polarities[1]});
    ASSERT_TRUE(b.failure().has_value());
    EXPECT_EQ(b.failure()->code, math::ErrorCode::internal);
    EXPECT_NE(
        b.failure()->message.find(computed ? "AND controls computed with" : "matching computation for the target"),
        std::string::npos);
    EXPECT_EQ(b.circuit().getBody().front().getOperations().size(), before);
  };
  misuse(false, 0, 0);
  misuse(true, 2, 1);
  misuse(true, 0, 2);
  misuse(true, 0, 0, {2, 1});
  misuse(true, 0, 0, {0, 2});
  misuse(true, 0, 0, {0, 1}, {false, false});
  misuse(true, 0, 0, {0, 1}, {true, true});
}

} // namespace
} // namespace marble::circuit
