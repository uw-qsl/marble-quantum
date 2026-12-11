#pragma once

// The gadgets' tests' fixture: a circuit on one data register of w qubits, written by a body, simulated; and the
// helpers the tests share.

#include <bit>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"

#include "marble/Circuit/Count.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Circuit/Simulate.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"

namespace marble::circuit {

using math::Integer;

// 2^w as a signed value, and whether m is a power of two, with no bitwise operator on a signed operand.
inline std::int64_t pow2(unsigned w) { return static_cast<std::int64_t>(std::uint64_t{1} << w); }
inline bool isPow2(std::int64_t m) { return std::has_single_bit(static_cast<std::uint64_t>(m)); }

class GadgetsTest : public ::testing::Test {
protected:
  GadgetsTest() : context_(registry()), module_(mlir::ModuleOp::create(mlir::UnknownLoc::get(&context_))) {
    context_.loadDialect<CircuitDialect, MarbleDialect>();
  }
  static mlir::DialectRegistry registry() {
    mlir::DialectRegistry out;
    registerCircuitDialect(out);
    return out;
  }
  // A circuit on one data register of `width` qubits, written by `body`.
  template <class Body> CircuitOp make(unsigned width, Body body) {
    builder_ = std::make_unique<mlir::OpBuilder>(&context_);
    builder_->setInsertionPointToEnd(module_->getBody());
    CircuitBuilder b(*builder_, mlir::UnknownLoc::get(&context_), "g");
    const mlir::Value reg = b.input(width);
    body(b, CircuitBuilder::qubits(reg));
    b.output(reg);
    return b.circuit();
  }
  // The basis state each basis input goes to, for a gadget that permutes basis states; -1 where it does not.
  static std::vector<std::int64_t> images(const Block &block) {
    std::vector<std::int64_t> out;
    for (std::uint64_t c = 0; c < block.cols; ++c) {
      std::int64_t image = -1;
      for (std::uint64_t r = 0; r < block.rows; ++r) {
        if (std::abs(block.at(r, c) - 1.0) < 1e-12) {
          image = static_cast<std::int64_t>(r);
        }
      }
      out.push_back(image);
    }
    return out;
  }

  mlir::MLIRContext context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  std::unique_ptr<mlir::OpBuilder> builder_;
};

} // namespace marble::circuit
