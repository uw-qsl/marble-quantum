// The gadgets that read a register as a value (Gadgets.h): the ripple-carry adder of two registers and the equality as
// a control, each map simulated on every basis input and its ANDs counted against the lemma.

#include "GadgetsFixture.h"

namespace marble::circuit {
namespace {

// x ← x + v mod 2^w on every pair of w-bit values, v kept, at widths 1 to 5: w − 1 ANDs.
TEST_F(GadgetsTest, RegisterAdder) {
  for (unsigned w = 1; w <= 5; ++w) {
    const CircuitOp c = make(2 * w, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      addRegister(b, reg.take_front(w), reg.drop_front(w));
    });
    const std::vector<std::int64_t> to = images(*simulate(c));
    for (std::int64_t x = 0; x < pow2(w); ++x) {
      for (std::int64_t v = 0; v < pow2(w); ++v) {
        EXPECT_EQ(to[x + (v * pow2(w))], ((x + v) % pow2(w)) + (v * pow2(w))) << "w=" << w << " x=" << x << " v=" << v;
      }
    }
    EXPECT_EQ(count(c).ands, w - 1) << "w=" << w;
    EXPECT_EQ(count(c).qubits, 2 * w + (w - 1)) << "w=" << w; // the carries live together
  }
}

// The adder as a controlled gate: under one control every CNOT is an AND, and each of the w − 1 ANDs takes one more
// (the lemma's 10·max(0, w − 2) + w + max(0, w − 1) CNOTs, and 2(w − 1) ANDs).
TEST_F(GadgetsTest, RegisterAdderControlled) {
  for (unsigned w = 1; w <= 5; ++w) {
    const CircuitOp c = make((2 * w) + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      const CircuitBuilder::Controlled under(b, {Control{.qubit = reg[std::size_t{2} * w], .value = true}});
      addRegister(b, reg.take_front(w), reg.slice(w, w));
    });
    const std::vector<std::int64_t> to = images(*simulate(c));
    for (std::int64_t ctl = 0; ctl <= 1; ++ctl) {
      for (std::int64_t x = 0; x < pow2(w); ++x) {
        for (std::int64_t v = 0; v < pow2(w); ++v) {
          const std::int64_t in = x + (v * pow2(w)) + (ctl * pow2(2 * w));
          EXPECT_EQ(to[in], (ctl == 1 ? (x + v) % pow2(w) : x) + (v * pow2(w)) + (ctl * pow2(2 * w)))
              << "w=" << w << " ctl=" << ctl;
        }
      }
    }
    const auto wide = static_cast<std::uint64_t>(w);
    const std::uint64_t middle = wide >= 2 ? wide - 2 : 0;
    const std::uint64_t ands = wide - 1;
    EXPECT_EQ(count(c).ands, (2 * ands) + (10 * middle) + wide + ands) << "w=" << w;
  }
}

// body(c) with c = [x = k]: the map is x ↦ x with body run where x = k; w − 1 ANDs; none for a k outside [0, 2^w).
TEST_F(GadgetsTest, EqualityAsControl) {
  for (unsigned w = 0; w <= 5; ++w) {
    for (std::int64_t k = -1; k <= pow2(w); ++k) {
      const CircuitOp c = make(w + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
        whenEquals(b, reg.take_front(w), Integer(k), [&](std::optional<Control> ctl) {
          if (ctl.has_value()) {
            b.x(reg[w], {*ctl});
          } else {
            b.x(reg[w]);
          }
        });
      });
      const std::vector<std::int64_t> to = images(*simulate(c));
      for (std::int64_t x = 0; x < pow2(w); ++x) {
        EXPECT_EQ(to[x], x + (x == k ? pow2(w) : 0)) << "w=" << w << " k=" << k << " x=" << x;
      }
      EXPECT_EQ(count(c).ands, (k < 0 || k >= pow2(w) || w == 0) ? 0U : w - 1) << "w=" << w << " k=" << k;
    }
  }
}

} // namespace
} // namespace marble::circuit
