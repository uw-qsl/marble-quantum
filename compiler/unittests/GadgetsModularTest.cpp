// The modular gadgets of the exact Fourier transform on Z_N (Gadgets.h, GadgetsModular.cpp): a constant added mod any
// M, two registers added and subtracted mod M, and the product by a unit in place, each map simulated on every input
// below the modulus (a temporary is |0⟩ when freed, the simulator checks), and the inverses.

#include <numeric>

#include "GadgetsFixture.h"
#include "marble/Circuit/ModularInverse.h"
#include "marble/math/Denotation.h"

namespace marble::circuit {
namespace {

std::vector<std::uint64_t> below(std::int64_t m, std::int64_t pairs, unsigned shift) {
  std::vector<std::uint64_t> out;
  for (std::int64_t v = 0; v < (pairs > 0 ? pairs : 1); ++v) {
    for (std::int64_t x = 0; x < m; ++x) {
      out.push_back(static_cast<std::uint64_t>(x) + (static_cast<std::uint64_t>(v) << shift));
    }
  }
  return out;
}

TEST_F(GadgetsTest, InverseModulo) {
  for (std::int64_t m = 2; m <= 40; ++m) {
    for (std::int64_t c = 1; c < 3 * m; ++c) {
      if (std::gcd(c, m) != 1) {
        continue;
      }
      const std::expected<Integer, math::Error> inverse = inverseModuloIfUnit(Integer(c), Integer(m));
      ASSERT_TRUE(inverse.has_value()) << inverse.error().message;
      const std::int64_t inv = inverse->as_int64_safe_to_add().value_or(-1);
      EXPECT_GE(inv, 0);
      EXPECT_LT(inv, m);
      EXPECT_EQ((c * inv) % m, 1) << c << " mod " << m;
    }
  }
  const Integer big = math::power2(100) - Integer(3); // an odd modulus past 64 bits
  const std::expected<Integer, math::Error> inverse = inverseModuloIfUnit(Integer(7), big);
  ASSERT_TRUE(inverse.has_value()) << inverse.error().message;
  EXPECT_EQ(math::denotation::mod(*inverse * Integer(7), big), Integer(1));
}

// A bad modulus or a multiplier sharing a factor with it has no inverse. Each rejected pair is followed by
// an invertible one to check that the next operation still works in the same process.
class MissingModularInverseTest : public ::testing::TestWithParam<std::int64_t> {};

TEST_P(MissingModularInverseTest, ReportsWhyTheInverseDoesNotExist) {
  const std::int64_t modulus = GetParam();
  for (std::int64_t multiplier = 1; multiplier <= modulus; ++multiplier) {
    if (modulus >= 2 && std::gcd(multiplier, modulus) == 1) {
      continue;
    }
    SCOPED_TRACE(::testing::Message() << multiplier << " mod " << modulus);
    const std::expected<Integer, math::Error> inverse = inverseModuloIfUnit(Integer(multiplier), Integer(modulus));
    ASSERT_FALSE(inverse.has_value());
    EXPECT_EQ(inverse.error().code, math::ErrorCode::internal);
    EXPECT_NE(inverse.error().message.find(modulus < 2 ? "modulus of at least 2" : "needs gcd 1"), std::string::npos);
    EXPECT_NE(inverse.error().message.find(std::to_string(modulus)), std::string::npos);
    EXPECT_NE(inverse.error().message.find(std::to_string(multiplier)), std::string::npos);
    const std::expected<Integer, math::Error> next = inverseModuloIfUnit(Integer(3), Integer(5));
    ASSERT_TRUE(next.has_value());
    EXPECT_EQ(*next, Integer(2));
  }
}

INSTANTIATE_TEST_SUITE_P(SmallModuli, MissingModularInverseTest, ::testing::Range<std::int64_t>(1, 13));

// x ← x + k mod M for every M from 2 to 13 (a power of 2: the constant adder) and every k, on every x below M.
TEST_F(GadgetsTest, ConstantAddedModAnyModulus) {
  for (std::int64_t m = 2; m <= 13; ++m) {
    const unsigned w = static_cast<unsigned>(math::register_width(Integer(m)));
    for (std::int64_t k = -m; k <= 2 * m; ++k) {
      const CircuitOp c = make(
          w, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) { addConstantModulus(b, reg, Integer(k), Integer(m)); });
      const auto block = simulate(c, below(m, 0, 0));
      ASSERT_TRUE(block.has_value()) << block.error();
      const std::vector<std::int64_t> to = images(*block);
      for (std::int64_t x = 0; x < m; ++x) {
        EXPECT_EQ(to[x], (((x + k) % m) + m) % m) << "m=" << m << " k=" << k << " x=" << x;
      }
    }
  }
}

// x ± v mod M on every pair below M, M odd and not a power of 2 (3 to 13) and 6, 10, 12; v kept; the inverse undoes the
// forward; under a control the map acts only where it is set. ANDs: 4w − 1 − tz(M) + the adder's w − 1 ... counted by
// the circuit: the forward and the inverse cost alike.
TEST_F(GadgetsTest, RegisterAddedModAnyModulus) {
  for (const std::int64_t m : {3, 5, 6, 7, 9, 10, 11, 12, 13}) {
    const unsigned w = static_cast<unsigned>(math::register_width(Integer(m)));
    const std::int64_t span = pow2(w);
    std::uint64_t forwardAnds = 0;
    for (const bool inverse : {false, true}) {
      const CircuitOp c = make(2 * w, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
        addRegisterModulus(b, reg.take_front(w), reg.drop_front(w), Integer(m), inverse);
      });
      const auto block = simulate(c, below(m, m, w));
      ASSERT_TRUE(block.has_value()) << block.error();
      const std::vector<std::int64_t> to = images(*block);
      for (std::int64_t v = 0; v < m; ++v) {
        for (std::int64_t x = 0; x < m; ++x) {
          const std::int64_t want = inverse ? (x - v + m) % m : (x + v) % m;
          EXPECT_EQ(to[x + v * span], want + v * span)
              << "m=" << m << " inverse=" << inverse << " x=" << x << " v=" << v;
        }
      }
      if (!inverse) {
        forwardAnds = count(c).ands;
        EXPECT_GT(forwardAnds, 0U);
      } else {
        EXPECT_EQ(count(c).ands, forwardAnds) << "the inverse costs the forward's ANDs, m=" << m;
      }
    }
    const CircuitOp controlled = make(2 * w + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      const CircuitBuilder::Controlled under(b, {Control{.qubit = reg[std::size_t{2} * w], .value = true}});
      addRegisterModulus(b, reg.take_front(w), reg.slice(w, w), Integer(m));
    });
    std::vector<std::uint64_t> stored;
    for (const std::int64_t ctl : {0, 1}) {
      for (std::int64_t v = 0; v < m; ++v) {
        for (std::int64_t x = 0; x < m; ++x) {
          stored.push_back(static_cast<std::uint64_t>(x + v * span + ctl * pow2(2 * w)));
        }
      }
    }
    const auto block = simulate(controlled, stored);
    ASSERT_TRUE(block.has_value()) << block.error();
    const std::vector<std::int64_t> to = images(*block);
    for (const std::int64_t ctl : {0, 1}) {
      for (std::int64_t v = 0; v < m; ++v) {
        for (std::int64_t x = 0; x < m; ++x) {
          const std::int64_t at = x + v * span + ctl * pow2(2 * w);
          EXPECT_EQ(to[at], (ctl == 1 ? (x + v) % m : x) + v * span + ctl * pow2(2 * w)) << "m=" << m;
        }
      }
    }
  }
}

// The register adder where a padding input can reach it (x ≥ M: the flag of [x + v ≥ M] and [x < v] ends at 1 for x =
// M, v = 0): `padded` keeps the flag as a persistent register, which the caller postselects, so the padding columns are
// zero and the others are as they were; the inverse alike.
TEST_F(GadgetsTest, RegisterAddedModOnAPaddingInput) {
  for (const std::int64_t m : {3, 5, 6, 7, 9, 11}) {
    const unsigned w = static_cast<unsigned>(math::register_width(Integer(m)));
    const std::int64_t span = pow2(w);
    for (const bool inverse : {false, true}) {
      const CircuitOp c = make(2 * w, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
        const std::optional<mlir::Value> flag =
            addRegisterModulus(b, reg.take_front(w), reg.drop_front(w), Integer(m), inverse, true);
        ASSERT_TRUE(flag.has_value());
        b.postselect(*flag);
      });
      std::vector<std::uint64_t> stored;
      for (std::int64_t v = 0; v < m; ++v) {
        for (std::int64_t x = 0; x < span; ++x) {
          stored.push_back(static_cast<std::uint64_t>(x + v * span));
        }
      }
      const auto block = simulate(c, stored);
      ASSERT_TRUE(block.has_value()) << block.error();
      const std::vector<std::int64_t> to = images(*block);
      for (std::int64_t v = 0; v < m; ++v) {
        for (std::int64_t x = 0; x < span; ++x) {
          const std::int64_t want = x >= m ? -1 : (inverse ? (x - v + m) % m : (x + v) % m) + v * span;
          EXPECT_EQ(to[x + v * span], want) << "m=" << m << " inverse=" << inverse << " x=" << x << " v=" << v;
        }
      }
    }
    make(2 * w, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) { // not padded: the flag is a temporary, freed
      EXPECT_FALSE(addRegisterModulus(b, reg.take_front(w), reg.drop_front(w), Integer(m)).has_value());
    });
  }
}

// x ← c·x mod M in place for every unit c: M a power of 2 (the registers' whole range) and M = 3, 5, 6, 7, 9, 10,
// 12, 15.
TEST_F(GadgetsTest, ProductByAUnitInPlace) {
  for (const std::int64_t m : {2, 4, 8, 16, 3, 5, 6, 7, 9, 10, 12, 15}) {
    const unsigned w = static_cast<unsigned>(math::register_width(Integer(m)));
    for (std::int64_t c = 1; c < 2 * m; ++c) {
      if (std::gcd(c, m) != 1) {
        continue;
      }
      const CircuitOp circuit = make(
          w, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) { multiplyInPlace(b, reg, Integer(c), Integer(m)); });
      const auto block = simulate(circuit, below(m, 0, 0));
      ASSERT_TRUE(block.has_value()) << block.error();
      const std::vector<std::int64_t> to = images(*block);
      for (std::int64_t x = 0; x < m; ++x) {
        EXPECT_EQ(to[x], (c * x) % m) << "m=" << m << " c=" << c << " x=" << x;
      }
    }
  }
}

TEST_F(GadgetsTest, ModularAdderRejectsInconsistentRegisters) {
  make(3, [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
    EXPECT_FALSE(addRegisterModulus(b, reg.take_front(2), reg.drop_front(2), Integer(3)).has_value());
    ASSERT_TRUE(b.failure().has_value());
    EXPECT_EQ(b.failure()->code, math::ErrorCode::internal);
    EXPECT_NE(b.failure()->message.find("Modular addition received widths 2 and 1 for modulus 3"), std::string::npos);
    EXPECT_TRUE(llvm::hasSingleElement(b.circuit().getBody().front()));
  });
}

} // namespace
} // namespace marble::circuit
