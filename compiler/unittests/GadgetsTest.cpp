// The gadgets (Gadgets.h), exhaustively at small widths: each gadget's map simulated on every basis input, and its
// ANDs, T and R counted against its lemma's formula.

#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <functional>
#include <utility>
#include <vector>

#include "GadgetsFixture.h"
#include "marble/Circuit/Qasm.h"

namespace marble::circuit {
namespace {

TEST_F(GadgetsTest, UniformStateOnRangeM) {
  for (std::int64_t m = 1; m <= 130; ++m) {
    const unsigned w = std::max(1U, static_cast<unsigned>(math::register_width(Integer(m))));
    const CircuitOp c = make(w, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) { uniform(b, reg, Integer(m)); });
    const Block block = *simulate(c, {0});
    for (std::uint64_t x = 0; x < block.rows; ++x) {
      const double want = std::cmp_less(x, m) ? 1 / std::sqrt(static_cast<double>(m)) : 0.0;
      EXPECT_NEAR(std::abs(block.at(x, 0) - want), 0.0, 1e-12) << "m=" << m << " x=" << x;
    }
    const Counts counts = count(c);
    const bool power = isPow2(m);
    const std::int64_t wm = static_cast<unsigned>(math::register_width(Integer(m)));
    EXPECT_EQ(counts.t, power ? 0 : 2 * (wm - 1 - tz(Integer(m)))) << "m=" << m;
    EXPECT_EQ(counts.r, power ? 0 : 2 * static_cast<unsigned>(math::popcount(Integer(m))) - 3) << "m=" << m;
    EXPECT_EQ(counts.undecided, 0U) << "m=" << m;
    const CircuitOp back = make(w, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      uniform(b, reg, Integer(m));
      uniform(b, reg, Integer(m), true);
    });
    EXPECT_NEAR(std::abs(simulate(back, {0})->at(0, 0) - 1.0), 0.0, 1e-12) << "inverse, m=" << m;
  }
}

// A decision's share 2^b / r near 1: at m = 2^2200 + 1 the arccos form π − 2·arccos(√(1/m)) cancels 1100 bits, past
// the enclosures', and its sign is not decided; halfTurn writes it as 2·arctan(√(1/2^2200)). Every angle written, the
// counts as the formula's, the inverse too; and a geometric state of ratio 1/2 on 2^12 values, whose
// r^(2^11) = 2^(−2048) cancels likewise.
TEST_F(GadgetsTest, AStateWhoseShareIsNearOneIsWritten) {
  const Integer m = math::power2(2200) + Integer(1);
  const CircuitOp c =
      make(static_cast<unsigned>(math::register_width(m)), [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
        b.retainInversePairsForCount(); // check both written angles before the adjacent inverses go
        uniform(b, reg, m);
        uniform(b, reg, m, true);
      });
  const Counts counts = count(c);
  EXPECT_EQ(counts.undecided, 0U);
  EXPECT_EQ(counts.t, 4U * 2200U); // twice 2·(w(m) − 1 − tz(m))
  EXPECT_EQ(counts.r, 2U);         // twice 2·popcount(m) − 3
  const std::expected<Qasm, std::string> written = emitQasm(c);
  ASSERT_TRUE(written.has_value()) << written.error();
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  const CircuitOp g = make(12, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
    geometric(b, reg, math::power2(12), x.number(*math::Rational::fraction(Integer(1), Integer(2))));
  });
  EXPECT_EQ(count(g).undecided, 0U);
  const std::expected<Qasm, std::string> state = emitQasm(g);
  ASSERT_TRUE(state.has_value()) << state.error();
  // on 2^8 values, simulated: from bit 7 (r^(2^7) = 2^(−128)) the angles are halfTurn's arctan form
  for (const std::int64_t d : {2, 4}) {
    const CircuitOp small = make(8, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      geometric(b, reg, Integer(256), x.number(*math::Rational::fraction(Integer(1), Integer(d))));
    });
    const Block block = *simulate(small, {0});
    const double r = 1.0 / static_cast<double>(d);
    const double total = (1 - std::pow(r, 256)) / (1 - r);
    for (std::uint64_t k = 0; k < block.rows; ++k) {
      EXPECT_NEAR(std::abs(block.at(k, 0) - std::sqrt(std::pow(r, static_cast<double>(k)) / total)), 0.0, 1e-12)
          << "r = 1/" << d << ", k = " << k;
    }
  }
}

TEST_F(GadgetsTest, Comparator) {
  for (unsigned w = 1; w <= 6; ++w) {
    for (std::int64_t k = 1; k < pow2(w); ++k) {
      const CircuitOp c = make(w + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
        compareAtLeast(b, reg.take_front(w), Integer(k), reg[w]);
      });
      const std::vector<std::int64_t> to = images(*simulate(c));
      for (std::int64_t x = 0; x < pow2(w); ++x) {
        EXPECT_EQ(to[x], x + (x >= k ? pow2(w) : 0)) << "w=" << w << " k=" << k << " x=" << x;
      }
      EXPECT_EQ(count(c).ands, w - 1 - tz(Integer(k))) << "w=" << w << " k=" << k;
    }
  }
}

// The register comparator flag ⊕= [a ≥ b] (comparator values), every pair at w ≤ 4: a and b kept, w ANDs, 2 X (one at
// w = 0) and no other uncontrolled gate.
TEST_F(GadgetsTest, RegisterComparator) {
  for (std::size_t w = 0; w <= 4; ++w) {
    const CircuitOp c = make(static_cast<unsigned>((2 * w) + 1), [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      compareAtLeast(b, reg.take_front(w), reg.slice(w, w), reg[2 * w]);
    });
    const std::vector<std::int64_t> to = images(*simulate(c));
    for (std::int64_t a = 0; a < pow2(w); ++a) {
      for (std::int64_t v = 0; v < pow2(w); ++v) {
        const std::int64_t in = a + (v * pow2(w));
        EXPECT_EQ(to[in], in + (a >= v ? pow2(2 * w) : 0)) << "w=" << w << " a=" << a << " b=" << v;
      }
    }
    EXPECT_EQ(count(c).ands, w) << "w=" << w;
  }
}

TEST_F(GadgetsTest, ConstantAdder) {
  for (unsigned w = 1; w <= 6; ++w) {
    for (std::int64_t k = 0; k < pow2(w); ++k) {
      const CircuitOp c =
          make(w, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) { addConstant(b, reg, Integer(k)); });
      const std::vector<std::int64_t> to = images(*simulate(c));
      for (std::int64_t x = 0; x < pow2(w); ++x) {
        EXPECT_EQ(to[x], (x + k) % pow2(w)) << "w=" << w << " k=" << k << " x=" << x;
      }
      const auto wide = static_cast<std::int64_t>(w);
      const std::int64_t want = k == 0 ? 0 : std::max<std::int64_t>(0, wide - 2 - tz(Integer(k)));
      EXPECT_EQ(static_cast<std::int64_t>(count(c).ands), want) << "w=" << w << " k=" << k;
    }
  }
}

TEST_F(GadgetsTest, ControlledConstantAdder) {
  for (unsigned w = 1; w <= 5; ++w) {
    for (std::int64_t k = 0; k < pow2(w); ++k) {
      const CircuitOp c = make(w + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
        addConstantControlled(b, reg.take_front(w), Integer(k), Control{.qubit = reg[w], .value = true});
      });
      const std::vector<std::int64_t> to = images(*simulate(c));
      for (std::int64_t x = 0; x < pow2(w); ++x) {
        for (std::int64_t ctl = 0; ctl <= 1; ++ctl) {
          const std::int64_t in = x + ctl * pow2(w);
          EXPECT_EQ(to[in], ((x + ctl * k) % pow2(w)) + ctl * pow2(w)) << "w=" << w << " k=" << k;
        }
      }
      const auto wide = static_cast<std::int64_t>(w);
      const std::int64_t want = k == 0 ? 0 : std::max<std::int64_t>(0, wide - 1 - tz(Integer(k)));
      EXPECT_EQ(static_cast<std::int64_t>(count(c).ands), want) << "w=" << w << " k=" << k;
    }
  }
}

// The constant adder under controls (addConstantUnder): 0 to 3 controls, in force, its own or both, each literal 1 or
// 0 (every choice up to w = 5), w = 1..8, k = 1, 2^w − 1, a constant with middle ones (5), one with trailing zeros
// (3·2^⌊w/2⌋), and one past 2^w: x + [every control holds]·k mod 2^w on every basis state, the controls kept, every
// temporary clean (the simulator's contracts); its ANDs the adder's with no control, else (c − 1) + max(0, w − 1 − tz(k
// mod 2^w)): one fold of the c controls, then one AND per carry; one bit flip (k ≡ 2^(w − 1)) one gate, its X under the
// controls.
TEST_F(GadgetsTest, ConstantAdderUnderControls) {
  for (unsigned w = 1; w <= 8; ++w) {
    for (const std::int64_t k : {std::int64_t{1}, pow2(w) - 1, std::int64_t{5}, 3 * pow2(w / 2), pow2(w) + 3}) {
      const std::int64_t reduced = k % pow2(w);
      for (unsigned c = 0; c <= 3; ++c) {
        for (unsigned inForce = 0; inForce <= c; ++inForce) {
          // each control's literal, 1 or 0: every choice up to w = 5, past it the literals 1, 0, 1 (the work is 2^(w +
          // c))
          std::vector<unsigned> choices{0b101U & ((1U << c) - 1)};
          for (unsigned values = 0; w <= 5 && values < (1U << c); ++values) {
            choices.push_back(values);
          }
          for (const unsigned values : choices) {
            const auto literal = [&](unsigned j) { return ((values >> j) & 1U) != 0; };
            const CircuitOp circuit = make(w + c, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
              std::vector<Control> held;
              std::vector<Control> own;
              for (unsigned j = 0; j < c; ++j) {
                (j < inForce ? held : own).push_back(Control{.qubit = reg[w + j], .value = literal(j)});
              }
              const CircuitBuilder::Controlled under(b, held);
              addConstantUnder(b, reg.take_front(w), Integer(k), own);
            });
            const std::string where = std::format("w={} k={} c={} in force={} literals={}", w, k, c, inForce, values);
            const std::expected<Block, std::string> block = simulate(circuit);
            ASSERT_TRUE(block.has_value()) << where << ": " << block.error();
            const std::vector<std::int64_t> to = images(*block);
            for (std::int64_t in = 0; in < pow2(w + c); ++in) {
              bool all = true;
              for (unsigned j = 0; j < c; ++j) {
                all = all && ((in / pow2(w + j)) % 2 != 0) == literal(j);
              }
              const std::int64_t x = in % pow2(w);
              EXPECT_EQ(to[in], (in - x) + ((x + (all ? reduced : 0)) % pow2(w))) << where << " in=" << in;
            }
            const auto wide = static_cast<std::int64_t>(w);
            const auto t = static_cast<std::int64_t>(tz(Integer(reduced)));
            const std::int64_t want = reduced == 0 ? 0
                                      : c == 0     ? std::max<std::int64_t>(0, wide - 2 - t)
                                                   : (c - 1) + std::max<std::int64_t>(0, wide - 1 - t);
            EXPECT_EQ(static_cast<std::int64_t>(count(circuit).ands), want) << where;
            if (reduced == pow2(w - 1)) { // one bit flip, no carry to share a fold with: its X under every control
              EXPECT_EQ(count(circuit).gates, 1U) << where;
            }
            if (c == 1 && reduced != 0 && wide - 1 - t == 1) { // one carry under one control: the adder's gates
              EXPECT_EQ(static_cast<std::int64_t>(count(circuit).gates),
                        1 + static_cast<std::int64_t>(std::popcount(static_cast<std::uint64_t>(reduced))))
                  << where;
            }
          }
        }
      }
    }
  }
}

// Under one control of its own (no fold), the constant adder under controls writes the fewer gates of its two forms:
// the controlled adder of k, or that of 2^w − k between the complements of the bits from tz(k) up (2(w − tz(k)) X), for
// every k with two carries or more (tz(k) + 2 < w; with one, the adder under the control), w ≤ 8.
TEST_F(GadgetsTest, ConstantAdderUnderWritesTheFewerGatesOfItsForms) {
  for (unsigned w = 2; w <= 8; ++w) {
    for (std::int64_t k = 1; k < pow2(w); ++k) {
      const unsigned low = tz(Integer(k));
      if (low + 2 >= w) {
        continue;
      }
      const auto gates = [&](auto write) {
        return static_cast<std::int64_t>(count(make(w + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
                                           write(b, reg.take_front(w), Control{.qubit = reg[w], .value = true});
                                         })).gates);
      };
      const std::int64_t under = gates(
          [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> x, Control c) { addConstantUnder(b, x, Integer(k), {c}); });
      const std::int64_t plain = gates(
          [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> x, Control c) { addConstantControlled(b, x, Integer(k), c); });
      const std::int64_t negated = gates([&](CircuitBuilder &b, llvm::ArrayRef<Qubit> x, Control c) {
        addConstantControlled(b, x, Integer(pow2(w) - k), c);
      });
      EXPECT_EQ(under, std::min(plain, negated + (2 * static_cast<std::int64_t>(w - low)))) << "w=" << w << " k=" << k;
    }
  }
}

// The constant adder under controls takes the cheaper of its two forms, built here apart: every k for w ≤ 6, 1 to 3
// controls split every way between those in force and its own. Its ANDs are the fewer of the adder under all the
// controls (Controlled + addConstant) and the fold (Uncontrolled + whenAll + addConstantControlled of k, or of 2^w − k
// between the complements of the bits from tz(k) up, whichever writes fewer gates); at equal ANDs its gates the fewer.
TEST_F(GadgetsTest, ConstantAdderUnderTakesTheCheaperForm) {
  for (unsigned w = 1; w <= 6; ++w) {
    for (std::int64_t k = 0; k < pow2(w); ++k) {
      for (unsigned c = 1; c <= 3; ++c) {
        for (unsigned inForce = 0; inForce <= c; ++inForce) {
          const auto counted = [&](auto write) {
            const Counts counts = count(make(w + c, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
              std::vector<Control> held;
              std::vector<Control> own;
              for (unsigned j = 0; j < c; ++j) {
                (j < inForce ? held : own).push_back(Control{.qubit = reg[w + j], .value = true});
              }
              const CircuitBuilder::Controlled under(b, held);
              write(b, reg.take_front(w), own);
            }));
            return std::pair(static_cast<std::int64_t>(counts.ands), static_cast<std::int64_t>(counts.gates));
          };
          const auto folded = [&](bool complement) {
            return counted([&](CircuitBuilder &b, llvm::ArrayRef<Qubit> x, llvm::ArrayRef<Control> own) {
              std::vector<Control> all(b.inForce().begin(), b.inForce().end());
              all.insert(all.end(), own.begin(), own.end());
              const CircuitBuilder::Uncontrolled none(b);
              whenAll(b, all, [&](std::optional<Control> fold) {
                const llvm::ArrayRef<Qubit> high = x.drop_front(k == 0 ? 0 : tz(Integer(k)));
                for (const Qubit q : complement ? high : llvm::ArrayRef<Qubit>()) {
                  b.x(q);
                }
                addConstantControlled(b, x, Integer(complement ? pow2(w) - k : k), *fold);
                for (const Qubit q : complement ? high : llvm::ArrayRef<Qubit>()) {
                  b.x(q);
                }
              });
            });
          };
          const auto plain = counted([&](CircuitBuilder &b, llvm::ArrayRef<Qubit> x, llvm::ArrayRef<Control> own) {
            const CircuitBuilder::Controlled under(b, own);
            addConstant(b, x, Integer(k));
          });
          const auto [fAnds, fGates] = std::min(folded(false), folded(true)); // equal ANDs: the fewer gates
          const auto [ands, gates] =
              counted([&](CircuitBuilder &b, llvm::ArrayRef<Qubit> x, llvm::ArrayRef<Control> own) {
                addConstantUnder(b, x, Integer(k), own);
              });
          const std::string where = std::format("w={} k={} c={} in force={}", w, k, c, inForce);
          EXPECT_EQ(ands, std::min(plain.first, fAnds)) << where;
          if (k != 0) {
            EXPECT_EQ(gates, plain.first < fAnds   ? plain.second
                             : fAnds < plain.first ? fGates
                                                   : std::min(plain.second, fGates))
                << where;
          }
        }
      }
    }
  }
}

// Every modulus up to 24, which covers every width up to 5.
TEST_F(GadgetsTest, ModularAdder) {
  for (std::int64_t m = 3; m <= 24; ++m) {
    if (isPow2(m)) {
      continue;
    }
    const unsigned w = static_cast<unsigned>(math::register_width(Integer(m)));
    for (std::int64_t k = 1; k < m; ++k) {
      const CircuitOp c = make(w, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
        EXPECT_FALSE(addConstantModulo(b, reg, Integer(k), Integer(m), false).has_value());
      });
      // On [0, M) only: an input in [M, 2^w) is padding, where the flag may end |1⟩ (it is a temporary here, freed).
      std::vector<std::uint64_t> stored;
      stored.reserve(m);
      for (std::int64_t x = 0; x < m; ++x) {
        stored.push_back(static_cast<std::uint64_t>(x));
      }
      const auto block = simulate(c, stored);
      ASSERT_TRUE(block.has_value()) << block.error();
      const std::vector<std::int64_t> to = images(*block);
      for (std::int64_t x = 0; x < m; ++x) {
        EXPECT_EQ(to[x], (x + k) % m) << "m=" << m << " k=" << k << " x=" << x;
      }
      const auto t = [](std::int64_t v) { return static_cast<std::int64_t>(tz(Integer(v))); };
      const auto wide = static_cast<std::int64_t>(w);
      const std::int64_t want =
          (wide - 1 - t(m - k)) + std::max<std::int64_t>(0, wide - 2 - t(k)) + (wide - 1 - t(m)) + (wide - 1 - t(k));
      EXPECT_EQ(static_cast<std::int64_t>(count(c).ands), want) << "m=" << m << " k=" << k;
    }
  }
}

TEST_F(GadgetsTest, Equality) {
  for (unsigned w = 1; w <= 5; ++w) {
    for (std::int64_t k = 0; k < pow2(w); ++k) {
      const CircuitOp c = make(w + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
        equals(b, reg.take_front(w), Integer(k), reg[w]);
      });
      const std::vector<std::int64_t> to = images(*simulate(c));
      for (std::int64_t x = 0; x < pow2(w); ++x) {
        EXPECT_EQ(to[x], x + (x == k ? pow2(w) : 0)) << "w=" << w << " k=" << k;
      }
      EXPECT_EQ(count(c).ands, w - 1) << "w=" << w;
    }
  }
}

// The multiplexed Ry against its definition: Ry(θ_j) on the target where the controls read j, for κ = 0 to 4, with
// 2^κ rotations at the Walsh angles and 2^κ CNOTs (κ ≥ 1).
TEST_F(GadgetsTest, MultiplexedRy) {
  for (unsigned kappa = 0; kappa <= 4; ++kappa) {
    const std::uint64_t n = std::uint64_t{1} << kappa;
    std::vector<math::XId> thetas;
    math::ExactExprs &x = MarbleDialect::of(&context_).exact();
    thetas.reserve(n);
    for (std::uint64_t j = 0; j < n; ++j) { // arccos of distinct rationals: no Walsh angle a multiple of π/4
      thetas.push_back(x.mul(x.number(math::Rational(2)),
                             x.acos(x.number(*math::Rational::fraction(Integer(static_cast<std::int64_t>(j) + 1),
                                                                       Integer(static_cast<std::int64_t>(n) + 7))))));
    }
    const CircuitOp c = make(kappa + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      std::vector<Qubit> controls;
      for (unsigned k = kappa; k >= 1; --k) {
        controls.push_back(reg[k]); // the most significant first
      }
      multiplexedRy(b, controls, reg[0], thetas);
    });
    const Block block = *simulate(c);
    for (std::uint64_t j = 0; j < n; ++j) {
      const double t = x.approx(thetas[j]).real() / 2;
      const std::uint64_t in0 = j << 1U;
      EXPECT_NEAR(std::abs(block.at(in0, in0) - std::cos(t)), 0.0, 1e-12) << kappa << " " << j;
      EXPECT_NEAR(std::abs(block.at(in0 | 1U, in0) - std::sin(t)), 0.0, 1e-12) << kappa << " " << j;
    }
    const Counts counts = count(c);
    EXPECT_EQ(counts.r + counts.t + counts.cliffordRotations, n) << kappa;
    EXPECT_EQ(counts.gates, kappa == 0 ? 1 : 2 * n) << kappa; // the rotations and the CNOTs
  }
}

// The Walsh angles by the fast transform (walshAngles): each W[m] = Σ_j (−1)^popcount(j & m) θ_j / n, in Gray order,
// whether the θ take few distinct values (an integer transform of each value's pattern, flat sums) or many (their
// transform as one defined value); and exact zeros stay exact: one value c everywhere gives c and n − 1 zeros,
// Clifford rotations.
TEST_F(GadgetsTest, WalshAnglesByTheFastTransform) {
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  const auto arccos = [&](std::int64_t p, std::int64_t q) {
    return x.acos(x.number(*math::Rational::fraction(Integer(p), Integer(q))));
  };
  const std::uint64_t n = 16;
  std::vector<math::XId> few;  // three values: two arccos and the padding's π
  std::vector<math::XId> many; // sixteen
  for (std::uint64_t j = 0; j < n; ++j) {
    few.push_back(j % 5 == 0 ? x.pi() : arccos(j % 2 == 0 ? 1 : 2, 7));
    many.push_back(arccos(static_cast<std::int64_t>(j) + 1, 23));
  }
  for (const std::vector<math::XId> *thetas : {&std::as_const(few), &std::as_const(many)}) {
    const std::vector<math::XId> angles = walshAngles(x, *thetas);
    ASSERT_EQ(angles.size(), n);
    for (std::uint64_t i = 0; i < n; ++i) {
      const std::uint64_t m = i ^ (i >> 1U);
      double want = 0;
      for (std::uint64_t j = 0; j < n; ++j) {
        want += (std::popcount(j & m) % 2 == 0 ? 1.0 : -1.0) * x.approx((*thetas)[j]).real() / static_cast<double>(n);
      }
      EXPECT_NEAR(x.approx(angles[i]).real(), want, 1e-12) << i;
    }
  }
  const std::vector<math::XId> constant(n, arccos(1, 3));
  const std::vector<math::XId> angles = walshAngles(x, constant);
  for (std::uint64_t i = 1; i < n; ++i) {
    EXPECT_EQ(x.is_zero(angles[i]), math::Truth::yes) << i; // as numbers, not undecided sums
  }
  const CircuitOp c = make(5, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
    multiplexedRy(b, {reg[4], reg[3], reg[2], reg[1]}, reg[0], constant);
  });
  const Counts counts = count(c);
  EXPECT_EQ(counts.cliffordRotations, n - 1); // the zeros
  EXPECT_EQ(counts.r, 1U);
}

TEST_F(GadgetsTest, TableStateWithSigns) {
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  const std::vector<std::int64_t> values = {3, -1, 0, 2, -5, 1};
  std::vector<math::XId> t;
  double norm = 0;
  for (const std::int64_t v : values) {
    t.push_back(x.number(math::Rational(v)));
    norm += static_cast<double>(v * v);
  }
  norm = std::sqrt(norm);
  const CircuitOp c =
      make(3, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) { ASSERT_TRUE(tableState(b, reg, t).has_value()); });
  const Block block = *simulate(c);
  for (std::uint64_t j = 0; j < 8; ++j) {
    const double want = j < values.size() ? static_cast<double>(values[j]) / norm : 0.0;
    EXPECT_NEAR(std::abs(block.at(j, 0) - want), 0.0, 1e-12) << j;
  }
  const CircuitOp back = make(3, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
    ASSERT_TRUE(tableState(b, reg, t).has_value());
    ASSERT_TRUE(tableState(b, reg, t, true).has_value());
  });
  EXPECT_NEAR(std::abs(simulate(back)->at(0, 0) - 1.0), 0.0, 1e-12);
}

// On no qubit (Range 1) the one value's sign is a global phase, which a control makes a phase; a sign
// not decided is a refusal, not a guess; a table longer than the register is refused.
TEST_F(GadgetsTest, TableStateSignsAndRefusals) {
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  for (const std::int64_t v : {-5, 5, 0}) {
    const CircuitOp c = make(1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      const CircuitBuilder::Controlled under(b, {Control{.qubit = reg[0], .value = true}});
      ASSERT_TRUE(tableState(b, {}, {x.number(math::Rational(v))}).has_value());
    });
    const Block block = *simulate(c);
    EXPECT_NEAR(std::abs(block.at(0, 0) - 1.0), 0.0, 1e-12);
    EXPECT_NEAR(std::abs(block.at(1, 1) - (v < 0 ? -1.0 : 1.0)), 0.0, 1e-12) << v;
  }
  math::Rational tiny(1);
  for (int k = 0; k < 400; ++k) {
    tiny = tiny * *math::Rational::fraction(math::Integer(1), math::Integer(10));
  }
  const math::XId unsure = x.sub(x.exp(x.number(tiny)), x.number(math::Rational(1))); // no ball tells it from 0
  make(1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
    const auto refused = tableState(b, reg, {x.number(math::Rational(1)), unsure});
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("not decided"), std::string::npos) << refused.error();
    const auto longer =
        tableState(b, reg, {x.number(math::Rational(1)), x.number(math::Rational(1)), x.number(math::Rational(1))});
    ASSERT_FALSE(longer.has_value());
    EXPECT_EQ(longer.error(), "a table of 3 values on 1 qubits");
  });
}

// Angles that cancel by their form are exact numbers, with no sum left for the decider to read through (walshAngles,
// many distinct values): θ_{j+32} = 2π − θ_j makes W[m] = 0 at every m ≠ 0 below 32 and W[0] = π; the others are the
// θ's transform, one defined value's calls. The work: the arena grows by a few nodes an angle (a call's, and the
// writer's turn question its balls answer: its quotient by 4π and its floor's argument, which the writer reads later),
// not by n·log₂ n butterflies nor n² terms, and scaling an angle (the counter's half, the writer's reduction) adds a
// node or two.
// A weight state's node angle is the multiple rπ its cosine names (the halves (1 ± cos(rπ))/2, whose difference is
// cos(rπ)), for every r = j/d with d = 2^k or 3·2^k up to the table's reach (one qubit: k ≤ 4) whose cosine is no
// rational: the candidates come from the cosine's ball and each is proved exactly, so none the denominators allow is
// missed.
TEST_F(GadgetsTest, AWeightStatesAngleIsTheMultipleOfPiItsCosineNames) {
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  const math::XId one = x.number(math::Rational(1));
  const math::XId half = x.number(*math::Rational::fraction(Integer(1), Integer(2)));
  std::size_t found = 0;
  for (const std::int64_t d : {4, 6, 8, 12, 16, 24, 48}) { // 2^k and 3·2^k, k ≤ 4
    for (std::int64_t j = 1; j < d; ++j) {
      const math::Rational r = *math::Rational::fraction(Integer(j), Integer(d));
      if (r.denominator() < Integer(4)) {
        continue; // a rational cosine: its halves are in proportion, a case of their own
      }
      const math::XId cosine = x.cos(x.mul(x.number(r), x.pi()));
      const std::vector<math::XId> weights{x.mul(half, x.add(one, cosine)), x.mul(half, x.sub(one, cosine))};
      const std::expected<TableAngles, std::string> angles = weightStateAngles(x, 1, weights);
      ASSERT_TRUE(angles.has_value()) << angles.error();
      EXPECT_EQ(angles->levels.front().front(), x.mul(x.number(r), x.pi())) << r.text();
      ++found;
    }
  }
  EXPECT_GT(found, 60U);
}

TEST_F(GadgetsTest, WalshAnglesThatCancelByTheirFormAreNumbers) {
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  const std::uint64_t n = 64;
  const std::uint64_t half = n / 2;
  std::vector<math::XId> thetas(n);
  for (std::uint64_t j = 0; j < half; ++j) {
    thetas[j] = x.acos(x.number(*math::Rational::fraction(Integer(static_cast<std::int64_t>(j) + 1), Integer(97))));
    thetas[j + half] = x.sub(x.mul(x.number(math::Rational(2)), x.pi()), thetas[j]);
  }
  const std::size_t before = x.size();
  const std::vector<math::XId> angles = walshAngles(x, thetas);
  EXPECT_LE(x.size() - before, 5 * n); // a few nodes an angle: no butterflies (6n here), no n² terms
  for (std::uint64_t i = 0; i < n; ++i) {
    const std::uint64_t m = i ^ (i >> 1U);
    double want = 0;
    for (std::uint64_t j = 0; j < n; ++j) {
      want += (std::popcount(j & m) % 2 == 0 ? 1.0 : -1.0) * x.approx(thetas[j]).real() / static_cast<double>(n);
    }
    EXPECT_NEAR(x.approx(angles[i]).real(), want, 1e-12) << i;
    if (m == 0) {
      EXPECT_EQ(x.multiple_of_pi(angles[i]), std::optional(math::Rational(1))) << i;
    } else if (m < half) {
      EXPECT_EQ(x.node(angles[i]).op, math::XOp::number) << i;
      EXPECT_EQ(x.is_zero(angles[i]), math::Truth::yes) << i;
    } else {
      EXPECT_EQ(x.node(angles[i]).op, math::XOp::call) << i;
    }
  }
  const std::size_t grown = x.size();
  for (const math::XId angle : angles) { // scaled and negated: no leaf of the sum is read
    static_cast<void>(x.mul(x.number(*math::Rational::fraction(Integer(1), Integer(2))), angle));
    static_cast<void>(x.sub(x.number(math::Rational(1)), angle));
  }
  EXPECT_LE(x.size() - grown, 4 * n);
}

// The exact transforms do not wrap (walshAngles, walshAnglesKnownByForm): one value at the coefficient −2^51 in each of
// n = 2^13 angles (the angles differ by a rational each) sums to −2^64 at W[0], which 64 bits would wrap to 0. The
// coefficients are integers of any size, so W[0] is its flat sum −2^51·arccos(1/3) + the rationals' mean, exactly, and
// every other W[m] the rationals' transform alone, a number.
TEST_F(GadgetsTest, TheIntegerTransformDoesNotWrapOnNegativeCoefficients) {
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  const std::uint64_t n = 8192;
  const math::XId a = x.acos(x.number(*math::Rational::fraction(Integer(1), Integer(3))));
  const math::Rational big = -math::Rational(math::power2(51));
  std::vector<math::XId> thetas(n);
  long double rationals = 0;
  for (std::uint64_t j = 0; j < n; ++j) {
    const math::Rational q = *math::Rational::fraction(Integer(static_cast<std::int64_t>(j)), Integer(7));
    thetas[j] = x.add(x.mul(x.number(big), a), x.number(q));
    rationals += static_cast<long double>(j) / 7.0L;
  }
  const std::vector<math::XId> angles = walshAngles(x, thetas);
  EXPECT_NE(x.node(angles[0]).op, math::XOp::number); // not the rationals alone
  math::Rational mean(0);
  for (std::uint64_t j = 0; j < n; ++j) {
    mean += *math::Rational::fraction(Integer(static_cast<std::int64_t>(j)), Integer(7 * static_cast<std::int64_t>(n)));
  }
  EXPECT_EQ(angles[0], x.add(x.mul(x.number(big), a), x.number(mean)));
  for (std::uint64_t i = 1; i < n; ++i) {
    EXPECT_EQ(x.node(angles[i]).op, math::XOp::number) << i;
  }
  const long double want =
      -std::ldexp(1.0L, 51) * static_cast<long double>(x.approx(a).real()) + rationals / static_cast<long double>(n);
  const long double got = static_cast<long double>(x.approx(angles[0]).real());
  EXPECT_LE(std::fabs(got - want), 1e-9L * std::fabs(want));
}

// Selection prices these angles with nothing spent and lowering reaches them after the loader's charge: the
// cancellation by form is a rule of n and the values alone, not of the meter, so the same angles come out whatever the
// budget. θ_{j+32} = 2π − θ_j: W[m] is 0 for 0 < m < 32 and π at 0, numbers, with the default budget and with one of
// 1,000 steps (a rule that spent or reserved would have declined, and left the transform's defined values).
TEST_F(GadgetsTest, TheCancellationByFormDoesNotDependOnTheBudget) {
  ASSERT_TRUE(
      mlir::succeeded(context_.getOrLoadDialect<MarbleDialect>()->setBudget(math::Budget{.compilation_steps = 1'000})));
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  const std::uint64_t n = 64;
  std::vector<math::XId> thetas(n);
  for (std::uint64_t j = 0; j < n / 2; ++j) {
    thetas[j] = x.acos(x.number(*math::Rational::fraction(Integer(static_cast<std::int64_t>(j) + 1), Integer(97))));
    thetas[j + n / 2] = x.sub(x.mul(x.number(math::Rational(2)), x.pi()), thetas[j]);
  }
  const std::vector<math::XId> angles = walshAngles(x, thetas);
  for (std::uint64_t i = 0; i < n; ++i) {
    const std::uint64_t m = i ^ (i >> 1U);
    if (m < n / 2) {
      EXPECT_EQ(x.node(angles[i]).op, m == 0 ? math::XOp::pi : math::XOp::number) << m;
    }
  }
}

// An angle that keeps only a few of the values (at most bit_width(n), the width the loader's charge allows an angle) is
// those terms: a complex diagonal's loader writes the angle's exact form beside its literal only where the text is
// short (arccos(1/3 * sqrt(3)) in marblec-complex.mlir). Each such angle equals the direct sum (x.equals yes) and has a
// short text; where more values survive (n = 64 and 64 different) the angle is the θ's transform as one defined value,
// a call, whose certified 250 digits are the direct sum's. The nodes made are at most n·(3·bit_width(n) + 3): a known
// angle's flat sum of at most bit_width(n) terms, π and a number, or a call and its index.
class WalshAnglesTest : public GadgetsTest {
protected:
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  math::XId arccos(std::int64_t p, std::int64_t q) {
    return x.acos(x.number(*math::Rational::fraction(Integer(p), Integer(q))));
  }
  math::XId twice(math::XId a) { return x.mul(x.number(math::Rational(2)), a); }
  // a defined value and the direct sum agree to this many certified digits
  static constexpr int kDigitsCompared = 250;
  // the angles, each checked against the direct sum, the nodes made within the bound; angle i is W[gray(i)]
  std::vector<math::XId> checked(const std::vector<math::XId> &thetas) {
    const std::uint64_t n = thetas.size();
    const std::size_t before = x.size();
    std::vector<math::XId> angles = walshAngles(x, thetas);
    EXPECT_LE(x.size() - before, n * (3 * std::bit_width(n) + 3)) << n;
    for (std::uint64_t i = 0; i < n; ++i) {
      const std::uint64_t m = i ^ (i >> 1U);
      std::vector<math::XId> direct;
      for (std::uint64_t j = 0; j < n; ++j) {
        const math::XId t = thetas[j];
        direct.push_back(std::popcount(j & m) % 2 == 0 ? t : x.mul(x.number(math::Rational(-1)), t));
      }
      const math::XId flat =
          x.mul(x.number(*math::Rational::fraction(Integer(1), Integer(static_cast<std::int64_t>(n)))), x.add(direct));
      if (x.node(angles[i]).op == math::XOp::call) { // both sides certified, and equal
        const std::string digits = x.decimal(angles[i], kDigitsCompared);
        EXPECT_NE(digits, "unknown") << n << " " << i;
        EXPECT_EQ(digits, x.decimal(flat, kDigitsCompared)) << n << " " << i;
      } else {
        EXPECT_EQ(x.equals(angles[i], flat), math::Truth::yes) << n << " " << i;
      }
    }
    return angles;
  }
};

TEST_F(WalshAnglesTest, AnAngleOfFewValuesIsThoseTermsAndOfManyTheTransformsValue) {
  // a three-value loader over four codes, the padding last (the complex diagonal's)
  const std::vector<math::XId> few = {twice(arccos(1, 3)), twice(arccos(2, 5)), twice(arccos(2, 5)), x.pi()};
  for (const math::XId angle : checked(few)) {
    EXPECT_LE(x.text(angle).size(), kQasmCommentChars) << x.text(angle);
    EXPECT_NE(x.node(angle).op, math::XOp::call) << x.text(angle);
  }
  std::vector<math::XId> many;
  many.reserve(64);
  for (std::int64_t j = 0; j < 64; ++j) {
    many.push_back(twice(arccos(j + 1, 101)));
  }
  const std::vector<math::XId> angles = checked(many);
  EXPECT_EQ(x.node(angles[0]).op, math::XOp::call) << "W[0], the mean of 64 different values";
}

// Both in one call: θ_j = a_j and θ_{j+32} = a_j + c over 64 codes, so W[32] = −c/2 keeps c alone (its flat term) while
// the others keep the a_j (the transform's defined value).
TEST_F(WalshAnglesTest, FewAndManyInOneLoader) {
  const math::XId c = twice(arccos(1, 7));
  std::vector<math::XId> thetas(64);
  for (std::int64_t j = 0; j < 32; ++j) {
    thetas[j] = twice(arccos(j + 1, 101));
    thetas[j + 32] = x.add(thetas[j], c);
  }
  const std::vector<math::XId> angles = checked(thetas);
  const std::uint64_t at = 63; // the angle i whose W is W[32]: gray(63) = 63 ^ 31 = 32
  ASSERT_EQ(at ^ (at >> 1U), 32U);
  EXPECT_NE(x.node(angles[at]).op, math::XOp::call) << x.text(angles[at]);
  EXPECT_EQ(x.equals(angles[at], x.mul(x.number(*math::Rational::fraction(Integer(-1), Integer(2))), c)),
            math::Truth::yes);
  EXPECT_EQ(x.node(angles[0]).op, math::XOp::call) << "W[0] keeps the 32 values a_j";
}

// Values of one shape survive together (GadgetsWalshForms.cpp): a mirror image's values θ_j = θ_{n−1−j} cancel in
// every W[m] with popcount(m) odd, a block's (eight codes to a value) in every W[m] with m mod 8 ≠ 0. Those angles are
// the number 0 exactly, each found by the one transform of its shape; every other keeps more than bit_width(n) values
// and is the transform's defined value.
TEST_F(WalshAnglesTest, ValuesOfOneShapeCancelTogether) {
  std::vector<math::XId> mirror(64);
  std::vector<math::XId> blocks(64);
  for (std::int64_t j = 0; j < 64; ++j) {
    mirror[j] = twice(arccos(1, std::min(j, 63 - j) + 3));
    blocks[j] = twice(arccos(1, (j / 8) + 3)); // arccos(1/3) to arccos(1/10): eight values, no multiple of π
  }
  const auto zeroWhere = [&](const std::vector<math::XId> &thetas, bool (*cancels)(std::uint64_t)) {
    const std::vector<math::XId> angles = checked(thetas);
    for (std::uint64_t i = 0; i < 64; ++i) {
      const std::uint64_t m = i ^ (i >> 1U);
      if (cancels(m)) {
        EXPECT_EQ(x.rational(angles[i]), std::optional(math::Rational(0))) << m;
      } else {
        EXPECT_EQ(x.node(angles[i]).op, math::XOp::call) << m;
      }
    }
  };
  zeroWhere(mirror, [](std::uint64_t m) { return std::popcount(m) % 2 == 1; });
  zeroWhere(blocks, [](std::uint64_t m) { return m % 8 != 0; });
}

// The boundary: 7 values (bit_width(64)) at every angle keep their flat sums; an 8th, at the last code, makes W[0] (the
// mean, in which every value survives) the transform's defined value.
TEST_F(WalshAnglesTest, AtMostBitWidthValuesStayFlat) {
  for (const std::int64_t values : {7, 8}) {
    std::vector<math::XId> thetas;
    thetas.reserve(64);
    for (std::int64_t j = 0; j < 64; ++j) {
      thetas.push_back(twice(arccos(values == 8 && j == 63 ? 8 : (j % 7) + 1, 101)));
    }
    const std::vector<math::XId> angles = checked(thetas);
    EXPECT_EQ(x.node(angles[0]).op == math::XOp::call, values == 8) << values << " values: " << x.text(angles[0]);
  }
}

} // namespace
} // namespace marble::circuit

namespace marble::circuit {
namespace {

// The neighboring valid widths and constants are simulated above. A bad operand must leave
// the builder usable by its caller, with no gates written by the rejected operation.
struct RejectedOperands {
  std::string name;
  std::string_view subject;
  void (*write)(CircuitBuilder &, llvm::ArrayRef<Qubit>, Qubit);
  unsigned registerWidth = 3;
};

class InvalidGadgetOperands : public GadgetsTest, public ::testing::WithParamInterface<RejectedOperands> {};

TEST_P(InvalidGadgetOperands, RejectsBeforeWriting) {
  const RejectedOperands &check = GetParam();
  make(check.registerWidth + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
    check.write(b, reg.drop_back(), reg.back());
    ASSERT_TRUE(b.failure().has_value());
    EXPECT_EQ(b.failure()->code, math::ErrorCode::internal);
    EXPECT_NE(b.failure()->message.find(check.subject), std::string::npos) << b.failure()->message;
    EXPECT_TRUE(llvm::hasSingleElement(b.circuit().getBody().front()));
  });
  const auto fresh = simulate(make(1, [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) { b.x(reg.front()); }));
  ASSERT_TRUE(fresh.has_value());
  EXPECT_EQ(images(*fresh), (std::vector<std::int64_t>{1, 0}));
}

const auto kRejectedOperands = std::to_array<RejectedOperands>({
    {.name = "zeroThreshold",
     .subject = "positive threshold",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit target) { compareAtLeast(b, reg, Integer(0), target); }},
    {.name = "largeThreshold",
     .subject = "positive threshold",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit target) { compareAtLeast(b, reg, Integer(8), target); }},
    {.name = "uniformWidth",
     .subject = "Loading 9 values needs 4 qubits",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit) { uniform(b, reg, Integer(9)); }},
    {.name = "geometricWidth",
     .subject = "Loading 9 values needs 4 qubits",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit) { geometric(b, reg, Integer(9), b.exact().number(math::Rational(2))); }},
    {.name = "angleCount",
     .subject = "3 controls needs 2^3 angles",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit target) { multiplexedRy(b, reg, target, {b.exact().pi()}); }},
    {.name = "rotationControlLimit",
     .subject = "64 controls needs 2^64 angles",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit target) { multiplexedRy(b, reg, target, {b.exact().pi()}); },
     .registerWidth = 64},
    {.name = "compareWidths",
     .subject = "Register comparison needs equal widths",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit target) { compareAtLeast(b, reg, reg.drop_back(), target); }},
    {.name = "adderWidths",
     .subject = "Register addition needs equal widths",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit) { addRegister(b, reg, reg.drop_back()); }},
    {.name = "evenMultiplier",
     .subject = "odd multiplier",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit) { multiplyOdd(b, reg, Integer(2)); }},
    {.name = "modularConstant",
     .subject = "0 < k < M",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit) { (void)addConstantModulo(b, reg, Integer(4), Integer(3), false); }},
    {.name = "powerOfTwoModulus",
     .subject = "non-power-of-two modulus",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit) { (void)addConstantModulo(b, reg, Integer(3), Integer(4), false); }},
    {.name = "modulus",
     .subject = "constant modulo 1 needs a modulus of at least 2",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit) { addConstantModulus(b, reg, Integer(1), Integer(1)); }},
    {.name = "powerWidth",
     .subject = "Addition modulo 4 needs 2 qubits",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit) { addConstantModulus(b, reg, Integer(1), Integer(4)); }},
    {.name = "modulusWidth",
     .subject = "Addition modulo 11 needs at least 4 qubits",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit) { addConstantModulus(b, reg, Integer(1), Integer(11)); }},
    {.name = "multiplyWidth",
     .subject = "4 qubits or more",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit) { multiplyInPlace(b, reg, Integer(3), Integer(11)); }},
    {.name = "multiplyTrivialModulus",
     .subject = "modulo 1 needs a modulus of at least 2",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit) { multiplyInPlace(b, reg, Integer(3), Integer(1)); }},
    {.name = "multiplyPowerWidth",
     .subject = "2 qubits exactly",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit) { multiplyInPlace(b, reg, Integer(3), Integer(4)); }},
    {.name = "nonunit",
     .subject = "needs gcd 1",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit) { multiplyInPlace(b, reg, Integer(3), Integer(6)); }},
});

INSTANTIATE_TEST_SUITE_P(Arithmetic, InvalidGadgetOperands, ::testing::ValuesIn(kRejectedOperands),
                         [](const ::testing::TestParamInfo<RejectedOperands> &info) { return info.param.name; });

// The digit iteration's and the sweep's operands (iterate, sweep; their valid neighbours are simulated in
// SweepTest.cpp): no controls in force, each digit nonempty and as wide as its extent, and the sweep's positions and
// window on its system. A sweep's register is its four system qubits, then its anchor's.
constexpr std::size_t kSweepSystem = 4;

Digit digitOn(llvm::ArrayRef<Qubit> reg, std::uint64_t extent) {
  return Digit{.reg = std::vector<Qubit>(reg.begin(), reg.end()), .extent = extent};
}

void iterateOver(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit ctl, std::uint64_t extent) {
  iterate(b, {digitOn(reg, extent)}, Control{.qubit = ctl, .value = true}, [](std::uint64_t, Control) {});
}

void sweepOver(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit ctl, Sweep s, std::uint64_t extent) {
  s.anchor = {digitOn(reg.drop_front(kSweepSystem), extent)};
  sweep(b, reg.take_front(kSweepSystem), Control{.qubit = ctl, .value = true}, s);
}

const auto kRejectedIterations = std::to_array<RejectedOperands>({
    {.name = "iterateUnderControls",
     .subject = "A digit iteration needs 0 outer controls, received 1",
     .write =
         [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit target) {
           const CircuitBuilder::Controlled under(b, {Control{.qubit = target, .value = true}});
           iterateOver(b, reg.drop_front(), reg.front(), 2);
         }},
    {.name = "iterateEmptyDigit",
     .subject = "A digit with extent 0 must be nonempty and fit its 3 qubits",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit target) { iterateOver(b, reg, target, 0); }},
    {.name = "iterateNarrowDigit",
     .subject = "A digit with extent 9 must be nonempty and fit its 3 qubits",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit target) { iterateOver(b, reg, target, 9); }},
    {.name = "iterateWithNodesNarrowDigit",
     .subject = "A digit with extent 9 must be nonempty and fit its 3 qubits",
     .write =
         [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit target) {
           iterate(
               b, {digitOn(reg, 9)}, Control{.qubit = target, .value = true},
               [](std::size_t, std::uint64_t, Control, bool) {}, [](std::uint64_t, Control) {});
         }},
    {.name = "sweepUnderControls",
     .subject = "A sweep needs 0 outer controls, received 1",
     .write =
         [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit target) {
           const CircuitBuilder::Controlled under(b, {Control{.qubit = reg.back(), .value = true}});
           sweepOver(b, reg.drop_back(), target, Sweep{.core = {SweepOp{.offset = 0, .gate = Mono::Z}}}, 2);
         },
     .registerWidth = 7},
    {.name = "sweepNarrowAnchor",
     .subject = "A digit with extent 9 must be nonempty and fit its 2 qubits",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit target) { sweepOver(b, reg, target, Sweep{.core = {SweepOp{.gate = Mono::Z}}}, 9); },
     .registerWidth = 6},
    {.name = "sweepNoStride",
     .subject = "A sweep needs a stride of at least 1, received 0",
     .write =
         [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit target) {
           sweepOver(b, reg, target, Sweep{.core = {SweepOp{.gate = Mono::Z}}, .stride = 0}, 2);
         },
     .registerWidth = 5},
    {.name = "sweepMorePositionsThanSystem",
     .subject = "A sweep's positions must fit its 4 system qubits, received 1 so far times an extent of 8",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit target) { sweepOver(b, reg, target, Sweep{.core = {SweepOp{.gate = Mono::Z}}}, 8); },
     .registerWidth = 7},
    {.name = "sweepAnchorPastSystem",
     .subject =
         "A sweep from qubit 3 with stride 1 over 2 positions, reaching 0 qubits past each, needs more than its 4",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit target) { sweepOver(b, reg, target, Sweep{.base = 3, .core = {SweepOp{.gate = Mono::Z}}}, 2); },
     .registerWidth = 5},
    {.name = "sweepStridePastSystem",
     .subject =
         "A sweep from qubit 0 with stride 4 over 2 positions, reaching 0 qubits past each, needs more than its 4",
     .write =
         [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit target) {
           sweepOver(b, reg, target, Sweep{.core = {SweepOp{.gate = Mono::Z}}, .stride = 4}, 2);
         },
     .registerWidth = 5},
    // stride 2^63 over 3 positions: stride·(positions − 1) is 0 mod 2^64, a window the unchecked sum let through
    {.name = "sweepStrideWrapsPast64Bits",
     .subject = "A sweep from qubit 0 with stride 9223372036854775808 over 3 positions, reaching 0 qubits past each, "
                "needs more than its 4",
     .write =
         [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit target) {
           sweepOver(b, reg, target, Sweep{.core = {SweepOp{.gate = Mono::Z}}, .stride = std::uint64_t{1} << 63U}, 3);
         },
     .registerWidth = 6},
    // a base at the system's size: without its own check the window's other bounds wrap around and pass
    {.name = "sweepBaseAtTheSystemSize",
     .subject =
         "A sweep from qubit 4 with stride 1 over 1 positions, reaching 0 qubits past each, needs more than its 4",
     .write = [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                 Qubit target) { sweepOver(b, reg, target, Sweep{.base = 4, .core = {SweepOp{.gate = Mono::Z}}}, 1); },
     .registerWidth = 4},
    {.name = "sweepWindowPastSystem",
     .subject =
         "A sweep from qubit 0 with stride 1 over 2 positions, reaching 3 qubits past each, needs more than its 4",
     .write =
         [](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, Qubit target) {
           sweepOver(b, reg, target, Sweep{.core = {SweepOp{.offset = 3, .gate = Mono::Z}}}, 2);
         },
     .registerWidth = 5},
});

INSTANTIATE_TEST_SUITE_P(Iteration, InvalidGadgetOperands, ::testing::ValuesIn(kRejectedIterations),
                         [](const ::testing::TestParamInfo<RejectedOperands> &info) { return info.param.name; });

// Three anchor digits of 2^22 positions each, 2^66 in all: the product is checked before it is formed, so that it
// never wraps around to a small number of positions that would pass the window's check (and leave 2^66 leaves to
// visit).
TEST_F(GadgetsTest, ASweepsPositionsAreCheckedBeforeTheyOverflow) {
  constexpr std::uint64_t kDigitBits = 23;
  make(kSweepSystem + (3 * kDigitBits) + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
    Sweep s{.core = {SweepOp{.gate = Mono::Z}}};
    for (std::size_t k = 0; k < 3; ++k) {
      s.anchor.push_back(digitOn(reg.slice(kSweepSystem + (k * kDigitBits), kDigitBits), std::uint64_t{1} << 22U));
    }
    sweep(b, reg.take_front(kSweepSystem), Control{.qubit = reg.back(), .value = true}, s);
    ASSERT_TRUE(b.failure().has_value());
    EXPECT_NE(b.failure()->message.find("must fit its 4 system qubits"), std::string::npos) << b.failure()->message;
    EXPECT_TRUE(llvm::hasSingleElement(b.circuit().getBody().front()));
  });
}

// flag ⊕= [x = k] on no qubit is [k = 0]; a k outside [0, 2^w) equals no x.
TEST_F(GadgetsTest, EqualsAtTheEdges) {
  for (const std::int64_t k : {0, 1, -1}) {
    const CircuitOp c =
        make(1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) { equals(b, {}, Integer(k), reg[0]); });
    EXPECT_EQ(images(*simulate(c)), (k == 0 ? std::vector<std::int64_t>{1, 0} : std::vector<std::int64_t>{0, 1})) << k;
  }
  const CircuitOp past = make(
      3, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) { equals(b, reg.drop_back(), Integer(4), reg.back()); });
  EXPECT_EQ(images(*simulate(past)), (std::vector<std::int64_t>{0, 1, 2, 3, 4, 5, 6, 7}));
}

} // namespace
} // namespace marble::circuit
