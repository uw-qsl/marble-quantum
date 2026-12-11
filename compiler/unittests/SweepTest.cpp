// Unary iteration and anchored sweeps (Gadgets.h): the seven families on five
// qubits, exact on every basis state (ctl and anchor included), its negative controls, products of two anchors, and
// the iteration's visits and ANDs at every extent, and its nodes above the last digit.

#include <bit>
#include <complex>
#include <functional>

#include "GadgetsFixture.h"

namespace marble::circuit {
namespace {

using Cx = std::complex<double>;
using Mat = std::vector<std::vector<Cx>>;

constexpr unsigned kSystem = 5;
constexpr unsigned kAnchorBits = 3;

Mat gate(Mono g) {
  const Cx i(0, 1);
  switch (g) {
  case Mono::X:
    return {{0, 1}, {1, 0}};
  case Mono::Y:
    return {{0, -i}, {i, 0}};
  case Mono::Z:
    return {{1, 0}, {0, -1}};
  case Mono::S:
    return {{1, 0}, {0, i}};
  case Mono::Sd:
    return {{1, 0}, {0, -i}};
  case Mono::I:
    break;
  }
  return {{1, 0}, {0, 1}};
}

// Qubit 0 the least significant bit: the Kronecker product of the factors, the last the highest.
Mat kronAll(const std::vector<Mat> &factors) {
  Mat out{{1}};
  for (const Mat &f : factors) {
    Mat next(out.size() * 2, std::vector<Cx>(out.size() * 2));
    for (std::size_t r = 0; r < out.size(); ++r) {
      for (std::size_t c = 0; c < out.size(); ++c) {
        for (std::size_t a = 0; a < 2; ++a) {
          for (std::size_t d = 0; d < 2; ++d) {
            next[r + (a * out.size())][c + (d * out.size())] = out[r][c] * f[a][d];
          }
        }
      }
    }
    out = std::move(next);
  }
  return out;
}

// a·b on one qubit
Mat times(const Mat &a, const Mat &b) {
  Mat out(2, std::vector<Cx>(2));
  for (std::size_t r = 0; r < 2; ++r) {
    for (std::size_t c = 0; c < 2; ++c) {
      out[r][c] = (a[r][0] * b[0][c]) + (a[r][1] * b[1][c]);
    }
  }
  return out;
}

// B(a): before on every qubit under a, the window's gates (I elsewhere in it) from a, applied in order where several
// are on one qubit, after on the qubits past it (a at any stride: the qubits between positions are past or under it)
Mat expected(unsigned a, const Sweep &s, std::uint64_t window) {
  std::vector<Mat> factors;
  for (unsigned k = 0; k < kSystem; ++k) {
    Mat m = gate(k < a ? s.before : Mono::I);
    if (k > a + window) {
      m = gate(s.after);
    }
    bool first = true;
    for (const SweepOp &op : s.core) {
      if (k == a + op.offset) {
        m = first ? gate(op.gate) : times(gate(op.gate), m);
        first = false;
      }
    }
    factors.push_back(m);
  }
  return kronAll(factors);
}

class SweepTest : public GadgetsTest {
protected:
  // How many (ctl, anchor) columns of the whole circuit differ from B(a) (the identity where ctl is 0), the anchor at
  // base + stride·p for every position p whose window fits.
  std::size_t mismatches(const Sweep &s, std::uint64_t window) {
    Sweep in = s;
    const std::uint64_t positions = ((kSystem - 1 - window - s.base) / s.stride) + 1;
    const CircuitOp c = make(kSystem + kAnchorBits + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      in.anchor = {Digit{.reg = {reg.begin() + kSystem, reg.begin() + kSystem + kAnchorBits}, .extent = positions}};
      sweep(b, reg.take_front(kSystem), Control{.qubit = reg[kSystem + kAnchorBits], .value = true}, in);
    });
    std::vector<std::uint64_t> columns;
    for (std::uint64_t ctl = 0; ctl < 2; ++ctl) {
      for (std::uint64_t a = 0; a < positions; ++a) {
        for (std::uint64_t j = 0; j < (1U << kSystem); ++j) {
          columns.push_back(j | (a << kSystem) | (ctl << (kSystem + kAnchorBits)));
        }
      }
    }
    const std::expected<Block, std::string> block = simulate(c, columns);
    EXPECT_TRUE(block.has_value()) << (block ? "" : block.error());
    if (!block) {
      return 1;
    }
    std::size_t bad = 0;
    for (std::uint64_t ctl = 0; ctl < 2; ++ctl) {
      for (std::uint64_t a = 0; a < positions; ++a) {
        const Mat want = ctl == 1 ? expected(static_cast<unsigned>(s.base + (s.stride * a)), s, window)
                                  : kronAll(std::vector<Mat>(kSystem, gate(Mono::I)));
        for (std::uint64_t j = 0; j < (1U << kSystem); ++j) {
          const std::uint64_t col = j | (a << kSystem) | (ctl << (kSystem + kAnchorBits));
          for (std::uint64_t r = 0; r < block->rows; ++r) {
            const Cx w = (r >> kSystem) == (col >> kSystem) ? want[r & ((1U << kSystem) - 1)][j] : 0.0;
            bad += std::abs(block->at(r, col) - w) > 1e-12 ? 1 : 0;
          }
        }
      }
    }
    return bad;
  }
};

SweepOp op(std::uint64_t offset, Mono g) { return SweepOp{.offset = offset, .gate = g}; }

Sweep family(Mono before, std::vector<SweepOp> core, Mono after) {
  return Sweep{.anchor = {}, .base = 0, .core = std::move(core), .before = before, .after = after, .correct = true};
}

// The seven families, each exact on every basis state of the system, the anchor and the control.
TEST_F(SweepTest, SevenFamiliesAreExact) {
  using M = Mono;
  EXPECT_EQ(mismatches(family(M::Z, {op(0, M::X)}, M::I), 0), 0U) << "JW Majorana Z..Z X_a";
  EXPECT_EQ(mismatches(family(M::Z, {op(0, M::Y)}, M::I), 0), 0U) << "JW Majorana Z..Z Y_a";
  EXPECT_EQ(mismatches(family(M::Z, {op(0, M::I)}, M::I), 0), 0U) << "prefix parity";
  EXPECT_EQ(mismatches(family(M::I, {op(0, M::X)}, M::Z), 0), 0U) << "suffix string";
  EXPECT_EQ(mismatches(family(M::Z, {op(0, M::X), op(1, M::Y)}, M::Z), 1), 0U) << "two tails, window core";
  EXPECT_EQ(mismatches(family(M::I, {op(0, M::Z), op(1, M::Z)}, M::I), 1), 0U) << "local piece, no tails";
  EXPECT_EQ(mismatches(family(M::S, {op(0, M::X)}, M::S), 0), 0U) << "non-Clifford tails";
}

// At a stride of 2 and 3 (the qubits between positions taking the tail of their side, the window reaching into them),
// and from a base above 0, each exact on every basis state.
TEST_F(SweepTest, AStrideReachesEveryQubitOnce) {
  using M = Mono;
  const auto strided = [](Sweep s, std::uint64_t stride, std::uint64_t base) {
    s.stride = stride;
    s.base = base;
    return s;
  };
  for (const std::uint64_t stride : {2, 3}) {
    for (const std::uint64_t base : {0, 1}) {
      EXPECT_EQ(mismatches(strided(family(M::Z, {op(0, M::X)}, M::I), stride, base), 0), 0U)
          << "JW Majorana, " << stride;
      EXPECT_EQ(mismatches(strided(family(M::Z, {op(0, M::I)}, M::I), stride, base), 0), 0U) << "parity, " << stride;
      EXPECT_EQ(mismatches(strided(family(M::Z, {op(0, M::X), op(1, M::Y)}, M::Z), stride, base), 1), 0U)
          << "two tails, window core into the gap, " << stride;
      EXPECT_EQ(mismatches(strided(family(M::S, {op(0, M::X)}, M::S), stride, base), 0), 0U)
          << "non-Clifford tails, " << stride;
    }
  }
}

// Two gates on one window qubit beside a tail after the anchor: R⁻¹ once on the qubit, after its last gate, on the
// anchor's qubit and on one past it.
TEST_F(SweepTest, TwoGatesOnOneQubit) {
  using M = Mono;
  EXPECT_EQ(mismatches(family(M::I, {op(0, M::X), op(0, M::Z)}, M::X), 0), 0U) << "X then Z on the anchor, X after";
  EXPECT_EQ(mismatches(family(M::Z, {op(0, M::Y), op(0, M::S)}, M::Z), 0), 0U) << "Y then S, Z both sides";
  EXPECT_EQ(mismatches(family(M::I, {op(1, M::X), op(0, M::Y), op(1, M::Z)}, M::S), 1), 0U) << "past the anchor";
  EXPECT_EQ(mismatches(family(M::S, {op(0, M::X), op(0, M::X)}, M::Sd), 0), 0U) << "a cancelling pair";
}

// Without W′ = R⁻¹·W on the window the sweep is wrong wherever R is not I: the check has teeth.
TEST_F(SweepTest, NegativeControlsFail) {
  using M = Mono;
  Sweep a = family(M::Z, {op(0, M::X), op(1, M::Y)}, M::Z);
  a.correct = false;
  EXPECT_GT(mismatches(a, 1), 0U);
  Sweep b = family(M::I, {op(0, M::X)}, M::Z);
  b.correct = false;
  EXPECT_GT(mismatches(b, 0), 0U);
}

// Unary iteration over one digit: every position once, its flag the control [register = p] ∧ ctl, and extent − 1 ANDs
// at every extent (checked by count alone past what a simulation holds).
TEST_F(SweepTest, IterationVisitsEachPositionOnce) {
  for (std::uint64_t e = 1; e <= 8; ++e) {
    const unsigned w = e == 1 ? 0 : std::bit_width(e - 1);
    const CircuitOp c = make(w + 1 + static_cast<unsigned>(e), [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      const Digit d{.reg = {reg.begin(), reg.begin() + w}, .extent = e};
      iterate(b, {d}, Control{.qubit = reg[w], .value = true},
              [&](std::uint64_t p, Control flag) { b.x(reg[w + 1 + p], {flag}); });
    });
    std::vector<std::uint64_t> columns;
    for (std::uint64_t a = 0; a < e; ++a) {
      for (std::uint64_t ctl = 0; ctl < 2; ++ctl) {
        columns.push_back(a | (ctl << w));
      }
    }
    const std::expected<Block, std::string> block = simulate(c, columns);
    ASSERT_TRUE(block.has_value()) << block.error();
    for (std::uint64_t a = 0; a < e; ++a) {
      for (std::uint64_t ctl = 0; ctl < 2; ++ctl) {
        const std::uint64_t in = a | (ctl << w);
        const std::uint64_t out = in | (ctl == 1 ? std::uint64_t{1} << (w + 1 + a) : 0);
        EXPECT_NEAR(std::abs(block->at(out, in)), 1.0, 1e-12) << "e=" << e << " a=" << a << " ctl=" << ctl;
      }
    }
  }
  for (std::uint64_t e = 1; e <= 130; ++e) {
    const unsigned w = e == 1 ? 0 : std::bit_width(e - 1);
    const CircuitOp c = make(w + 2, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      const Digit d{.reg = {reg.begin(), reg.begin() + w}, .extent = e};
      iterate(b, {d}, Control{.qubit = reg[w], .value = true},
              [&](std::uint64_t, Control flag) { b.x(reg[w + 1], {flag}); });
    });
    EXPECT_EQ(count(c).ands, e - 1) << "e=" << e;
  }
}

// Several digits, the first highest: p = (d₀·e₁ + d₁)·e₂ + d₂ in increasing order, Π e − 1 ANDs.
TEST_F(SweepTest, IterationOverDigits) {
  const std::vector<std::vector<std::uint64_t>> shapes{{3, 5}, {2, 2, 3}, {4, 1, 3}, {7, 2}};
  for (const std::vector<std::uint64_t> &extents : shapes) {
    unsigned total = 0;
    std::uint64_t positions = 1;
    for (const std::uint64_t e : extents) {
      total += e == 1 ? 0 : static_cast<unsigned>(std::bit_width(e - 1));
      positions *= e;
    }
    std::vector<std::uint64_t> seen;
    const CircuitOp c = make(total + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
      std::vector<Digit> digits;
      unsigned at = 0;
      for (const std::uint64_t e : extents) {
        const unsigned w = e == 1 ? 0 : static_cast<unsigned>(std::bit_width(e - 1));
        digits.push_back(Digit{.reg = {reg.begin() + at, reg.begin() + at + w}, .extent = e});
        at += w;
      }
      iterate(b, digits, Control{.qubit = reg[total], .value = true}, [&](std::uint64_t p, Control flag) {
        seen.push_back(p);
        b.x(reg[0], {flag}); // marks the visit, so that the flag is exercised
      });
    });
    ASSERT_EQ(seen.size(), positions);
    for (std::uint64_t p = 0; p < positions; ++p) {
      EXPECT_EQ(seen[p], p);
    }
    EXPECT_EQ(count(c).ands, positions - 1);
  }
}

TEST_F(SweepTest, KnownEmptyLeavesLeaveTheOtherFlagsUnchanged) {
  for (const std::uint64_t extent : {1U, 2U, 3U, 4U, 7U}) {
    for (const bool odd : {false, true}) {
      const unsigned width = std::bit_width(extent - 1);
      const auto enabled = [odd](std::uint64_t digit) { return (digit % 2 == 1) == odd; };
      llvm::SmallVector<std::uint64_t> active;
      for (std::uint64_t position = 0; position < extent; ++position) {
        if (enabled(position)) {
          active.push_back(position);
        }
      }
      const auto circuit = [&](bool skip, std::vector<std::uint64_t> &visited) {
        return make(width + 2, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
          const Digit digit{.reg = reg.take_front(width),
                            .extent = extent,
                            .activeValues = skip ? std::optional(llvm::ArrayRef(active)) : std::nullopt};
          const Control control{.qubit = reg[width], .value = true};
          iterate(b, {digit}, control, [&](std::uint64_t value, Control flag) {
            visited.push_back(value);
            if (enabled(value)) {
              b.x(reg.back(), {flag});
            }
          });
        });
      };
      std::vector<std::uint64_t> all;
      std::vector<std::uint64_t> writing;
      const auto before = circuit(false, all);
      const auto after = circuit(true, writing);
      std::erase_if(all, [&](std::uint64_t position) { return !enabled(position); });
      EXPECT_EQ(writing, all);
      EXPECT_LE(count(after).gates, count(before).gates);
      const auto expected = simulate(before);
      const auto actual = simulate(after);
      ASSERT_TRUE(expected.has_value()) << expected.error();
      ASSERT_TRUE(actual.has_value()) << actual.error();
      EXPECT_EQ(images(*actual), images(*expected));
    }
  }
}

// The nodes above the last digit: a gate at depth 1 runs once per value of the first digit, under [it reads that
// value] ∧ ctl, and one at depth 0 once under ctl; the visits are those of every node, before and after its subtree,
// and the ANDs are still Π e − 1.
TEST_F(SweepTest, IterationNodesAboveTheLastDigit) {
  for (const std::vector<std::uint64_t> &extents : std::vector<std::vector<std::uint64_t>>{{3, 2}, {2, 3}, {5, 1}}) {
    const unsigned w0 = std::bit_width(extents[0] - 1);
    const unsigned w1 = extents[1] == 1 ? 0 : static_cast<unsigned>(std::bit_width(extents[1] - 1));
    const unsigned ctlBit = w0 + w1;
    const unsigned zBit = ctlBit + 1;
    const unsigned targets = zBit + 1; // one target qubit per value of the first digit
    std::vector<std::pair<std::size_t, bool>> visits;
    const CircuitOp c =
        make(targets + static_cast<unsigned>(extents[0]), [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
          b.retainInversePairsForCount(); // count the tree before dropping the unused flags
          const std::vector<Digit> digits{Digit{.reg = {reg.begin(), reg.begin() + w0}, .extent = extents[0]},
                                          Digit{.reg = {reg.begin() + w0, reg.begin() + ctlBit}, .extent = extents[1]}};
          iterate(
              b, digits, Control{.qubit = reg[ctlBit], .value = true},
              [&](std::size_t depth, std::uint64_t prefix, Control flag, bool after) {
                visits.emplace_back(depth, after);
                if (depth == 1 && !after) {
                  b.x(reg[targets + prefix], {flag});
                }
                if (depth == 0 && after) {
                  b.x(reg[zBit], {flag});
                }
              },
              [](std::uint64_t, Control) {});
        });
    EXPECT_EQ(visits.size(), 2 * (1 + extents[0]));
    EXPECT_EQ(count(c).ands, (extents[0] * extents[1]) - 1);
    std::vector<std::uint64_t> columns;
    for (std::uint64_t digit0 = 0; digit0 < extents[0]; ++digit0) {
      for (std::uint64_t digit1 = 0; digit1 < extents[1]; ++digit1) {
        for (std::uint64_t ctl = 0; ctl < 2; ++ctl) {
          columns.push_back(digit0 | (digit1 << w0) | (ctl << ctlBit));
        }
      }
    }
    const std::expected<Block, std::string> block = simulate(c, columns);
    ASSERT_TRUE(block.has_value()) << block.error();
    for (const std::uint64_t in : columns) {
      const std::uint64_t digit0 = in & ((std::uint64_t{1} << w0) - 1);
      const bool on = ((in >> ctlBit) & 1U) != 0;
      const std::uint64_t out = in | (on ? (std::uint64_t{1} << (targets + digit0)) | (std::uint64_t{1} << zBit) : 0);
      EXPECT_NEAR(std::abs(block->at(out, in)), 1.0, 1e-12) << "in " << in;
    }
  }
}

// Three digits, a gate after the deeper nodes at depth 2 and one before them at depth 1: each runs once per value of
// its prefix under [it reads that prefix] ∧ ctl; and a node's gate before a leaf's on the same qubit runs first (S then
// X maps |1⟩ to i|0⟩, X then S would map it to |0⟩).
TEST_F(SweepTest, IterationNodesAtEveryDepth) {
  const std::vector<std::uint64_t> extents{2, 3, 2};
  const unsigned w0 = 1;
  const unsigned w1 = 2;
  const unsigned w2 = 1;
  const unsigned ctlBit = w0 + w1 + w2;
  const unsigned q = ctlBit + 1;      // the qubit a node and the leaves share
  const unsigned depth2 = q + 1;      // one target per prefix of two digits (6)
  const unsigned depth1 = depth2 + 6; // one per value of the first digit (2)
  const CircuitOp c = make(depth1 + 2, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
    const std::vector<Digit> digits{Digit{.reg = {reg.begin(), reg.begin() + w0}, .extent = extents[0]},
                                    Digit{.reg = {reg.begin() + w0, reg.begin() + w0 + w1}, .extent = extents[1]},
                                    Digit{.reg = {reg.begin() + w0 + w1, reg.begin() + ctlBit}, .extent = extents[2]}};
    iterate(
        b, digits, Control{.qubit = reg[ctlBit], .value = true},
        [&](std::size_t depth, std::uint64_t prefix, Control flag, bool after) {
          if (depth == 2 && after) {
            b.x(reg[depth2 + prefix], {flag});
          }
          if (depth == 1 && !after) {
            b.x(reg[depth1 + prefix], {flag});
            b.s(reg[q], {flag});
          }
        },
        [&](std::uint64_t, Control flag) { b.x(reg[q], {flag}); });
  });
  EXPECT_EQ(count(c).ands, (2 * 3 * 2) - 1);
  std::vector<std::uint64_t> columns;
  for (std::uint64_t digit0 = 0; digit0 < 2; ++digit0) {
    for (std::uint64_t digit1 = 0; digit1 < 3; ++digit1) {
      for (std::uint64_t d2 = 0; d2 < 2; ++d2) {
        for (std::uint64_t ctl = 0; ctl < 2; ++ctl) {
          for (std::uint64_t one = 0; one < 2; ++one) {
            columns.push_back(digit0 | (digit1 << w0) | (d2 << (w0 + w1)) | (ctl << ctlBit) | (one << q));
          }
        }
      }
    }
  }
  std::vector<math::Integer> asked;
  asked.reserve(columns.size());
  for (const std::uint64_t in : columns) {
    asked.emplace_back(static_cast<std::int64_t>(in));
  }
  const std::expected<Columns, std::string> run = simulateColumns(c, asked); // 14 qubits: past a whole block
  ASSERT_TRUE(run.has_value()) << run.error();
  for (std::size_t k = 0; k < columns.size(); ++k) {
    const std::uint64_t in = columns[k];
    const auto at = [&](std::uint64_t row) {
      Cx sum = 0;
      for (const auto &[r, a] : run->nonzeros[k]) {
        sum += r == math::Integer(static_cast<std::int64_t>(row)) ? a : Cx(0);
      }
      return sum;
    };
    const std::uint64_t digit0 = in & 1U;
    const std::uint64_t digit1 = (in >> w0) & 3U;
    const bool on = ((in >> ctlBit) & 1U) != 0;
    const bool one = ((in >> q) & 1U) != 0;
    if (!on) {
      EXPECT_NEAR(std::abs(at(in) - Cx(1)), 0.0, 1e-12) << "in " << in;
      continue;
    }
    const std::uint64_t out = (in ^ (std::uint64_t{1} << q)) | (std::uint64_t{1} << (depth2 + (digit0 * 3) + digit1)) |
                              (std::uint64_t{1} << (depth1 + digit0));
    EXPECT_NEAR(std::abs(at(out) - (one ? Cx(0, 1) : Cx(1))), 0.0, 1e-12) << "in " << in;
  }
}

// Two anchors in sequence (a product of two families): γ₀(p)·γ₁(q) for the Jordan–Wigner Majoranas is the identity
// outside [min, max] and Z strictly between them, exactly, whatever the order of p and q.
TEST_F(SweepTest, ProductOfTwoAnchors) {
  for (const unsigned p : {0U, 2U, 4U}) {
    for (const unsigned q : {0U, 2U, 4U}) {
      const CircuitOp c = make(kSystem + (2 * kAnchorBits) + 1, [&](CircuitBuilder &b, llvm::ArrayRef<Qubit> reg) {
        const Control ctl{.qubit = reg[kSystem + (2 * kAnchorBits)], .value = true};
        const auto anchored = [&](unsigned at, Mono core) {
          const auto from = reg.begin() + static_cast<std::ptrdiff_t>(kSystem + (at * kAnchorBits));
          return Sweep{.anchor = {Digit{.reg = {from, from + kAnchorBits}, .extent = 5}},
                       .base = 0,
                       .core = {op(0, core)},
                       .before = Mono::Z,
                       .after = Mono::I};
        };
        const Sweep first = anchored(0, Mono::Y);
        const Sweep second = anchored(1, Mono::X);
        sweep(b, reg.take_front(kSystem), ctl, second); // the matrix product γ₀(p)·γ₁(q) applies γ₁ first
        sweep(b, reg.take_front(kSystem), ctl, first);
      });
      const std::uint64_t column = std::uint64_t{3} | (static_cast<std::uint64_t>(p) << kSystem) |
                                   (static_cast<std::uint64_t>(q) << (kSystem + kAnchorBits)) |
                                   (std::uint64_t{1} << (kSystem + (2 * kAnchorBits)));
      const std::expected<Block, std::string> block = simulate(c, {column});
      ASSERT_TRUE(block.has_value()) << block.error();
      // the product of the two single-anchor operators on the system, qubit by qubit
      const Sweep one{.anchor = {}, .base = 0, .core = {op(0, Mono::Y)}, .before = Mono::Z, .after = Mono::I};
      const Sweep two{.anchor = {}, .base = 0, .core = {op(0, Mono::X)}, .before = Mono::Z, .after = Mono::I};
      const Mat a = expected(p, one, 0);
      const Mat bb = expected(q, two, 0);
      for (std::uint64_t r = 0; r < (1U << kSystem); ++r) {
        Cx want = 0;
        for (std::uint64_t m = 0; m < (1U << kSystem); ++m) {
          want += a[r][m] * bb[m][3];
        }
        const std::uint64_t row = r | (column & ~std::uint64_t{(1U << kSystem) - 1});
        EXPECT_LT(std::abs(block->at(row, column) - want), 1e-12) << "p=" << p << " q=" << q << " r=" << r;
      }
    }
  }
}

TEST_F(SweepTest, EmptyDigitSubtreesLeaveNoFlags) {
  for (const std::uint64_t extent : {4U, 5U, 8U, 9U, 16U}) {
    const unsigned width = std::bit_width(extent - 1);
    auto calls = 0U;
    const CircuitOp c = make(width + 1, [&](CircuitBuilder &builder, llvm::ArrayRef<Qubit> regs) {
      const Digit digit{
          .reg = regs.take_front(width), .extent = extent, .activeValues = llvm::ArrayRef<std::uint64_t>()};
      const Control root{.qubit = regs.back(), .value = true};
      iterate(builder, {digit}, root, [&](std::uint64_t, Control) { ++calls; });
    });
    EXPECT_EQ(calls, 0U);
    const auto counted = count(c);
    EXPECT_EQ(counted.gates, 0U);
    EXPECT_EQ(counted.qubits, width + 1);
  }
}

TEST_F(SweepTest, AnEmptyDigitMakesTheWholeProductEmpty) {
  for (const unsigned missing : {0U, 1U}) {
    for (const std::uint64_t extent : {4U, 5U, 8U, 9U}) {
      SCOPED_TRACE(missing);
      SCOPED_TRACE(extent);
      const unsigned width = std::bit_width(extent - 1);
      auto visited = 0U;
      const CircuitOp circuit = make(2 * width + 1, [&](CircuitBuilder &builder, llvm::ArrayRef<Qubit> qubits) {
        std::array digits{Digit{.reg = qubits.take_front(width), .extent = extent},
                          Digit{.reg = qubits.slice(width, width), .extent = extent}};
        digits[missing].activeValues = llvm::ArrayRef<std::uint64_t>();
        iterate(builder, digits, Control{.qubit = qubits.back(), .value = true},
                [&](std::uint64_t, Control) { ++visited; });
      });
      EXPECT_EQ(visited, 0U);
      EXPECT_EQ(count(circuit).gates, 0U);
      EXPECT_EQ(count(circuit).qubits, 2 * width + 1);
    }
  }
}

} // namespace
} // namespace marble::circuit
