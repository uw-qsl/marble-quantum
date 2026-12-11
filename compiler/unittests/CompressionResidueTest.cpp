// The chain of a sector's frame (Construct/CompressionResidue.h): a second column that is a product's
// residue against the first, taken to e_1 with e_0 fixed. Its gates checked by the chain's own exact decisions, and
// again by a simulation in doubles with the writer's semantics (Ry(θ) takes (lo, hi) to (c·lo − s·hi, s·lo + c·hi),
// c = cos θ/2, s = sin θ/2; an X under its controls; a two-level rotation under every other bit at its row's values),
// on three columns, both sides of a frame (the left one inverted, as SectorCircuitTerms.cpp writes it), 2 to 5 bits.

#include <cmath>
#include <ranges>

#include <gtest/gtest.h>

#include "Construct/CompressionData.h"
#include "Construct/CompressionResidue.h"
#include "marble/math/ExactExpr.h"

namespace marble::construct {
namespace {

using math::XId;

class CompressionResidueTest : public ::testing::Test {
protected:
  static constexpr std::uint64_t kBudget = 1'000'000; // the frames' work (Budget::value_size in the compiler)
  XId q(std::int64_t p, std::int64_t r) {
    return x.number(*math::Rational::fraction(math::Integer(p), math::Integer(r)));
  }
  XId one() { return x.number(math::Rational(1)); }
  XId zero() { return x.number(math::Rational(0)); }

  // ⊗ of the bits' pairs (cos, sin), bit 0 lowest
  std::vector<XId> product(const std::vector<std::pair<XId, XId>> &pairs) {
    const std::size_t rows = std::size_t{1} << pairs.size();
    std::vector<XId> out(rows, one());
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t i = 0; i < pairs.size(); ++i) {
        out[r] = x.mul(out[r], ((r >> i) & 1U) != 0 ? pairs[i].second : pairs[i].first);
      }
    }
    return out;
  }
  XId dot(const std::vector<XId> &a, const std::vector<XId> &b) {
    XId out = zero();
    for (std::size_t r = 0; r < a.size(); ++r) {
      out = x.add(out, x.mul(a[r], b[r]));
    }
    return out;
  }
  // v less its projections on `basis` (orthonormal), normalized
  std::vector<XId> residue(std::vector<XId> v, const std::vector<std::vector<XId>> &basis) {
    for (const std::vector<XId> &u : basis) {
      const XId along = dot(v, u);
      for (std::size_t r = 0; r < v.size(); ++r) {
        v[r] = x.sub(v[r], x.mul(along, u[r]));
      }
    }
    const XId norm = x.sqrt(dot(v, v));
    for (XId &e : v) {
      e = x.quotient(e, norm);
    }
    return v;
  }

  // The gates in doubles on a vector over the window's rows; `inverted`: last first, each Ry at −θ.
  static void ry(std::vector<double> &v, unsigned bit, double angle, const std::vector<std::pair<unsigned, bool>> &on) {
    const std::size_t mask = std::size_t{1} << bit;
    const double c = std::cos(angle / 2);
    const double s = std::sin(angle / 2);
    for (std::size_t r = 0; r < v.size(); ++r) {
      if ((r & mask) != 0 ||
          !std::ranges::all_of(on, [&](const auto &k) { return (((r >> k.first) & 1U) != 0) == k.second; })) {
        continue;
      }
      const double lo = v[r];
      const double hi = v[r | mask];
      v[r] = c * lo - s * hi;
      v[r | mask] = s * lo + c * hi;
    }
  }
  void gate(std::vector<double> &v, const FrameGate &g, bool inverted) {
    if (g.kind == FrameGate::Kind::ry) {
      ASSERT_TRUE(g.angle.has_value());
      const double angle = x.approx(*g.angle).real();
      ry(v, g.bit, inverted ? -angle : angle, g.controls);
      return;
    }
    const std::size_t mask = std::size_t{1} << g.bit;
    for (std::size_t r = 0; r < v.size(); ++r) {
      if ((r & mask) == 0 &&
          std::ranges::all_of(g.controls, [&](const auto &k) { return (((r >> k.first) & 1U) != 0) == k.second; })) {
        std::swap(v[r], v[r | mask]);
      }
    }
  }
  void twoLevel(std::vector<double> &v, const TwoLevel &t, unsigned a, bool inverted) {
    std::vector<std::pair<unsigned, bool>> on;
    for (unsigned bit = 0; bit < a; ++bit) {
      if (bit != t.bit) {
        on.emplace_back(bit, ((t.at >> bit) & 1U) != 0);
      }
    }
    const double angle = x.approx(t.angle).real();
    ry(v, t.bit, inverted ? -angle : angle, on);
  }
  // The frame forward (the right side's: prelude, then the rotations), or inverted (the left side's).
  void frame(std::vector<double> &v, const SectorFrame &f, unsigned a, bool inverted) {
    if (!inverted) {
      for (const FrameGate &g : f.prelude) {
        gate(v, g, false);
      }
      for (const TwoLevel &t : f.rotations) {
        twoLevel(v, t, a, false);
      }
      return;
    }
    for (const TwoLevel &t : std::views::reverse(f.rotations)) {
      twoLevel(v, t, a, true);
    }
    for (const FrameGate &g : std::views::reverse(f.prelude)) {
      gate(v, g, true);
    }
  }
  std::vector<double> approx(const std::vector<XId> &v) {
    std::vector<double> out;
    out.reserve(v.size());
    for (const XId e : v) {
      out.push_back(x.approx(e).real());
    }
    return out;
  }

  math::Context ctx;
  math::Formulas formulas;
  math::ExactExprs x{ctx, formulas};
};

// Column 1 a product's residue on 3 and 4 bits, factors of both signs and the column of either: taken to e_1, e_0 kept
// (reduceResidue decides both), by (a − 1 − i) rotations, an X and a merge at each level i but the last, whose sign is
// moved to bit 0's factor; a column that is no such residue, and a column 0 that is not e_0, leave the rows and the
// gates as they were.
TEST_F(CompressionResidueTest, AResidueOfAProductIsTakenToE1) {
  const std::vector<std::pair<XId, XId>> pairs{
      {q(3, 5), q(4, 5)}, {q(5, 13), q(-12, 13)}, {q(8, 17), q(15, 17)}, {q(7, 25), q(-24, 25)}};
  for (const unsigned a : {3U, 4U}) {
    for (const bool negated : {false, true}) {
      const std::uint64_t rows = std::uint64_t{1} << a;
      std::vector<XId> v = product({pairs.begin(), pairs.begin() + a});
      v[0] = zero();
      for (XId &e : v) {
        e = negated ? x.neg(e) : e;
      }
      v = residue(v, {});
      FrameRows m(rows, std::vector<XId>(2, zero()));
      m[0][0] = one();
      for (std::uint64_t r = 0; r < rows; ++r) {
        m[r][1] = v[r];
      }
      std::vector<FrameGate> gates;
      ASSERT_TRUE(reduceResidue(x, m, gates)) << a << " " << negated;
      EXPECT_EQ(gates.size(), a == 3 ? 7U : 12U) << a; // Σ_i (a − 1 − i) + 2 over the levels i < a − 1
      std::size_t controls = 0;
      for (const FrameGate &g : gates) {
        controls += g.controls.size();
      }
      // under the window's flag each gate's own controls in ANDs, against the tree's 2^a − 2 rotations under a − 1
      EXPECT_LT(controls, (rows - 2) * (a - 1)) << a;
    }
  }
  // no residue of a product: e_1 + e_2 + e_4 + e_7 (a product's entries at 1, 2, 4 would make 7 their product)
  FrameRows other(8, std::vector<XId>(2, zero()));
  other[0][0] = one();
  for (const std::uint64_t r : {1U, 2U, 4U, 7U}) {
    other[r][1] = q(1, 2);
  }
  const FrameRows before = other;
  std::vector<FrameGate> none;
  EXPECT_FALSE(reduceResidue(x, other, none));
  EXPECT_TRUE(none.empty());
  EXPECT_EQ(other, before);
  // column 0 not e_0 (the prelude has not taken it there)
  FrameRows unturned = before;
  unturned[0][0] = q(3, 5);
  unturned[1][0] = q(4, 5);
  const FrameRows kept = unturned;
  EXPECT_FALSE(reduceResidue(x, unturned, none));
  EXPECT_TRUE(none.empty());
  EXPECT_EQ(unturned, kept);
}

// Three columns on 2 to 5 bits (a product u, a product's residue against it, a third product's against both), frames
// by sectorFrames on both sides (left the columns' negation, so that the two frames differ): each frame simulated in
// doubles on each column, the right side forward to e_i, the left inverted from e_i back to its column; where the bits
// are 3 or more the chain is in the prelude (an X among its gates). No factor of p is orthogonal to u's (the residue
// would then be p itself, a product with a zero factor, which the chain declines).
TEST_F(CompressionResidueTest, FramesWithTheChainTakeEachColumnToItsRow) {
  const std::vector<std::pair<XId, XId>> u{{q(3, 5), q(4, 5)},
                                           {q(5, 13), q(-12, 13)},
                                           {q(8, 17), q(15, 17)},
                                           {q(7, 25), q(-24, 25)},
                                           {q(20, 29), q(21, 29)}};
  const std::vector<std::pair<XId, XId>> p{
      {q(12, 13), q(5, 13)}, {q(-15, 17), q(8, 17)}, {q(24, 25), q(7, 25)}, {q(3, 5), q(-4, 5)}, {q(9, 41), q(40, 41)}};
  const std::vector<std::pair<XId, XId>> r{
      {q(4, 5), q(-3, 5)}, {q(12, 13), q(-5, 13)}, {q(15, 17), q(8, 17)}, {q(-24, 25), q(7, 25)}, {q(4, 5), q(3, 5)}};
  for (unsigned a = 2; a <= 5; ++a) {
    const std::vector<XId> first = product({u.begin(), u.begin() + a});
    const std::vector<XId> second = residue(product({p.begin(), p.begin() + a}), {first});
    const std::vector<XId> third = residue(product({r.begin(), r.begin() + a}), {first, second});
    const std::vector<std::vector<XId>> right{first, second, third};
    std::vector<std::vector<XId>> left;
    for (const std::vector<XId> &c : right) {
      std::vector<XId> negated;
      negated.reserve(c.size());
      for (const XId e : c) {
        negated.push_back(x.neg(e));
      }
      left.push_back(std::move(negated));
    }
    Window w;
    w.e = 2;
    std::vector<Window> windows{w};
    ASSERT_TRUE(sectorFrames(x, {left}, {right}, a, kBudget, windows)) << a;
    ASSERT_EQ(windows[0].active.size(), a);
    const auto hasX = [](const SectorFrame &f) {
      return std::ranges::any_of(f.prelude, [](const FrameGate &g) { return g.kind == FrameGate::Kind::x; });
    };
    EXPECT_EQ(hasX(windows[0].frameRight), a >= 3) << a;
    const std::vector<std::pair<const SectorFrame *, const std::vector<std::vector<XId>> *>> sides{
        {&windows[0].frameRight, &right}, {&windows[0].frameLeft, &left}};
    for (const auto &[side, columns] : sides) {
      for (std::size_t c = 0; c < columns->size(); ++c) {
        std::vector<double> v = approx((*columns)[c]);
        frame(v, *side, a, false);
        for (std::size_t row = 0; row < v.size(); ++row) {
          EXPECT_NEAR(v[row], row == c ? 1.0 : 0.0, 1e-9) << a << " column " << c << " row " << row;
        }
        // inverted: e_c back to the column
        std::vector<double> e(v.size(), 0.0);
        e[c] = 1.0;
        frame(e, *side, a, true);
        const std::vector<double> want = approx((*columns)[c]);
        for (std::size_t row = 0; row < e.size(); ++row) {
          EXPECT_NEAR(e[row], want[row], 1e-9) << a << " inverted, column " << c << " row " << row;
        }
      }
    }
  }
}

} // namespace
} // namespace marble::construct
