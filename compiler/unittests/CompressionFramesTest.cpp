// The per-sector frames (Construct/CompressionSectors.cpp): each
// window's columns reduced on the bits they vary on under a flag of the bits they do not. F1's counts, the same
// compressions on digits of 4 and 5 values, two-sided and non-symmetric matrices with their negative controls, a
// register where the sectors are not separated by bits (the one frame stays), and the window structure itself. Every
// circuit simulated against its matrix on every column and its lemma counted against the circuit (expectEncodesAt).

#include "CompressionFixture.h"
#include "Construct/CompressionData.h"
#include "ReportText.h"
#include "marble/math/ExactExpr.h"

namespace marble::compile::testing {
namespace {

using Column = std::vector<math::XId>;

class FramesFixture : public CompressionFixture {
protected:
  // The case compiled to a compression at σ₁ (any split), its circuit the matrix on every column; its report.
  compiler::ResultReport expectSectors(const Case &k) {
    const compiler::ResultReport h = head(k.text());
    EXPECT_TRUE(h.realization.starts_with("compression⟨")) << h.realization;
    EXPECT_NEAR(reportDecimal(h.alpha.decimal.front()), k.sigma1(), 1e-8 * k.sigma1()) << h.realization;
    EXPECT_TRUE(countsExactAtEverySize(h));
    EXPECT_TRUE(h.efficient);
    expectEncodesAt(k.text(), {}, k.extents, k.extents,
                    [&](const Value &r, const Value &c) -> std::complex<double> { return k.at(r, c); });
    return h;
  }
  // The circuit's largest deviation from `k`'s matrix after `change` of the arguments.
  double against(const Case &k,
                 const std::function<std::complex<double>(const Case &, const Value &, const Value &)> &f) {
    return deviation(k.text(), k.extents,
                     [&](const Value &r, const Value &c) -> std::complex<double> { return f(k, r, c); });
  }
};

// F1: the four sectors' frames on the even digits' h-bits, under the flag of the parity bits, the first column of each
// split into its digits' rotations, the all-even sector's second column (on three bits) by the chain: 312 T + 105 R.
TEST_F(FramesFixture, F1ByTheSectorsFrames) {
  const compiler::ResultReport h = head(program(kF1, R"("3", "3", "3")", kF1Tables));
  EXPECT_EQ(h.realization, "compression⟨split 2+2+2+2, c = -1, σ₁⟩");
  EXPECT_EQ(h.alpha.decimal.front(), "5.790087099");
  EXPECT_EQ(h.t.at.front(), "312");
  EXPECT_EQ(h.r.at.front(), "105");
  EXPECT_EQ(h.qubits.at.front(), "16");
  EXPECT_TRUE(countsExactAtEverySize(h));
}

// Digits of four values (the swaps (0 1)(2 3): the parity is the low bit), two digits: a sector of each parity pattern,
// the vectors even (p, p, q, q) or odd (p, −p, q, −q) in each digit; c of either sign.
TEST_F(FramesFixture, DigitsOfFourValues) {
  const auto digit = [](bool odd, std::int64_t p, std::int64_t q) {
    return odd ? std::vector<std::int64_t>{p, -p, q, -q} : std::vector<std::int64_t>{p, p, q, q};
  };
  for (const std::int64_t c : {-1, 2}) {
    const std::vector<std::int64_t> x1 = kron(digit(false, 1, 2), digit(false, 2, 1));
    const std::vector<std::int64_t> y1 = kron(digit(false, 3, 1), digit(false, 1, 1));
    const std::vector<std::int64_t> x2 = kron(digit(true, 1, 1), digit(false, 1, 3));
    const std::vector<std::int64_t> y2 = kron(digit(true, 2, 1), digit(false, 2, 1));
    expectSectors({.extents = {4, 4}, .a0 = sum(outer(x1, y1), outer(x2, y2)), .c = c});
    // three sectors: an odd-odd summand as well
    const std::vector<std::int64_t> x3 = kron(digit(true, 2, 1), digit(true, 1, 1));
    const std::vector<std::int64_t> y3 = kron(digit(true, 1, 3), digit(true, 1, 2));
    expectSectors({.extents = {4, 4}, .a0 = sum(sum(outer(x1, y1), outer(x2, y2)), outer(x3, y3)), .c = c});
  }
}

// Digits of five values ((0 1)(2 3), 4 fixed; the codes 5 to 7 padding), and of 3 × 4 values with the fixed value on
// the third: the parity bit is not the top bit; the padding codes stay out of every window.
TEST_F(FramesFixture, FixedValuesAndPadding) {
  const std::vector<std::int64_t> even{1, 1, 2, 2, 3}, even2{2, 2, 1, 1, 1}, odd{1, -1, 2, -2, 0},
      odd2{3, -3, 1, -1, 0};
  for (const std::int64_t c : {-1, 3}) {
    const Table a0 = sum(outer(kron(even, even2), kron(even2, even)), outer(kron(odd, even), kron(odd2, even2)));
    expectSectors({.extents = {5, 5}, .a0 = a0, .c = c});
  }
  const std::vector<std::int64_t> p{1, 1, 2}, q{1, 2, 3, 3}, r{2, 2, 1}, s{1, 1, 1, 2};
  const std::vector<std::int64_t> o{1, -1, 0};
  // the 3-valued digit symmetric under (0 1); the 4-valued one has no symmetry here: one digit splits
  const Table a0 = sum(outer(kron(p, q), kron(r, s)), outer(kron(o, q), kron(o, s)));
  expectSectors({.extents = {3, 4}, .a0 = a0, .c = -1});
}

// A matrix that is not symmetric: the frame on the rows' side (V) and on the columns' (W) differ. The circuit is the
// matrix, and is far from its transpose and from the matrix with two columns exchanged.
TEST_F(FramesFixture, ANonSymmetricMatrixAndItsNegativeControls) {
  const std::vector<std::int64_t> p{1, 1, 2}, q{1, 1, 3}, r{2, 2, 1}, s{1, 1, 1}, o{1, -1, 0};
  const Table a0 =
      sum(outer(kron(kron(p, q), r), kron(kron(s, r), q)), outer(kron(kron(o, q), p), kron(kron(o, s), r)));
  const Case k{.extents = {3, 3, 3}, .a0 = a0, .c = -2};
  expectSectors(k);
  EXPECT_GT(against(k, [](const Case &c, const Value &r2, const Value &c2) { return c.at(c2, r2); }), 1e-2); // Aᵀ
  EXPECT_GT(against(k,
                    [](const Case &c, const Value &r2, const Value &c2) {
                      Value swapped = c2; // two input values exchanged
                      swapped[2] = swapped[2] == 0 ? 1 : swapped[2] == 1 ? 0 : swapped[2];
                      return c.at(r2, swapped);
                    }),
            1e-2);
  EXPECT_GT(against(k, [](const Case &c, const Value &r2, const Value &c2) { return -c.at(r2, c2); }), 1e-2);
}

// Columns that are a product over some digits only, a sum of two products, and a product with a zero factor (a vector
// supported on one value of a digit): the prelude peels what splits (nothing, or the digits that do), the reduction
// does the rest; the circuit is the matrix whatever splits.
TEST_F(FramesFixture, ColumnsThatAreNotWhollyProducts) {
  const std::vector<std::int64_t> p{1, 1, 2}, q{1, 1, 3}, r{2, 2, 1}, s{3, 3, 1}, o{1, -1, 0}, z{0, 0, 1};
  const auto sumOf = [](const std::vector<std::int64_t> &a, const std::vector<std::int64_t> &b) {
    std::vector<std::int64_t> out(a.size());
    for (std::size_t k = 0; k < a.size(); ++k) {
      out[k] = a[k] + b[k];
    }
    return out;
  };
  // a sum of two products: x = p⊗q⊗r + r⊗q⊗p (even in every digit), y a product
  const std::vector<std::int64_t> x1 = sumOf(kron(kron(p, q), r), kron(kron(r, q), p));
  const std::vector<std::int64_t> y1 = kron(kron(s, r), q);
  expectSectors({.extents = {3, 3, 3}, .a0 = outer(x1, y1), .c = -1});
  // a product in the first digits and a sum in the last
  const std::vector<std::int64_t> x2 = kron(kron(p, q), sumOf(r, s));
  expectSectors(
      {.extents = {3, 3, 3}, .a0 = sum(outer(x2, y1), outer(kron(kron(o, q), p), kron(kron(o, s), r))), .c = -2});
  // a factor supported on one value: the digit's vector (0, 0, 1) is e_2, fixed by the reversal
  const std::vector<std::int64_t> x3 = kron(kron(z, q), r);
  expectSectors(
      {.extents = {3, 3, 3}, .a0 = sum(outer(x3, y1), outer(kron(kron(z, o), p), kron(kron(z, o), r))), .c = -1});
}

// The two-sided form (c = 0): the rows' and the columns' columns differ, in one window's flag and active bits.
TEST_F(FramesFixture, TheTwoSidedFormBySectors) {
  const std::vector<std::int64_t> p{1, 1, 2}, q{1, 1, 3}, r{2, 2, 1}, s{3, 3, 1}, o{1, -1, 0};
  const Table a0 =
      sum(outer(kron(kron(p, q), r), kron(kron(s, r), q)), outer(kron(kron(o, q), p), kron(kron(o, s), r)));
  const Case k{.extents = {3, 3, 3}, .a0 = a0, .c = 0};
  expectSectors(k);
  EXPECT_GT(against(k, [](const Case &c, const Value &r2, const Value &c2) { return c.at(c2, r2); }), 1e-2);
  // a single window: no flag, the frame on all the active bits
  expectSectors({.extents = {3, 3, 3}, .a0 = outer(kron(kron(p, q), r), kron(kron(s, r), q)), .c = 0});
}

// Sectors that no bit separates: the swap (0 1) on a digit of 5 values, whose odd value 1 is not a bit of the code (1 =
// 001 against the even values 0, 2, 3, 4): the windows' flags overlap, and the one frame is built. The circuit is still
// the matrix.
TEST_F(FramesFixture, SectorsNoBitSeparates) {
  const std::vector<std::int64_t> even{1, 1, 2, 3, 2}, even2{2, 2, 1, 1, 3}, odd{1, -1, 0, 0, 0}, odd2{2, -2, 0, 0, 0};
  for (const std::int64_t c : {-1, 2}) {
    const Table a0 = sum(outer(even, even2), outer(odd, odd2));
    expectSectors({.extents = {5}, .a0 = a0, .c = c});
  }
}

// Several summands in one sector and sectors of unequal size: windows of 4 and of 2 positions (a = 2 with e = 2: no
// other active bit, so the core is under the flag f alone), and a 1 × 1 block.
TEST_F(FramesFixture, WindowsOfUnequalSize) {
  const std::vector<std::int64_t> p{1, 1, 2}, q{1, 1, 3}, r{2, 2, 1}, s{1, 1, 1}, o{1, -1, 0};
  const std::vector<std::int64_t> x2 = kron(kron(o, q), p);
  Table a0 = sum(outer(kron(kron(p, q), p), kron(kron(r, s), q)), outer(x2, x2));
  a0 = sum(a0, outer(kron(kron(p, p), q), kron(kron(s, p), r)));
  a0 = sum(a0, outer(kron(kron(q, r), s), kron(kron(r, r), p)));
  expectSectors({.extents = {3, 3, 3}, .a0 = a0, .c = -1});
  expectSectors({.extents = {3, 3, 3}, .a0 = outer(x2, x2), .c = 1});
}

// sectorFrames on columns written by hand (3 qubits): the active and fixed bits, the promotion of a fixed bit to a
// position, and the flags that overlap.
class SectorFramesUnit : public ::testing::Test {
protected:
  static constexpr std::uint64_t kBudget = 1'000'000; // the reduction's work (Budget::value_size in the compiler)
  math::XId one() { return x.number(math::Rational(1)); }
  math::XId zero() { return x.number(math::Rational(0)); }
  // a unit column at `code`s with equal amplitudes
  Column column(const std::vector<std::uint64_t> &codes) {
    Column out(8, zero());
    const math::XId amplitude =
        x.quotient(one(), x.sqrt(x.number(math::Rational(static_cast<std::int64_t>(codes.size())))));
    for (const std::uint64_t code : codes) {
      out[code] = amplitude;
    }
    return out;
  }
  construct::Window window(unsigned e) {
    construct::Window w;
    w.e = e;
    return w;
  }
  math::Context ctx;
  math::Formulas formulas;
  math::ExactExprs x{ctx, formulas};
};

TEST_F(SectorFramesUnit, TheBitsTheColumnsVaryOn) {
  // window 0: (1, 3) and window 1: (4, 6), two orthogonal columns each that fill the one bit they vary on (a unitary of
  // determinant −1, which the reduction cannot write): the lowest fixed bit joins each, and the windows keep bit 2
  // apart
  std::vector<construct::Window> windows{window(1), window(1)};
  const auto negated = [&](Column c, std::uint64_t code) {
    c[code] = x.neg(c[code]);
    return c;
  };
  const std::vector<std::vector<Column>> columns{{column({1, 3}), negated(column({1, 3}), 3)},
                                                 {column({4, 6}), negated(column({4, 6}), 6)}};
  ASSERT_TRUE(construct::sectorFrames(x, columns, columns, 3, kBudget, windows));
  EXPECT_EQ(windows[0].active, (std::vector<unsigned>{0, 1}));
  EXPECT_EQ(windows[0].fixed, (std::vector<std::pair<unsigned, bool>>{{2, false}}));
  EXPECT_EQ(windows[1].active, (std::vector<unsigned>{0, 1}));
  EXPECT_EQ(windows[1].fixed, (std::vector<std::pair<unsigned, bool>>{{2, true}}));
  // columns that leave a bit's space unfilled are reduced on the bit alone
  std::vector<construct::Window> sparse{window(1)};
  const std::vector<std::vector<Column>> one{{column({1, 3, 5, 7}), negated(negated(column({1, 3, 5, 7}), 3), 7)}};
  ASSERT_TRUE(construct::sectorFrames(x, one, one, 3, kBudget, sparse));
  EXPECT_EQ(sparse[0].active, (std::vector<unsigned>{1, 2}));
  EXPECT_EQ(sparse[0].fixed, (std::vector<std::pair<unsigned, bool>>{{0, true}}));
}

// The prelude: column 0 a product over three bits peels three one-qubit rotations, column 1 the part of
// e_7 orthogonal to it; a column that is no product, and one whose bits are all |0⟩.
TEST_F(SectorFramesUnit, TheFirstColumnsTensorFactorsArePeeled) {
  const auto rational = [&](std::int64_t p, std::int64_t q) {
    return x.number(*math::Rational::fraction(math::Integer(p), math::Integer(q)));
  };
  // bit pairs (c, s) of norm 1: (3/5, 4/5), (5/13, 12/13), (8/17, 15/17)
  const std::vector<std::pair<math::XId, math::XId>> pairs{
      {rational(3, 5), rational(4, 5)}, {rational(5, 13), rational(12, 13)}, {rational(8, 17), rational(15, 17)}};
  Column first(8, zero());
  for (std::uint64_t code = 0; code < 8; ++code) {
    math::XId amplitude = one();
    for (unsigned bit = 0; bit < 3; ++bit) {
      amplitude = x.mul(amplitude, ((code >> bit) & 1U) != 0 ? pairs[bit].second : pairs[bit].first);
    }
    first[code] = amplitude;
  }
  // e_3 (bits 0 and 1 set) is in the support of the product: its residue is the second column
  Column second(8, zero());
  const math::XId along = first[3];
  second[3] = one();
  for (std::uint64_t code = 0; code < 8; ++code) {
    second[code] = x.sub(second[code], x.mul(along, first[code]));
  }
  const math::XId norm = x.sqrt(x.sub(one(), x.mul(along, along)));
  for (math::XId &entry : second) {
    entry = x.quotient(entry, norm);
  }
  std::vector<construct::Window> windows{window(1)};
  windows[0].e = 1;
  ASSERT_TRUE(construct::sectorFrames(x, {{first, second}}, {{first, second}}, 3, kBudget, windows));
  EXPECT_EQ(windows[0].active, (std::vector<unsigned>{0, 1, 2}));
  for (const construct::SectorFrame *side : {&windows[0].frameRight, &windows[0].frameLeft}) {
    // one rotation a factor, uncontrolled; then the chain takes the second column (e_3's residue, a product less its
    // entry at e_0) to e_1, so no two-level rotation is left
    EXPECT_EQ(std::ranges::count_if(side->prelude, [](const construct::FrameGate &g) { return g.controls.empty(); }),
              3);
    EXPECT_GT(side->prelude.size(), 3U);
    EXPECT_TRUE(side->rotations.empty());
  }
  // a column that is no product (a Bell pair on two bits) has no prelude
  std::vector<construct::Window> bell{window(1)};
  Column pair(8, zero());
  pair[0] = pair[3] = x.quotient(one(), x.sqrt(x.number(math::Rational(2))));
  Column other(8, zero());
  other[0] = x.quotient(one(), x.sqrt(x.number(math::Rational(2))));
  other[3] = x.neg(other[0]);
  ASSERT_TRUE(construct::sectorFrames(x, {{pair, other}}, {{pair, other}}, 3, kBudget, bell));
  EXPECT_TRUE(bell[0].frameRight.prelude.empty());
}

// a window's frame is charged (2m² + a²·m) operations on 2^a rows against the budget (two reductions,
// with the chain and without, and the chain's gates), as the one frame's is: a window that passes it declines (the
// windows untouched), one within it is built; and a sign that is not decided is not mended by a bit more (only a
// unitary filling its space, a determinant −1, is), so a window of fewer columns than rows declines at the first
// failure.
TEST_F(SectorFramesUnit, TheReductionsWorkIsWithinTheBudget) {
  const auto negated = [&](Column c, std::uint64_t code) {
    c[code] = x.neg(c[code]);
    return c;
  };
  const std::vector<std::vector<Column>> columns{{column({1, 3, 5, 7}), negated(column({1, 3, 5, 7}), 3)}};
  std::vector<construct::Window> within{window(1)};
  // m = 2, a = 2: (2·4 + 4·2)·4 = 64
  ASSERT_TRUE(construct::sectorFrames(x, columns, columns, 3, std::uint64_t{64}, within));
  std::vector<construct::Window> over{window(1)};
  EXPECT_FALSE(construct::sectorFrames(x, columns, columns, 3, std::uint64_t{63}, over));
  EXPECT_TRUE(over[0].active.empty()); // untouched
  // a sign that is not decided (a parameter's): two columns on a space of four rows decline, however many bits are free
  const std::expected<math::PolyId, math::Error> poly = ctx.parse("N - 3", math::Sort::index);
  ASSERT_TRUE(poly.has_value());
  const math::XId unknown = x.size(*poly);
  Column first = column({0, 1});
  first[0] = unknown;
  const Column second = column({2, 3});
  std::vector<construct::Window> undecided{window(1)};
  EXPECT_FALSE(construct::sectorFrames(x, {{first, second}}, {{first, second}}, 3, kBudget, undecided));
  EXPECT_TRUE(undecided[0].active.empty());
}

TEST_F(SectorFramesUnit, AFixedBitBecomesAPosition) {
  // one column at one code, e = 2: the two lowest fixed bits join the (empty) active set
  std::vector<construct::Window> windows{window(2)};
  const std::vector<std::vector<Column>> columns{{column({5})}};
  ASSERT_TRUE(construct::sectorFrames(x, columns, columns, 3, kBudget, windows));
  EXPECT_EQ(windows[0].active, (std::vector<unsigned>{0, 1}));
  EXPECT_EQ(windows[0].fixed, (std::vector<std::pair<unsigned, bool>>{{2, true}}));
}

TEST_F(SectorFramesUnit, OverlappingFlagsAreRefused) {
  // window 0 fixes bit 0 = 0 only; window 1 varies on every bit but its codes avoid window 0's: no bit separates them
  std::vector<construct::Window> windows{window(1), window(1)};
  Column mixed = column({1, 2});
  mixed[2] = x.neg(mixed[2]);
  const std::vector<std::vector<Column>> columns{{column({0, 2, 4, 6})}, {mixed}};
  EXPECT_FALSE(construct::sectorFrames(x, columns, columns, 3, kBudget, windows));
  EXPECT_TRUE(windows[0].active.empty()); // untouched
}

// A compressed register's padding blocks: its padding codes w(M) bits wide, each block aligned (M = 5: codes 5, 6, 7 as
// the blocks 5 and 6–7); an extent past a 64-bit code is the caller's fault (its N² within Budget::value_size),
// returned, and the next call answers.
TEST(CompressionPadding, BlocksAreAlignedAndAWideExtentIsAFault) {
  const auto five = construct::paddingBlocks(math::Integer(5));
  ASSERT_TRUE(five.has_value()) << five.error().message;
  ASSERT_EQ(five->size(), 2U);
  EXPECT_EQ((*five)[0].lo, 5U);
  EXPECT_EQ((*five)[0].bits, 0U);
  EXPECT_EQ((*five)[1].lo, 6U);
  EXPECT_EQ((*five)[1].bits, 1U);
  for (const math::Integer &wide : {math::power2(64), math::power2(64) + math::Integer(1), math::power2(70)}) {
    const auto blocks = construct::paddingBlocks(wide);
    ASSERT_FALSE(blocks.has_value()) << wide.text();
    EXPECT_EQ(blocks.error().code, math::ErrorCode::internal);
    EXPECT_NE(blocks.error().message.find("must be a 64-bit value on fewer than 64 qubits"), std::string::npos)
        << blocks.error().message;
  }
  const auto eight = construct::paddingBlocks(math::Integer(8));
  ASSERT_TRUE(eight.has_value());
  EXPECT_TRUE(eight->empty()); // a power of 2: no padding
}

} // namespace
} // namespace marble::compile::testing
