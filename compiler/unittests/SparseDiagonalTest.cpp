// The diagonal on few codes (Construct/SparseDiagonal.h): random sparse diagonals, real
// and complex, values repeated and at the bound, every column simulated against D/A; under a control, the identity
// where it is off; the lemma against the circuit's counts, alone and under the control; and a wrong diagonal (two
// codes' values exchanged) that must not equal it.

#include <bit>
#include <complex>
#include <map>
#include <numeric>
#include <random>

#include "CompileFixture.h"
#include "Construct/SparseDiagonal.h"
#include "Select/Inventory.h"
#include "marble/Circuit/Count.h"

namespace marble::compile::testing {
namespace {

class SparseDiagonalTest : public CompileFixture {
protected:
  math::ExactExprs &exact() { return MarbleDialect::of(&context_).exact(); }

  struct Built {
    circuit::Block block;
    circuit::Counts counts;
  };
  // The gadget on `width` qubits, under `controls` controls in force (input qubits above the register, each on |1⟩).
  Built build(unsigned width, const construct::SparseDiagonal &d, unsigned controls) {
    mlir::OpBuilder builder(&context_);
    circuits_ = mlir::ModuleOp::create(mlir::UnknownLoc::get(&context_));
    builder.setInsertionPointToEnd(circuits_->getBody());
    circuit::CircuitBuilder b(builder, mlir::UnknownLoc::get(&context_), "sparse");
    const mlir::Value reg = b.input(width + controls);
    std::vector<circuit::Qubit> all = circuit::CircuitBuilder::qubits(reg);
    const std::vector<circuit::Qubit> data(all.begin(), all.begin() + width);
    {
      std::vector<circuit::Control> on;
      on.reserve(controls);
      for (unsigned k = 0; k < controls; ++k) {
        on.push_back(circuit::Control{.qubit = all[width + k], .value = true});
      }
      const circuit::CircuitBuilder::Controlled under(b, on);
      construct::writeSparseDiagonal(b, data, d);
    }
    b.output(reg);
    std::expected<circuit::Block, std::string> block = circuit::simulate(b.circuit());
    EXPECT_TRUE(block.has_value()) << (block.has_value() ? "" : block.error());
    return Built{.block = block.value_or(circuit::Block{}), .counts = circuit::count(b.circuit())};
  }

  // The lemma's T, R, gates and qubits (its temporaries' peak: no register of its own) under `extra` controls.
  std::array<std::int64_t, 4> lemma(const construct::SparseDiagonal &d, unsigned extra) {
    math::ExactExprs &x = exact();
    const select::GateCost c = select::costOf(x, construct::sparseDiagonalLemma(x, d), extra);
    const auto value = [&](math::XId e) {
      return x.rational(e).value_or(math::Rational(-1)).numerator().as_int64_safe_to_add().value();
    };
    return {value(c.t), value(c.r), value(c.gates), value(c.qubits)};
  }

  // Every column against D/A under 0 to `most` controls (the identity where one is off), and the lemma against the
  // counts.
  void expectDiagonal(unsigned width, const construct::SparseDiagonal &d, const std::vector<std::complex<double>> &want,
                      double bound, const std::string &what, unsigned most = 3) {
    const std::uint64_t codes = std::uint64_t{1} << width;
    for (unsigned controls = 0; controls <= most; ++controls) {
      const Built built = build(width, d, controls);
      for (std::uint64_t c = 0; c < built.block.cols; ++c) {
        for (std::uint64_t r = 0; r < built.block.rows; ++r) {
          const bool on = (c >> width) == (std::uint64_t{1} << controls) - 1; // every control on |1⟩
          const std::complex<double> expected =
              r != c ? 0.0 : (on ? want[c & (codes - 1)] / bound : std::complex<double>(1.0));
          ASSERT_NEAR(std::abs(built.block.at(r, c) - expected), 0.0, 1e-12)
              << what << " controls " << controls << " at " << r << ", " << c;
        }
      }
      const auto [t, rr, gates, peak] = lemma(d, controls);
      EXPECT_EQ(static_cast<std::uint64_t>(t), built.counts.t) << what << " " << controls;
      EXPECT_EQ(static_cast<std::uint64_t>(rr), built.counts.r) << what << " " << controls;
      EXPECT_EQ(static_cast<std::uint64_t>(gates), built.counts.gates) << what << " " << controls;
      // the inputs, the scaling qubit, and the temporaries' peak
      EXPECT_EQ(width + controls + 1 + static_cast<std::uint64_t>(peak), built.counts.qubits)
          << what << " " << controls;
    }
  }

  mlir::OwningOpRef<mlir::ModuleOp> circuits_;
};

constexpr std::uint64_t kNodes = 4096; // every register below enumerated whole (2^12 inputs)

// The first form offered (the counted one where both are), none where none is.
std::optional<construct::SparseDiagonal> firstForm(math::ExactExprs &x, const std::vector<math::Integer> &extents,
                                                   const std::vector<std::pair<std::uint64_t, math::XId>> &values,
                                                   math::XId bound, bool complex, std::uint64_t nodes) {
  std::vector<construct::SparseDiagonal> forms = construct::sparseDiagonal(x, extents, values, bound, complex, nodes);
  return forms.empty() ? std::nullopt : std::optional(std::move(forms.front()));
}

// Random diagonals: each column against D/A (and the identity with the control off), the lemma against the counts;
// some folded, some not, and some splits' XORs in their node's qubit.
TEST_F(SparseDiagonalTest, RandomDiagonals) {
  math::ExactExprs &x = exact();
  std::mt19937 random(31); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  const std::vector<math::Rational> pool{math::Rational(1), math::Rational(-1), math::Rational(2),
                                         *math::Rational::fraction(math::Integer(1), math::Integer(3)),
                                         *math::Rational::fraction(math::Integer(-5), math::Integer(4))};
  int folded = 0;
  std::ptrdiff_t inPlace = 0;
  for (int round = 0; round < 60; ++round) {
    const unsigned width = 1 + static_cast<unsigned>(round % 5);
    const std::uint64_t codes = std::uint64_t{1} << width;
    const std::size_t k = 1 + random() % std::min<std::uint64_t>(codes, 6);
    std::vector<std::uint64_t> chosen(codes);
    std::ranges::iota(chosen, std::uint64_t{0});
    std::shuffle(chosen.begin(), chosen.end(), random);
    chosen.resize(k);
    const bool complex = round % 3 == 2;
    std::vector<std::pair<std::uint64_t, math::XId>> values;
    std::vector<std::complex<double>> want(codes, 0.0);
    double bound = 0;
    for (const std::uint64_t code : chosen) {
      const math::Rational &v = pool[random() % pool.size()];
      math::XId e = x.number(v);
      std::complex<double> z(v.to_double(), 0);
      if (complex && random() % 2 == 0) { // v·i
        e = x.mul(e, x.imag());
        z = std::complex<double>(0, v.to_double());
      }
      values.emplace_back(code, e);
      want[code] = z;
      bound = std::max(bound, std::abs(z));
    }
    // A = max |v|, as the fused sum's bound
    std::vector<math::XId> magnitudes;
    magnitudes.reserve(values.size());
    for (const auto &[code, v] : values) {
      magnitudes.push_back(x.abs(v));
    }
    const math::XId a = x.max(magnitudes);
    const std::optional<construct::SparseDiagonal> d =
        firstForm(x, {math::Integer(static_cast<std::int64_t>(codes))}, values, a, complex, kNodes);
    ASSERT_TRUE(d.has_value()) << round;
    EXPECT_TRUE(d->adders.empty()) << round; // one component: no orbit
    folded += d->folded ? 1 : 0;
    inPlace += std::ranges::count_if(d->steps, [&](const construct::SparseDiagonal::Step &s) { return d->inPlace(s); });
    expectDiagonal(width, *d, want, bound, "round " + std::to_string(round));
  }
  EXPECT_GT(folded, 0); // folded and not, and XORs in place
  EXPECT_LT(folded, 60);
  EXPECT_GT(inPlace, 0);
}

// F1's middle: four keys of two values on three digits of four, symmetric in the digits. Counted:
// each bit position's three bits by one full adder (one AND), the tree over the four count bits three ANDs (the
// upper three bits agree on both codes), each value one code: 5 ANDs (8 directly, the momenta then a class of three
// codes), two rotations. Folded: the root's one child takes the branch's control, one AND, in place of
// the classes' two gates an AND each; the split's XOR in its node's qubit.
TEST_F(SparseDiagonalTest, FourKeysOfTwoValues) {
  math::ExactExprs &x = exact();
  const math::XId density = x.mul(x.number(*math::Rational::fraction(math::Integer(81), math::Integer(32))),
                                  x.sqrt(x.number(math::Rational(6))));
  const math::XId momentum = x.number(*math::Rational::fraction(math::Integer(81), math::Integer(16)));
  // digits (h, l), the first highest: keys 000, 001, 010, 100 in base 4 are the low bits l_d
  const std::vector<std::pair<std::uint64_t, math::XId>> values{
      {0, density}, {0b000001, momentum}, {0b000100, momentum}, {0b010000, momentum}};
  const std::vector<math::Integer> digits(3, math::Integer(4));
  const std::optional<construct::SparseDiagonal> d = firstForm(x, digits, values, density, false, kNodes);
  ASSERT_TRUE(d.has_value());
  EXPECT_EQ(d->classes.size(), 2U);
  EXPECT_EQ(d->adders.size(), 2U);
  EXPECT_TRUE(std::ranges::all_of(d->adders, [](const construct::SparseDiagonal::Adder &a) { return a.full; }));
  EXPECT_EQ(d->features.size(), 4U);
  EXPECT_TRUE(d->folded);
  const Built alone = build(6, *d, 0);
  EXPECT_EQ(alone.counts.t, 20U);
  EXPECT_EQ(alone.counts.r, 2U);
  EXPECT_EQ(alone.counts.qubits, 6U + 1 + 2 + 3); // the register, r, the carries, the tree's three ANDs
  const Built under = build(6, *d, 1);
  EXPECT_EQ(under.counts.t, 24U);
  EXPECT_EQ(under.counts.r, 2U);
  EXPECT_EQ(under.counts.qubits, 6U + 1 + 1 + 2 + 4); // and the control, and the root's child
  std::vector<std::complex<double>> want(64, 0.0);
  const double a = 81.0 / 32 * std::sqrt(6.0);
  want[0] = a;
  for (const std::uint64_t code : {0b000001U, 0b000100U, 0b010000U}) {
    want[code] = 81.0 / 16;
  }
  expectDiagonal(6, *d, want, a, "F1");
  // without the room to enumerate the register (2^6 inputs past `nodes`): the tree over the register
  const std::optional<construct::SparseDiagonal> direct = firstForm(x, digits, values, density, false, 63);
  ASSERT_TRUE(direct.has_value());
  EXPECT_TRUE(direct->adders.empty());
  EXPECT_EQ(build(6, *direct, 0).counts.t, 32U);
}

// Values a function of the bit positions' popcounts, on registers of equal and unequal components (a bit position of
// one extent across its components an orbit, the other bits alone), real and complex, sparse and dense: counted, and
// every column and the lemma checked. Orbits of 2 to 5 bits: half adders, full adders and their carries' adders.
TEST_F(SparseDiagonalTest, SymmetricValuesAreCounted) {
  math::ExactExprs &x = exact();
  std::mt19937 random(7); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  const std::vector<std::vector<std::int64_t>> registers{{2, 2},          {4, 4},    {2, 2, 2}, {4, 4, 4}, {2, 2, 2, 2},
                                                         {2, 2, 2, 2, 2}, {4, 4, 2}, {2, 4, 4}, {8, 8},    {4, 2, 4}};
  const std::vector<math::Rational> pool{math::Rational(1), math::Rational(-1), math::Rational(3),
                                         *math::Rational::fraction(math::Integer(1), math::Integer(3))};
  for (std::size_t round = 0; round < 3 * registers.size(); ++round) {
    const std::vector<std::int64_t> &shape = registers[round % registers.size()];
    std::vector<math::Integer> extents;
    std::vector<unsigned> widths;
    unsigned width = 0;
    for (const std::int64_t m : shape) {
      extents.emplace_back(m);
      widths.push_back(static_cast<unsigned>(std::bit_width(static_cast<std::uint64_t>(m - 1))));
      width += widths.back();
    }
    // an input's key: each bit position's popcount over the components of its extent, and the bits of a lone extent
    const auto key = [&](std::uint64_t input) {
      std::map<std::pair<std::int64_t, unsigned>, unsigned> counts;
      for (std::size_t c = shape.size(), at = 0; c-- > 0;) {
        for (unsigned p = 0; p < widths[c]; ++p, ++at) {
          const bool alone = std::ranges::count(shape, shape[c]) == 1;
          counts[{alone ? -static_cast<std::int64_t>(at) - 1 : shape[c], p}] += (input >> at) & 1U;
        }
      }
      return counts;
    };
    const std::uint64_t codes = std::uint64_t{1} << width;
    const bool complex = round % 3 == 1;
    const bool sparse = round % 2 == 0;
    std::map<std::map<std::pair<std::int64_t, unsigned>, unsigned>, std::size_t> valueOf; // a key's pool entry + 1
    std::vector<std::pair<std::uint64_t, math::XId>> values;
    std::vector<std::complex<double>> want(codes, 0.0);
    for (std::uint64_t input = 0; input < codes; ++input) {
      const auto [it, made] = valueOf.try_emplace(key(input), 0);
      if (made && (!sparse || random() % 3 == 0)) {
        it->second = 1 + random() % pool.size();
      }
      if (it->second == 0) {
        continue;
      }
      const math::Rational &v = pool[it->second - 1];
      const bool imaginary = complex && it->second % 2 == 0;
      values.emplace_back(input, imaginary ? x.mul(x.number(v), x.imag()) : x.number(v));
      want[input] = imaginary ? std::complex<double>(0, v.to_double()) : std::complex<double>(v.to_double(), 0);
    }
    if (values.empty()) {
      continue;
    }
    std::vector<math::XId> magnitudes;
    double bound = 0;
    for (const auto &[code, v] : values) {
      magnitudes.push_back(x.abs(v));
      bound = std::max(bound, std::abs(want[code]));
    }
    const std::string what = "round " + std::to_string(round);
    const std::optional<construct::SparseDiagonal> d =
        firstForm(x, extents, values, x.max(magnitudes), complex, kNodes);
    ASSERT_TRUE(d.has_value()) << what;
    // the first registers' rounds under up to three controls (half adders folded), the others one
    expectDiagonal(width, *d, want, bound, what, round < 3 ? 3 : 1);
  }
}

// Both forms are offered where the counted one takes fewer ANDs: it holds its carries, the register's tree none, so
// that selection weighs the T against the qubits; F1's digits on a register of three values each (the padding's code
// 3 shares its popcounts with no key: counted), and digits beside a component of one value (no bit).
TEST_F(SparseDiagonalTest, BothFormsAreOffered) {
  math::ExactExprs &x = exact();
  const math::XId density = x.mul(x.number(*math::Rational::fraction(math::Integer(81), math::Integer(32))),
                                  x.sqrt(x.number(math::Rational(6))));
  const math::XId momentum = x.number(*math::Rational::fraction(math::Integer(81), math::Integer(16)));
  const std::vector<std::pair<std::uint64_t, math::XId>> keys{
      {0, density}, {0b000001, momentum}, {0b000100, momentum}, {0b010000, momentum}};
  std::vector<std::complex<double>> want(64, 0.0);
  const double a = 81.0 / 32 * std::sqrt(6.0);
  want[0] = a;
  for (const std::uint64_t code : {0b000001U, 0b000100U, 0b010000U}) {
    want[code] = 81.0 / 16;
  }
  const std::vector<construct::SparseDiagonal> forms =
      construct::sparseDiagonal(x, std::vector<math::Integer>(3, math::Integer(3)), keys, density, false, kNodes);
  ASSERT_EQ(forms.size(), 2U);
  EXPECT_EQ(forms[0].adders.size(), 2U); // counted: 5 ANDs and 2 carries
  EXPECT_TRUE(forms[1].adders.empty());  // the register's: 8 ANDs
  EXPECT_LT(build(6, forms[0], 1).counts.t, build(6, forms[1], 1).counts.t);
  for (const construct::SparseDiagonal &d : forms) {
    expectDiagonal(6, d, want, a, d.adders.empty() ? "the register's" : "counted");
  }
  // a component of one value beside two digits of four, either place: its width 0, the digits counted
  const math::XId one = x.number(math::Rational(1));
  const math::XId half = x.number(*math::Rational::fraction(math::Integer(1), math::Integer(2)));
  for (const std::vector<std::int64_t> &shape :
       {std::vector<std::int64_t>{1, 4, 4}, std::vector<std::int64_t>{4, 1, 4}}) {
    std::vector<math::Integer> extents;
    extents.reserve(shape.size());
    for (const std::int64_t m : shape) {
      extents.emplace_back(m);
    }
    // codes on the four bits (the component of one value has none): the digits (1, 2) and (2, 1) one value, (0, 0)
    // another
    const std::vector<std::pair<std::uint64_t, math::XId>> values{{0b0110, half}, {0b1001, half}, {0b0000, one}};
    const std::vector<construct::SparseDiagonal> two =
        construct::sparseDiagonal(x, extents, values, one, false, kNodes);
    ASSERT_FALSE(two.empty()) << shape[0];
    std::vector<std::complex<double>> digits(16, 0.0);
    digits[0b0110] = digits[0b1001] = 0.5;
    digits[0] = 1.0;
    for (const construct::SparseDiagonal &d : two) {
      expectDiagonal(4, d, digits, 1.0, "a component of one value");
    }
  }
}

// Counted only where the values factor through the popcounts on every input: a value not symmetric, and the padding
// of a digit of three (its code 3 has the popcounts of 1 and 2 together), stay on the register's tree.
TEST_F(SparseDiagonalTest, OnlySymmetricValuesAreCounted) {
  math::ExactExprs &x = exact();
  const math::XId one = x.number(math::Rational(1));
  const math::XId half = x.number(*math::Rational::fraction(math::Integer(1), math::Integer(2)));
  const std::vector<math::Integer> twos(3, math::Integer(2));
  // 011 and 101 differ: not symmetric
  const std::optional<construct::SparseDiagonal> skew =
      firstForm(x, twos, {{0b011, one}, {0b101, half}, {0b110, half}}, one, false, kNodes);
  ASSERT_TRUE(skew.has_value());
  EXPECT_TRUE(skew->adders.empty());
  // symmetric: counted
  const std::optional<construct::SparseDiagonal> even =
      firstForm(x, twos, {{0b011, half}, {0b101, half}, {0b110, half}}, one, false, kNodes);
  ASSERT_TRUE(even.has_value());
  EXPECT_FALSE(even->adders.empty());
  std::vector<std::complex<double>> want(8, 0.0);
  want[0b011] = want[0b101] = want[0b110] = 0.5;
  expectDiagonal(3, *even, want, 1.0, "two of three");
  // two digits of three, the value on (1, 2) and (2, 1): the padded (3, 0) and (0, 3) share their popcounts
  const std::vector<math::Integer> threes(2, math::Integer(3));
  const std::optional<construct::SparseDiagonal> padded =
      firstForm(x, threes, {{0b0110, one}, {0b1001, one}}, one, false, kNodes);
  ASSERT_TRUE(padded.has_value());
  EXPECT_TRUE(padded->adders.empty());
}

// Folded where the root's children are fewer than the classes' gates: one class of two codes (one gate) is not, two
// classes (two gates) under a root of one child are, and a complex class's phase is a gate too; under k controls the
// folded root's child is k ANDs.
TEST_F(SparseDiagonalTest, TheRootFoldsWhereTheClassesGatesAreMore) {
  math::ExactExprs &x = exact();
  const math::XId one = x.number(math::Rational(1));
  const math::XId half = x.number(*math::Rational::fraction(math::Integer(1), math::Integer(2)));
  const std::vector<math::Integer> eight{math::Integer(8)};
  // codes 4 and 5 (the top bit 1 on both: the root one child), one value: one gate
  const std::optional<construct::SparseDiagonal> single =
      firstForm(x, eight, {{4, half}, {5, half}}, one, false, kNodes);
  ASSERT_TRUE(single.has_value());
  EXPECT_FALSE(single->folded);
  // two values: two gates
  const std::optional<construct::SparseDiagonal> two = firstForm(x, eight, {{4, half}, {5, one}}, one, false, kNodes);
  ASSERT_TRUE(two.has_value());
  EXPECT_TRUE(two->folded);
  // one value i/2 (a rotation and a phase): folded
  const std::optional<construct::SparseDiagonal> phased =
      firstForm(x, eight, {{4, x.mul(half, x.imag())}, {5, x.mul(half, x.imag())}}, one, true, kNodes);
  ASSERT_TRUE(phased.has_value());
  EXPECT_TRUE(phased->folded);
  for (const auto &[d, what] : {std::pair{&*single, "single"}, std::pair{&*two, "two"}, std::pair{&*phased, "i/2"}}) {
    std::vector<std::complex<double>> want(8, 0.0);
    want[4] = d == &*phased ? std::complex<double>(0, 0.5) : 0.5;
    want[5] = d == &*two ? 1.0 : want[4];
    expectDiagonal(3, *d, want, 1.0, what);
  }
  // under k = 1, 2, 3, 4 T an AND: the root's child k ANDs, the tree's two (the second bit, the split), r's X k − 1
  for (const unsigned k : {1U, 2U, 3U}) {
    EXPECT_EQ(build(3, *two, k).counts.t, 4U * (k + 2 + (k - 1))) << k;
  }
}

// Two codes' values exchanged: not the diagonal.
TEST_F(SparseDiagonalTest, AnExchangedDiagonalIsNotIt) {
  math::ExactExprs &x = exact();
  const std::vector<std::pair<std::uint64_t, math::XId>> right{
      {1, x.number(math::Rational(1))}, {6, x.number(*math::Rational::fraction(math::Integer(1), math::Integer(2)))}};
  const std::vector<std::pair<std::uint64_t, math::XId>> wrong{{1, right[1].second}, {6, right[0].second}};
  const std::optional<construct::SparseDiagonal> d =
      firstForm(x, {math::Integer(8)}, wrong, x.number(math::Rational(1)), false, kNodes);
  ASSERT_TRUE(d.has_value());
  const Built built = build(3, *d, 0);
  EXPECT_GT(std::abs(built.block.at(1, 1) - 1.0), 0.25);
  EXPECT_GT(std::abs(built.block.at(6, 6) - 0.5), 0.25);
}

} // namespace
} // namespace marble::compile::testing
