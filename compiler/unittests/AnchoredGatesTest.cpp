// The words route's one-qubit normal form (Construct/AnchoredGates.h): every sequence of 1 to 5 gates over
// {I, X, Y, Z, S, S†} (9,330 of them) normalized from the coefficient 1 is exactly its product, at most two
// gates (one gate, or X and a diagonal in either order), and without a phase wherever such a form has none (a phase
// costs the word a gate). Forms with Y beside a diagonal are not asked for: Y·Z = i·X would cost four gates a leaf
// where X and one phase a word do.

#include <array>

#include <gtest/gtest.h>

#include "Construct/AnchoredGates.h"

namespace marble::construct {
namespace {

using circuit::Mono;
using math::XId;

constexpr std::array<Mono, 6> kGates{Mono::I, Mono::X, Mono::Y, Mono::Z, Mono::S, Mono::Sd};

class AnchoredGatesTest : public ::testing::Test {
protected:
  // the gates applied in order, the first first
  Gate2 of(const std::vector<Mono> &gs) const {
    Gate2 m = gates_.matrix(Mono::I);
    for (const Mono g : gs) {
      m = gates_.product(gates_.matrix(g), m);
    }
    return m;
  }
  bool equal(const Gate2 &a, const Gate2 &b, XId s) {
    for (std::size_t r = 0; r < 2; ++r) {
      for (std::size_t c = 0; c < 2; ++c) {
        if (x_.equals(a[r][c], x_.mul(s, b[r][c])) != math::Truth::yes) {
          return false;
        }
      }
    }
    return true;
  }
  static bool diagonal(Mono g) { return g == Mono::Z || g == Mono::S || g == Mono::Sd; }

  math::Context ctx_;
  math::Formulas formulas_;
  math::ExactExprs x_{ctx_, formulas_};
  MonomialGates gates_{x_};
};

TEST_F(AnchoredGatesTest, EverySequenceFoldsToItsProductWithoutAPhaseWhereOneIsNotNeeded) {
  const XId one = x_.number(math::Rational(1));
  // the forms asked for: one gate, X then a diagonal, a diagonal then X
  std::vector<std::vector<Mono>> forms;
  forms.reserve(kGates.size() * 3);
  for (const Mono g : kGates) {
    forms.push_back({g});
  }
  for (const Mono d : kGates) {
    if (diagonal(d)) {
      forms.push_back({Mono::X, d});
      forms.push_back({d, Mono::X});
    }
  }
  std::size_t sequences = 0;
  for (std::size_t length = 1; length <= 5; ++length) {
    std::size_t count = 1;
    for (std::size_t k = 0; k < length; ++k) {
      count *= kGates.size();
    }
    for (std::size_t code = 0; code < count; ++code, ++sequences) {
      std::vector<Mono> in;
      for (std::size_t rest = code, k = 0; k < length; ++k, rest /= kGates.size()) {
        in.push_back(kGates[rest % kGates.size()]);
      }
      std::vector<Mono> out = in;
      XId coef = one;
      gates_.normalize(of(in), out, coef);
      const Gate2 product = of(in);
      ASSERT_TRUE(equal(product, of(out), coef)) << "sequence " << code << " of length " << length;
      ASSERT_LE(out.size(), 2U);
      if (out.size() == 2) {
        ASSERT_TRUE((out[0] == Mono::X && diagonal(out[1])) || (diagonal(out[0]) && out[1] == Mono::X))
            << "sequence " << code << " of length " << length;
      }
      const bool phaseless =
          std::ranges::any_of(forms, [&](const std::vector<Mono> &f) { return equal(product, of(f), one); });
      if (phaseless) {
        ASSERT_EQ(x_.equals(coef, one), math::Truth::yes) << "sequence " << code << " of length " << length;
      }
    }
  }
  EXPECT_EQ(sequences, 9330U);
}

} // namespace
} // namespace marble::construct
