// Like terms (Saturate/LikeTerms.h): a sum's summands s_k·B of one class B, s_k closed rationals, collected into
// (Σ s_k)·B in the sum's class; the circuit of each headline simulated against the matrix.

#include <array>
#include <format>

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

class LikeTermsTest : public CompileFixture {
protected:
  // The program on 2 × 2 tables t = [[1, 2], [3, 4]] and u = [[5, -1], [0, 2]], %x and %y their comprehensions, then
  // `body` (its result %r); its headline, and its circuit simulated against `matrix`.
  std::string compiled(const std::string &body, const Matrix &matrix) {
    const std::string text = R"mb(!m = !marble.matrix<["2"], ["2"]>
  marble.program "" {
    marble.table @t : scalar ["4"] = ["1", "2", "3", "4"]
    marble.table @u : scalar ["4"] = ["5", "-1", "0", "2"]
    %x = marble.comp "i", "j" (#marble.scalar<"@t{$i * 2 + $j}">) : !m
    %y = marble.comp "i", "j" (#marble.scalar<"@u{$i * 2 + $j}">) : !m
)mb" + body + R"mb(
    marble.return %r : !m
  })mb";
    expectEncodesAt(text, {}, {2}, {2}, matrix);
    return headline(text, {});
  }
  static double t(const Value &r, const Value &c) { return static_cast<double>(r[0] * 2 + c[0] + 1); }
  static double u(const Value &r, const Value &c) {
    static constexpr std::array<std::array<double, 2>, 2> kU{{{5, -1}, {0, 2}}};
    return kU.at(static_cast<std::size_t>(r[0])).at(static_cast<std::size_t>(c[0]));
  }
  // [i = j xor 1]: the low bit flipped
  static bool flipped(const Value &r, const Value &c) {
    return static_cast<std::uint64_t>(r[0]) == (static_cast<std::uint64_t>(c[0]) ^ 1U);
  }
};

// X − X totals 0, which no block encoding is: left as written (an LCU at α = 2·σ₁ of the zero matrix).
TEST_F(LikeTermsTest, ATotalOfZeroIsLeft) {
  EXPECT_EQ(compiled(R"(    %s = marble.scale (#marble.scalar<"-1">) %x : !m
    %r = marble.add %x, %s : (!m, !m) -> !m)",
                     [](const Value &, const Value &) { return 0.0; }),
            "(dense⟨σ₁⟩ + -1 · dense⟨σ₁⟩)");
}

// 1e17·X + Y − 1e17·X is Y (the exactness corpus): the two of X total 0 and are dropped, Y's own leaf at σ₁(Y).
TEST_F(LikeTermsTest, ATotalOfZeroLeavesTheRest) {
  EXPECT_EQ(compiled(R"(    %a = marble.scale (#marble.scalar<"100000000000000000">) %x : !m
    %b = marble.scale (#marble.scalar<"-100000000000000000">) %x : !m
    %r = marble.add %a, %y, %b : (!m, !m, !m) -> !m)",
                     [](const Value &r, const Value &c) { return u(r, c); }),
            "dense⟨σ₁⟩");
}

// Σ_p (3·Z_p + X₀ − 3·Z_p) on Qubits n: the two of Z_p total 0, and what is left, X₀, reads no p, so
// it is not merged into the sum's class, whose nodes are under the family (the merge aborted on that invariant); the
// program compiles and is n·X₀.
TEST_F(LikeTermsTest, ATotalOfZeroUnderAFamilyLeavesAClassOfFewerFamilies) {
  const std::string q = R"(!marble.matrix<["2 ^ n"], ["2 ^ n"]>)";
  const std::string text = R"mb(marble.program "n >= 1" {
    %0 = marble.sum "p" : !marble.shape<["n"]> {
      %z = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($j >> $p & 1) * [$i == $j]">) : )mb" +
                           q + R"mb(
      %x = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1]">) : )mb" +
                           q + R"mb(
      %a = marble.scale (#marble.scalar<"3">) %z : )mb" +
                           q + R"mb(
      %b = marble.scale (#marble.scalar<"-3">) %z : )mb" +
                           q + R"mb(
      %s = marble.add %a, %x, %b : ()mb" +
                           q + ", " + q + ", " + q + ") -> " + q + R"mb(
      marble.yield %s : )mb" +
                           q + R"mb(
    } : )mb" + q + R"mb(
    marble.return %0 : )mb" +
                           q + "\n  }";
  for (const std::int64_t n : {2, 3}) {
    expectEncodesAt(text, {{"n", n}}, {pow2(n)}, {pow2(n)},
                    [n](const Value &r, const Value &c) { return flipped(r, c) ? static_cast<double>(n) : 0.0; });
  }
}

// On a parametric register: X + X is 2·X.
const std::string kType = R"(!marble.matrix<["2 ^ n"], ["2 ^ n"]>)";

// The program on Qubits n (n ≥ 1) of x = the flip of the low bit and `body`, its result %r.
std::string onQubits(const std::string &body) {
  return R"mb(marble.program "n >= 1" {
    %x = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1]">) : )mb" +
         kType + "\n" + body + "\n    marble.return %r : " + kType + "\n  }";
}

// A summand s·X, as its text.
std::string scaled(const std::string &name, const std::string &factor) {
  return "    %" + name + " = marble.scale (#marble.scalar<\"" + factor + "\">) %x : " + kType + "\n";
}

// X + 2·X is 3·X: one leaf at α = 3·σ₁, where the sum as written was an LCU of two. On Qubits n, where no dense block
// of the whole ties it (over a parameter-free table the class's own dense does).
TEST_F(LikeTermsTest, ASummandAndItsMultiple) {
  const std::string text =
      onQubits(scaled("s", "2") + "    %r = marble.add %x, %s : (" + kType + ", " + kType + ") -> " + kType);
  EXPECT_EQ(headline(text, {{"n", 3}}), "3 · map⟨⊕ k⟩");
  expectEncodesAt(text, {{"n", 3}}, {8}, {8}, [](const Value &r, const Value &c) { return flipped(r, c) ? 3.0 : 0.0; });
}

// X + Y − X + 2·Y on Qubits n, Y the identity: X's two dropped and Y's two collected, in one application of the rule:
// one leaf, no LCU (over parameter-free tables the class's own dense ties it).
TEST_F(LikeTermsTest, ATotalOfZeroBesideTwoOthers) {
  const std::string text = onQubits(R"(    %y = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : )" + kType +
                                    "\n" + scaled("a", "-1") + R"(    %b = marble.scale (#marble.scalar<"2">) %y : )" +
                                    kType + "\n" + "    %r = marble.add %x, %y, %a, %b : (" + kType + ", " + kType +
                                    ", " + kType + ", " + kType + ") -> " + kType);
  const std::string h = headline(text, {{"n", 3}});
  EXPECT_EQ(h.find(" + "), std::string::npos) << h;
  expectEncodesAt(text, {{"n", 3}}, {8}, {8}, [](const Value &r, const Value &c) { return r[0] == c[0] ? 3.0 : 0.0; });
}

TEST_F(LikeTermsTest, OnAParametricRegister) {
  const std::string twice = onQubits("    %r = marble.add %x, %x : (" + kType + ", " + kType + ") -> " + kType);
  EXPECT_EQ(headline(twice, {{"n", 3}}), "2 · map⟨⊕ k⟩");
  expectEncodesAt(twice, {{"n", 3}}, {8}, {8},
                  [](const Value &r, const Value &c) { return flipped(r, c) ? 2.0 : 0.0; });
}

// X + 2·Y + 3/2·X on Qubits n, Y the identity: the two of X collected, Y's left as it is (on parameter-free tables the
// whole sum's dense block is the headline: SelectionCompressed.cpp's densed).
TEST_F(LikeTermsTest, TheSharedClassOnly) {
  const std::string text =
      onQubits(R"(    %y = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : )" + kType + "\n" +
               R"(    %a = marble.scale (#marble.scalar<"2">) %y : )" + kType + "\n" + scaled("b", "3 / 2") +
               "    %r = marble.add %x, %a, %b : (" + kType + ", " + kType + ", " + kType + ") -> " + kType);
  const std::string h = headline(text, {{"n", 3}});
  EXPECT_NE(h.find("5/2"), std::string::npos) << h;
  EXPECT_EQ(h.find("3/2"), std::string::npos) << h;
  expectEncodesAt(text, {{"n", 3}}, {8}, {8}, [](const Value &r, const Value &c) {
    return (flipped(r, c) ? 2.5 : 0.0) + (r[0] == c[0] ? 2.0 : 0.0);
  });
}

// The example: X + n·X + X/2 on Qubits n is (n + 3/2)·X, one map at 0 T + 0 R, not an LCU of 3/2·X and n·X.
TEST_F(LikeTermsTest, ASymbolicCoefficientIsCollected) {
  const std::string text = onQubits(scaled("a", "n") + scaled("b", "1 / 2") + "    %r = marble.add %x, %a, %b : (" +
                                    kType + ", " + kType + ", " + kType + ") -> " + kType);
  EXPECT_EQ(headline(text, {{"n", 3}}), "3/2 + n · map⟨⊕ k⟩");
  const std::optional<compiler::ResultReport> h = report(text, {{"n", "3"}});
  ASSERT_TRUE(h.has_value()) << diagnostics_;
  EXPECT_EQ(h->t.at.front(), "0");
  EXPECT_EQ(h->r.at.front(), "0");
  for (const std::int64_t n : {1, 2, 3}) {
    expectEncodesAt(text, {{"n", n}}, {pow2(n)}, {pow2(n)},
                    [n](const Value &r, const Value &c) { return flipped(r, c) ? static_cast<double>(n) + 1.5 : 0.0; });
  }
}

// Totals with 2^n, 1/n and 1/(n + 1), and a negative total: each decided nonzero on n ≥ 1 and collected into one map,
// every circuit the matrix. (1/(n − 3) on n ≥ 1 reaches s/0 = 0 at n = 3: the obligations pass rejects the program, and
// the decider, asked directly, leaves inv(n − 3) unbounded: AtomTable.TheInverseOfAPositiveQuantityIsBounded.)
TEST_F(LikeTermsTest, TotalsDecidedNonzeroOnTheDomain) {
  struct Case {
    std::string a;
    std::string b;
    double (*total)(double);
    bool collected;
  };
  const std::vector<Case> cases{
      {.a = "2 ^ n", .b = "1", .total = [](double n) { return std::pow(2.0, n) + 1; }, .collected = true},
      {.a = "1 / n", .b = "1", .total = [](double n) { return 1 / n + 1; }, .collected = true},
      {.a = "1 / (n + 1)", .b = "1", .total = [](double n) { return 1 / (n + 1) + 1; }, .collected = true},
      {.a = "-n", .b = "-1", .total = [](double n) { return -n - 1; }, .collected = true},
      {.a = "2 ^ n", .b = "-1 / 2", .total = [](double n) { return std::pow(2.0, n) - 0.5; }, .collected = true},
  };
  for (const Case &k : cases) {
    std::string body = scaled("a", k.a);
    body += scaled("b", k.b);
    body += "    %r = marble.add %a, %b : (";
    body += kType;
    body += ", ";
    body += kType;
    body += ") -> ";
    body += kType;
    const std::string text = onQubits(body);
    const std::string together = headline(text, {{"n", 3}});
    EXPECT_EQ(together.find(" · map⟨⊕ k⟩ + map") == std::string::npos, k.collected) << k.a << ": " << together;
    for (const std::int64_t n : {1, 2, 3, 4}) {
      expectEncodesAt(text, {{"n", n}}, {pow2(n)}, {pow2(n)}, [&](const Value &r, const Value &c) {
        return flipped(r, c) ? k.total(static_cast<double>(n)) : 0.0;
      });
    }
  }
}

// n·X − 3·X on n ≥ 1: the total is 0 at n = 3, not decided nonzero, so the summands are left as written (an LCU), and
// the circuit is the matrix at every size, 0 at n = 3.
TEST_F(LikeTermsTest, ATotalThatVanishesSomewhereIsLeft) {
  const std::string text = onQubits(scaled("a", "n") + scaled("b", "-3") + "    %r = marble.add %a, %b : (" + kType +
                                    ", " + kType + ") -> " + kType);
  EXPECT_NE(headline(text, {{"n", 3}}).find(" + "), std::string::npos) << headline(text, {{"n", 3}});
  for (const std::int64_t n : {1, 2, 3, 4}) {
    expectEncodesAt(text, {{"n", n}}, {pow2(n)}, {pow2(n)},
                    [n](const Value &r, const Value &c) { return flipped(r, c) ? static_cast<double>(n - 3) : 0.0; });
  }
}

} // namespace
} // namespace marble::compile::testing
