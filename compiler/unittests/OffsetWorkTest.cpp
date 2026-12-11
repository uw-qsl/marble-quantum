// Exponents of any size cost their bits, never their values: a prime's
// power keeps a constant past kMaxSplitDegree in its exponent, so Range (2^(n - K)) on
// n >= K holds no number of K bits; and the certificate's threshold search in 2^n decides its signs as sums of powers
// of two (Decided.cpp), so a huge offset or slope is a threshold as a small one is. Counted in steps and bits, never
// in seconds.

#include <array>
#include <format>
#include <string>

#include "Certify/Decided.h"
#include "Certify/Failures.h"
#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

// How much more work an offset of 2^100 may do than one of 2^20: the literal's bits, five times as many, in a few of
// the steps.
constexpr std::uint64_t kRatio = 4;

constexpr std::string_view kTwo100 = "1267650600228229401496703205376";

// The identity on Range (2^(n - K)) on n >= K.
std::string identity(std::string_view k) {
  const std::string type = std::format(R"t(!marble.matrix<["2^(n - {0})"], ["2^(n - {0})"]>)t", k);
  return std::format(R"mb(marble.program "n >= {0}" {{
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : {1}
    marble.return %0 : {1}
  }})mb",
                     k, type);
}

// A weight on Range (2^(n - K)) on n >= K, N its size in the weight's text.
std::string onRange(std::string_view k, std::string weight) {
  const std::string size = "2^(n - " + std::string(k) + ")";
  for (std::size_t at = weight.find('N'); at != std::string::npos; at = weight.find('N', at + size.size())) {
    weight.replace(at, 1, size);
  }
  const std::string type = R"(!marble.matrix<[")" + size + R"("], [")" + size + R"("]>)";
  return R"mb(marble.program "n >= )mb" + std::string(k) + R"mb(" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
         weight + R"mb(">) : )mb" + type + R"mb(
    marble.return %0 : )mb" +
         type + R"mb(
  })mb";
}

class OffsetWorkTest : public CompileFixture {
protected:
  // The program at n = K + `above`, lowering off: its report's first frontier member and the work.
  std::optional<std::pair<compiler::ResultReport, Compiled::Work>> at(const std::string &text, std::string_view k,
                                                                      std::int64_t above) {
    Request request;
    request.lower = false;
    request.targets.push_back({{"n", (*math::Integer::from_decimal(k) + math::Integer(above)).text()}});
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c.has_value() || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << k << ": " << diagnostics_;
      return std::nullopt;
    }
    return std::pair((*c)->report().frontier.front(), (*c)->work());
  }
};

// At n = K + 3 the block is the identity on 8 values: its circuit is written at every K, with the same work.
TEST_F(OffsetWorkTest, AFarOffsetCostsItsBitsNotItsValue) {
  constexpr std::array powers{20U, 40U, 60U, 80U, 100U};
  std::vector<Compiled::Work> work;
  for (const unsigned power : powers) {
    const math::Integer offset = math::power2(power);
    const std::string k = offset.text();
    const math::Integer at = offset + math::Integer(3);
    Request request;
    request.targets.push_back({{"n", at.text()}});
    std::optional<std::unique_ptr<Compiled>> c = compile(identity(k), request);
    ASSERT_TRUE(c.has_value()) << k << ": " << diagnostics_;
    const compiler::Report &report = (*c)->report();
    ASSERT_EQ(report.circuits.size(), 1U) << k;
    EXPECT_FALSE(report.circuits.front().refusal.has_value())
        << k << ": " << report.circuits.front().refusal.value_or("");
    EXPECT_EQ(report.circuits.front().qubits, 3U) << k;
    EXPECT_TRUE((*c)->circuits().front()) << k;
    work.push_back((*c)->work());
  }
  for (std::size_t i = 1; i < work.size(); ++i) {
    EXPECT_LE(work[i].steps, kRatio * work[0].steps) << i;
    EXPECT_EQ(work[i].classes, work[0].classes) << i;
  }
  // The upper half measures growth with the written offset's bit width. An exact constant certificate
  // can reduce the bit count at the smallest sizes without changing this growth.
  constexpr auto middle = powers.size() / 2;
  for (std::size_t i = middle + 1; i < powers.size(); ++i) {
    EXPECT_LE(4 * work[i].bits * (powers[middle] + 1), 5 * work[middle].bits * (powers[i] + 1)) << powers[i];
  }
}

// The periodic Laplacian on Range (2^(n - K)) takes one realization at every K (the map sum, its cyclic shifts under
// the sum's controls folded, at α 4 as the circulant symbol, which it undercuts in T + R), lo 4 and C 1, with the same
// work, at the K where another route would be taken: K = 4094 to 4096 (two forms of one size across the fold's limit),
// 1 <= K <= 4093 (the size's coefficient 2^-K no power of 2), and K = 2^64 (an int64 in the circulant's divisibility
// thresholds).
TEST_F(OffsetWorkTest, ThePeriodicLaplacianTakesOneRealizationAtEveryOffset) {
  const std::string weight = "[$j == ($i + 1) mod N] - 2 * [$i == $j] + [$j == ($i - 1) mod N]";
  std::optional<std::uint64_t> first;
  std::optional<std::string> realization;
  for (const std::string_view k : {std::string_view("1"), std::string_view("4095"), std::string_view("4097"),
                                   std::string_view("18446744073709551616"), kTwo100}) {
    const auto got = at(onRange(k, weight), k, 3);
    ASSERT_TRUE(got.has_value()) << k;
    realization = realization.value_or(got->first.realization);
    EXPECT_EQ(got->first.realization, *realization) << k;
    ASSERT_FALSE(got->first.certificates.empty()) << k;
    EXPECT_EQ(got->first.certificates.front().lo.decimal, "4.000000000") << k;
    EXPECT_EQ(got->first.certificates.front().verdicts.constant, "1") << k;
    first = first.value_or(got->second.steps);
    EXPECT_LE(got->second.steps, kRatio * *first) << k;
  }
}

// The order-4 first derivative on Range (2^(n - K)), where the circulant symbol is strictly the least α (1.372 against
// the map sum's 1.5), is that symbol at every K with the same work: the circulant's thresholds at the K above.
TEST_F(OffsetWorkTest, TheFirstDerivativeIsACirculantAtEveryOffset) {
  const std::string weight = "2/3 * ([$j == ($i + 1) mod N] - [$j == ($i - 1) mod N]) - 1/12 * ([$j == ($i + 2) mod N] "
                             "- [$j == ($i - 2) mod N])";
  std::optional<std::uint64_t> first;
  for (const std::string_view k : {std::string_view("1"), std::string_view("4095"), std::string_view("4097"),
                                   std::string_view("18446744073709551616"), kTwo100}) {
    const auto got = at(onRange(k, weight), k, 3);
    ASSERT_TRUE(got.has_value()) << k;
    EXPECT_NE(got->first.realization.find("symbol⟨circulant⟩"), std::string::npos)
        << k << ": " << got->first.realization;
    first = first.value_or(got->second.steps);
    EXPECT_LE(got->second.steps, kRatio * *first) << k;
  }
}

// the Dirichlet Laplacian keeps its bounds (the Ritz value's lo, C = 17/16) at every K, with the same work: the
// coefficients 2^(-K d) of a folded size must not push the bounds' algebra past its budgets (from K = 48 they did,
// to lo 2 and C 2).
TEST_F(OffsetWorkTest, TheDirichletLaplacianKeepsItsBoundsAtEveryOffset) {
  const std::string weight = "[$j == $i + 1] - 2 * [$i == $j] + [$j + 1 == $i]";
  std::optional<std::pair<compiler::ResultReport, Compiled::Work>> first;
  for (const std::string_view k : {std::string_view("1"), std::string_view("48"), kTwo100}) {
    const auto got = at(onRange(k, weight), k, 5);
    ASSERT_TRUE(got.has_value()) << k;
    if (!first) {
      first = got;
      ASSERT_FALSE(first->first.certificates.empty());
      continue;
    }
    ASSERT_EQ(got->first.certificates.size(), first->first.certificates.size()) << k;
    for (std::size_t at = 0; at < got->first.certificates.size(); ++at) {
      EXPECT_EQ(got->first.certificates[at].lo.decimal, first->first.certificates[at].lo.decimal) << k;
      EXPECT_EQ(got->first.certificates[at].verdicts.constant, first->first.certificates[at].verdicts.constant) << k;
    }
    EXPECT_LE(got->second.steps, kRatio * first->second.steps) << k;
  }
}

// a weight whose constant is a huge power compiles with the power a symbol, 2^(-2^100), its work a few
// hundred steps, not a number of the exponent's size: 2.0^(i - K) is not split into the number 2^-K.
TEST_F(OffsetWorkTest, AHugeConstantPowerIsASymbol) {
  for (const std::string &weight :
       {std::string("[$i == $j] * 2.0 ^ ($i - ") + std::string(kTwo100) + ")",
        std::string("[$i == $j] * 2.0 ^ (n - ") + std::string(kTwo100) + ") * 2.0 ^ (-1 * n)"}) {
    const auto got = at(onRange(kTwo100, weight), kTwo100, 3);
    ASSERT_TRUE(got.has_value()) << weight;
    EXPECT_LE(got->second.bits, 4 * 128U) << weight; // the literal's bits, a few times
  }
}

// [2^K mod 3 == 1] costs steps by its bits, not linear in K: a constant past any number div and mod a constant by its
// residue, the evaluator's residues by modular exponentiation, a constant power by the one rule (constant_power): the
// bracket is 1 at every K, the same work. (-2)^K and 6.0^7000000 are not refused for their size.
TEST_F(OffsetWorkTest, AConstantPowersResidueCostsItsBits) {
  std::optional<std::uint64_t> first;
  for (const std::string_view k : {std::string_view("33554432"), std::string_view("2147483648"), kTwo100}) {
    for (const std::string &weight :
         {std::format("[$i == $j] * [2 ^ {} mod 3 == 1]", k), std::format("[$i == $j] * [(-2) ^ {} mod 3 == 1]", k)}) {
      const auto got = at(onRange("0", weight), "0", 3);
      ASSERT_TRUE(got.has_value()) << weight;
      first = first.value_or(got->second.steps);
      EXPECT_LE(got->second.steps, kRatio * *first) << weight;
      EXPECT_LE(got->second.bits, 4 * 128U) << weight;
    }
  }
  EXPECT_TRUE(at(onRange("0", "[$i == $j] * 6.0 ^ 7000000"), "0", 3).has_value());
}

} // namespace
} // namespace marble::compile::testing

namespace marble::certify {
namespace {

using math::Integer;
using math::PolyId;

Integer at(std::string_view decimal, std::int64_t plus) { return *Integer::from_decimal(decimal) + Integer(plus); }

// The least n from which polynomials in 2^n with exponents of any size hold, each sign a sum of powers of two: no
// number 2^(2^100) and no polynomial of degree 1,000 held densely.
TEST(DecidedPowersTest, HugeExponentsAreThresholdsToo) {
  using compile::testing::kTwo100;
  Failures failures;
  math::Context far(*math::Domain::parse(std::format("n >= {}", kTwo100)));
  // t = 2^(n - 2^100): t² − 40 t − 1 >= 0 from t >= 40.03…, so n = 2^100 + 6 (one change of sign: exact)
  const PolyId quadratic = *far.parse(std::format("2^(2 * n - 2 * {0}) - 40 * 2^(n - {0}) - 1", kTwo100));
  const std::optional<Thresholds> from = leastFrom(far, failures, {quadratic}, {});
  ASSERT_TRUE(from.has_value());
  EXPECT_EQ(from->at("n"), at(kTwo100, 6));
  // (t − 1)(t − 2) >= 0 at every t = 2^(n - 2^100), two changes of sign: held from 2^100 + 2 at the latest (the sums
  // from the top, a sufficient test: t = 4 is where they are all nonnegative), and sound there
  const PolyId twice = *far.parse(std::format("2^(2 * n - 2 * {0}) - 3 * 2^(n - {0}) + 2", kTwo100));
  const std::optional<Thresholds> roots = leastFrom(far, failures, {twice}, {});
  ASSERT_TRUE(roots.has_value());
  EXPECT_GE(roots->at("n"), at(kTwo100, 0));
  EXPECT_LE(roots->at("n"), at(kTwo100, 2));
  // a slope of 1,000: 2^(1000 n) − 3·2^(999 n) = 2^(999 n) (2^n − 3) >= 0 from n = 2, and 2^(2000 n) − 3·2^(1000 n) + 2
  // = (2^(1000 n) − 1)(2^(1000 n) − 2) >= 0 from the minimum 1 (the sums from the top hold at 2^1)
  math::Context steep(*math::Domain::parse("n >= 1"));
  const std::optional<Thresholds> slope =
      leastFrom(steep, failures, {*steep.parse("2^(1000 * n) - 3 * 2^(999 * n)")}, {});
  ASSERT_TRUE(slope.has_value());
  EXPECT_EQ(slope->at("n"), Integer(2));
  const std::optional<Thresholds> wide =
      leastFrom(steep, failures, {*steep.parse("2^(2000 * n) - 3 * 2^(1000 * n) + 2")}, {});
  ASSERT_TRUE(wide.has_value());
  EXPECT_EQ(wide->at("n"), Integer(1));
  // a negative leading term is no threshold, found at once
  EXPECT_FALSE(leastFrom(steep, failures, {*steep.parse("5 - 2^(1000 * n)")}, {}).has_value());
  EXPECT_FALSE(failures.first().has_value());
}

} // namespace
} // namespace marble::certify
