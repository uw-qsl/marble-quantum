// A binder's value in closed form (ExactBinders.h, Denoter::closedBinder): for each kind of body the closed form takes,
// its value agrees with the body's values at each point, summed (or multiplied) as one formula with no binder, at small
// extents and many points; its steps at an extent of 2^20 and at 2^40 are within a factor of 2 of each other; and a
// body no closed form takes still has its points' value, each visited. A size polynomial's isum and iprod are read the
// same way (ExactExprs::at).

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Assignment.h"
#include "marble/math/Canonical.h"
#include "marble/math/ExactEval.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

// A body's text with `#k` for the binder's variable.
std::string with(std::string_view body, std::string_view k) {
  std::string out;
  for (std::size_t at = 0; at < body.size();) {
    if (body.substr(at, 2) == "#k") {
      out += k;
      at += 2;
    } else {
      out += body[at++];
    }
  }
  return out;
}

class BinderTest : public ::testing::Test {
protected:
  void SetUp() override {
    names.params.emplace("n", Integer(6));
    names.consts.emplace("c", exprs.number(*Rational::fraction(Integer(3), Integer(10))));
    names.consts.emplace("d", exprs.number(*Rational::fraction(Integer(-5), Integer(7))));
    names.tables.emplace("vel", Names::Table{.extents = {Integer(3)}, .entries = {read("1"), read("-1"), read("0")}});
  }
  ExprId read(std::string_view text) { return value_or_fail(parse_formula(formulas, text)); }

  // The binder `sum` (or `prod`) `$k : Range extent. body` at the point, its steps in `steps` where given.
  std::expected<XId, Error> binder(std::string_view op, std::string_view extent, std::string_view body,
                                   const Denoter::Variables &at, Powers powers = Powers::open,
                                   std::uint64_t *steps = nullptr) {
    const ExprId e = read(std::format("{} $k : Range ({}). {}", op, extent, with(body, "$k")));
    Denoter denoter(exprs, names, powers);
    const std::uint64_t before = ctx.work_spent();
    std::expected<XId, Error> value = denoter.scalar(e, at);
    if (steps != nullptr) {
      *steps = ctx.work_spent() - before;
    }
    return value;
  }
  // The same at extent E (a number), written as one formula of its E points: (body at 0) + (body at 1) + …, no binder.
  XId points(std::string_view op, int extent, std::string_view body, const Denoter::Variables &at) {
    std::string text = op == "sum" ? "0" : "1";
    for (int k = 0; k < extent; ++k) {
      text += std::format(" {} ({})", op == "sum" ? "+" : "*", with(body, std::to_string(k)));
    }
    Denoter denoter(exprs, names, Powers::numbers);
    return value_or_fail(denoter.scalar(read(text), at));
  }
  // Whether the binder agrees with its points at extent E and the point (i, j), with n = E.
  void agrees(std::string_view op, std::string_view body, int extent, std::int64_t i, std::int64_t j) {
    names.params.insert_or_assign("n", Integer(extent));
    const Denoter::Variables at{{"i", {Integer(i)}}, {"j", {Integer(j)}}};
    const std::string where = std::format("{} over Range {} of {} at i = {}, j = {}", op, extent, body, i, j);
    const std::expected<XId, Error> closed = binder(op, "n", body, at);
    ASSERT_TRUE(closed.has_value()) << where << ": " << closed.error().message;
    const XId want = points(op, extent, body, at);
    EXPECT_EQ(exprs.equals(*closed, want), Truth::yes)
        << where << ": " << exprs.text(*closed) << " where its points give " << exprs.text(want);
  }
  // Whether the binder's steps at n = 2^20 and n = 2^40 are within `factor` of each other, its value the same kind
  // (each read twice: the first interns its nodes, the second is the reading's own work).
  void flat(std::string_view op, std::string_view extent, std::string_view body, std::int64_t i, std::int64_t j,
            double factor = 2.0) {
    const Denoter::Variables at{{"i", {Integer(i)}}, {"j", {Integer(j)}}};
    std::vector<std::uint64_t> steps;
    for (const std::uint64_t bits : {20U, 40U}) {
      names.params.insert_or_assign("n", power2(bits));
      std::uint64_t spent = 0;
      ASSERT_TRUE(binder(op, extent, body, at).has_value()) << body << " at n = 2^" << bits;
      const std::expected<XId, Error> value = binder(op, extent, body, at, Powers::open, &spent);
      ASSERT_TRUE(value.has_value()) << body << " at n = 2^" << bits << ": " << value.error().message;
      steps.push_back(spent);
    }
    const std::string where = std::format("{} over Range {} of {} at i = {}, j = {}: {} steps at 2^20, {} at 2^40", op,
                                          extent, body, i, j, steps[0], steps[1]);
    EXPECT_LE(static_cast<double>(steps[1]), factor * static_cast<double>(std::max<std::uint64_t>(steps[0], 1)))
        << where;
    EXPECT_LE(static_cast<double>(steps[0]), factor * static_cast<double>(std::max<std::uint64_t>(steps[1], 1)))
        << where;
  }

  Formulas formulas;
  Context ctx;
  ExactExprs exprs{ctx, formulas};
  Names names;
};

const std::vector<std::pair<std::int64_t, std::int64_t>> kPoints{{0, 0},  {1, 0},  {0, 5},   {5, 4},
                                                                 {9, 13}, {22, 6}, {37, 37}, {12, 44}};

// 1. A body that reads no k: E·v, v^E.
TEST_F(BinderTest, ABodyThatReadsNoVariable) {
  for (const std::string_view body : {"@c * $i + 1", "[$i < $j] * @d", "$i xor $j"}) {
    for (const auto &[i, j] : kPoints) {
      for (const int extent : {1, 4, 9}) {
        agrees("sum", body, extent, i, j);
        agrees("prod", body, extent, i, j);
      }
    }
    flat("sum", "n", body, 5, 4);
    flat("prod", "n", body, 5, 4);
    flat("prod", "2 ^ n", body, 5, 4); // an extent of 2^(2^40): the power open
  }
}

// 2. A polynomial body: its canonical form (closedSum) at the top, Faulhaber's sums on a piece below a binder.
TEST_F(BinderTest, APolynomialBody) {
  for (const std::string_view body : {"#k * #k + $i * #k + 1", "(#k + $j) * (#k - 2) * @c", "#k ^ 3 + (#k + 1) ^ 2"}) {
    for (const auto &[i, j] : kPoints) {
      for (const int extent : {1, 5, 12}) {
        agrees("sum", body, extent, i, j);
      }
    }
    flat("sum", "n", body, 5, 4);
    flat("sum", "2 ^ n", body, 5, 4);
  }
  // inside a binder whose points are visited (its canonical form is not taken there): read in pieces
  for (const auto &[i, j] : kPoints) {
    agrees("sum", "[#k < 3] * (sum $m : Range (n). $m * #k + $i)", 8, i, j);
    agrees("sum", "[#k < $i] * #k ^ 2 + [#k >= $i] * (#k + $j) ^ 2", 15, i, j);
  }
  flat("sum", "n", "[#k < $i] * #k ^ 2 + [#k >= $i] * (#k + $j) ^ 2", 5, 4);
  flat("sum", "2 ^ n", "[#k < $i] * #k ^ 2 + [#k >= $i] * (#k + $j) ^ 2", 5, 4);
}

// 2b. A power of a polynomial in k by a large exponent m. Over no more points than the product has terms, the points
// are the shorter sum (each a power, open where long), so the steps do not follow m. Over more points the closed form
// is taken, on numbers as one number: its steps grow with m no faster than a product of two polynomials of degree m
// does (the sum's polynomial is one such product, never a row of Faulhaber's coefficients for each degree).
TEST_F(BinderTest, AHighPowerOverFewPointsIsItsPoints) {
  const Denoter::Variables at{{"i", {Integer(0)}}, {"j", {Integer(0)}}};
  names.params.insert_or_assign("n", Integer(8));
  std::vector<std::uint64_t> steps;
  for (const int exponent : {64, 1024}) {
    const std::string body = std::format("(#k + 1) ^ {}", exponent);
    ASSERT_TRUE(binder("sum", "n", body, at).has_value()) << body; // interns its nodes
    std::uint64_t spent = 0;
    const std::expected<XId, Error> value = binder("sum", "n", body, at, Powers::open, &spent);
    ASSERT_TRUE(value.has_value()) << body << ": " << value.error().message;
    EXPECT_EQ(exprs.equals(*value, points("sum", 8, body, at)), Truth::yes) << body;
    steps.push_back(std::max<std::uint64_t>(spent, 1));
  }
  // the exponents' ratio is 16: a power's own work follows its exponent's bits, the product's its square and more
  EXPECT_LE(steps[1], 16 * steps[0]) << steps[0] << " steps at the exponent 64, " << steps[1] << " at 1,024";
}

TEST_F(BinderTest, AHighPowerOverManyPointsIsOneNumber) {
  for (const std::string_view body :
       {"(#k + 1) ^ 30", "(2 * #k - 3) ^ 13 * (#k + $i)", "(#k * #k + 1) ^ 9 - #k ^ 17", "((#k + 1) / 3) ^ 21"}) {
    for (const auto &[i, j] : kPoints) {
      agrees("sum", body, 45, i, j); // more points than any of them has terms
    }
  }
  const Denoter::Variables at{{"i", {Integer(0)}}, {"j", {Integer(0)}}};
  names.params.insert_or_assign("n", power2(40));
  std::vector<std::uint64_t> steps;
  for (const int exponent : {256, 512, 1024}) {
    const std::string body = std::format("(#k + 1) ^ {}", exponent);
    ASSERT_TRUE(binder("sum", "n", body, at).has_value()) << body; // interns its nodes
    std::uint64_t spent = 0;
    const std::expected<XId, Error> value = binder("sum", "n", body, at, Powers::open, &spent);
    ASSERT_TRUE(value.has_value()) << body << ": " << value.error().message;
    EXPECT_TRUE(exprs.rational(*value).has_value())
        << body << ": no number, " << exprs.text(*value).size() << " characters";
    steps.push_back(std::max<std::uint64_t>(spent, 1));
  }
  for (std::size_t k = 0; k + 1 < steps.size(); ++k) { // the exponent doubled
    EXPECT_LE(static_cast<double>(steps[k + 1]), testing::kQuadratic * static_cast<double>(steps[k]))
        << steps[k] << " steps, then " << steps[k + 1] << " at twice the exponent";
  }
}

// 2c. A product of f sums of two waves has 2^f waves. Past the forms the reading holds for a body of its size it is
// left to its points: the expressions made for it grow with f, where the waves' would grow with 2^f (twelve factors
// made 4,096 waves, each found by a scan of the others).
TEST_F(BinderTest, AProductOfManyGeometricFactorsIsLeftToItsPoints) {
  const Denoter::Variables at{{"i", {Integer(0)}}, {"j", {Integer(0)}}};
  const auto made = [&](std::size_t factors) {
    constexpr std::array<int, 12> kPrimes{2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    std::string body = "1.0";
    for (std::size_t f = 0; f < factors; ++f) {
      body += std::format(" * (1.0 + {}.0 ^ #k)", kPrimes[f]);
    }
    names.params.insert_or_assign("n", Integer(128)); // more points than the body has nodes
    const std::size_t before = exprs.size();
    const std::expected<XId, Error> value = binder("sum", "n", body, at);
    EXPECT_TRUE(value.has_value()) << body;
    const std::size_t nodes = exprs.size() - before;
    if (value.has_value()) {
      EXPECT_EQ(exprs.equals(*value, points("sum", 128, body, at)), Truth::yes) << body;
    }
    return nodes;
  };
  const std::size_t few = made(6);
  const std::size_t many = made(12);
  EXPECT_LE(static_cast<double>(many), 2 * testing::kLinear * static_cast<double>(std::max<std::size_t>(few, 1)))
      << few << " expressions made for six factors, " << many << " for twelve";
}

// 2c'. The limit on a product's waves is on its DISTINCT ratios: (1 + (1/2)^k)^12 has 13 of them, the powers of 1/2
// its binomial terms share, however many pairs of ratios its squarings multiply (45 for the last); it closes, at every
// extent, where a count of the pairs left it to its points (and a size past any budget with no value: alpha 4,096
// times the sum's). The same with two bases, whose ratios coincide in part.
TEST_F(BinderTest, APowerOfAGeometricSumHasItsDistinctRatios) {
  const Denoter::Variables at{{"i", {Integer(0)}}, {"j", {Integer(0)}}};
  for (const std::string_view body :
       {"(1 + 0.5 ^ #k) ^ 12", "(1 + 0.5 ^ #k) ^ 7 * (2 + 0.25 ^ #k) ^ 5", "(3 - 2 ^ #k) ^ 9 * (1 + 4 ^ #k) ^ 3"}) {
    for (const int extent : {1, 2, 5, 40}) {
      names.params.insert_or_assign("n", Integer(extent));
      const ExprId e = read(std::format("sum $k : Range (n). {}", with(body, "$k")));
      Denoter denoter(exprs, names, Powers::open);
      const std::expected<std::optional<XId>, Error> closed = denoter.closedScalar(e, at);
      ASSERT_TRUE(closed.has_value()) << body << " over Range " << extent << ": " << closed.error().message;
      if (!closed->has_value()) { // fewer points than the power has terms: its points are the shorter sum
        EXPECT_LT(extent, 40) << body << " over Range " << extent << ": no closed form";
        continue;
      }
      const XId want = points("sum", extent, body, at);
      EXPECT_EQ(exprs.equals(**closed, want), Truth::yes)
          << body << " over Range " << extent << ": " << exprs.text(**closed) << " where its points give "
          << exprs.text(want);
    }
  }
}

// 2d. A crossing between two points. A comparison of a k-linear side with a fraction in it turns between two points
// ([k + 3/10 >= 2] from k = 2 on; [2k > 5] from k = 3 on): the range is cut at the first point past the crossing, and
// each closed form is its points' value. The integer operations on such sides ((k + 3/10) div 1) have no form (2d'):
// read here too, each its points' value by the visit.
TEST_F(BinderTest, ACrossingBetweenTwoPointsIsCutAtThePointPastIt) {
  const Denoter::Variables at{{"i", {Integer(0)}}, {"j", {Integer(0)}}};
  std::size_t closedForms = 0;
  for (const std::string_view body :
       {"[#k + @c >= 2] * 7 + #k", "[2 * #k > 5] * (#k + 1)", "[#k - @d < 3] * 2 ^ #k",
        "[3 * #k + @c != 6] + [#k + @d <= 1]", "if 2 * #k + @c < 7 then #k else 3", "(#k + @c) div 1",
        "(#k + @d) div 1", "@c * (1 << (#k + @c))", "((#k + @c) << 1)", "(#k + @c) mod 3", "(#k + @c) div 2",
        "[(#k + @c) div 1 == 1] * 7 + ((#k + @d) div 1)"}) {
    for (const int extent : {1, 2, 3, 4, 5, 8}) {
      names.params.insert_or_assign("n", Integer(extent));
      const ExprId e = read(std::format("sum $k : Range (n). {}", with(body, "$k")));
      const XId want = points("sum", extent, body, at);
      const std::expected<XId, Error> visited = binder("sum", "n", body, at);
      ASSERT_TRUE(visited.has_value()) << body << " over Range " << extent << ": " << visited.error().message;
      EXPECT_EQ(exprs.equals(*visited, want), Truth::yes)
          << body << " over Range " << extent << ": " << exprs.text(*visited) << " where its points give "
          << exprs.text(want);
      Denoter denoter(exprs, names, Powers::open);
      const std::expected<std::optional<XId>, Error> closed = denoter.closedScalar(e, at);
      ASSERT_TRUE(closed.has_value()) << body << " over Range " << extent << ": " << closed.error().message;
      if (!closed->has_value()) {
        continue; // no closed form: its points are visited, as above
      }
      ++closedForms;
      EXPECT_EQ(exprs.equals(**closed, want), Truth::yes)
          << body << " over Range " << extent << ": " << exprs.text(**closed) << " where its points give "
          << exprs.text(want);
    }
  }
  EXPECT_GT(closedForms, 0U) << "no body closed: nothing was compared";
}

// 2d'. The rules of the integer operations (shifts, bits, div, mod, parity, a number's digits) read operands
// proved whole, and what a piece's reading keeps is that piece's: a digit count of the dividend on ONE piece (the
// dividend ((19 >> k) & 1) is 1 on a piece and 0 on the next), a digit's position k + 1/2 (no position), a rest 1/2
// under mod 1 (not 0). Each closed form its points' value, or none.
TEST_F(BinderTest, TheIntegerRulesReadWholeOperandsAndEachPiecesOwnValues) {
  const Denoter::Variables at{{"i", {Integer(0)}}, {"j", {Integer(44)}}};
  for (const std::string_view body :
       {"((19 >> #k) & 1) div (2 ^ #k)", "((19 >> #k) & 1) mod (2 ^ #k)", "((21 >> #k) & 3) div (2 ^ #k)",
        "(($j >> #k) & 1) div (2 ^ #k)", "((3 >> #k) & 1) mod (3 ^ #k)", "@c * ((3 div (2 ^ (#k + @c))) mod 2)",
        "@c * ((((2 ^ #k) + @c) mod 1) div @c)", "((#k + @c) xor 0)", "((#k + @d) & 7)", "(#k + @c) >> 1",
        "((2 ^ #k) + @c) >> #k", "(5 << (#k + @c))", "parity(#k + @c)", "(19 >> (#k + @c)) & 1",
        "((2 ^ #k) + @c) mod 2", "((2 ^ #k) + @c) div 2", "(#k + @c) mod (2 ^ #k)"}) {
    for (const std::string_view op : {"sum", "prod"}) {
      for (const int extent : {1, 2, 3, 4, 5, 8, 12}) {
        names.params.insert_or_assign("n", Integer(extent));
        const ExprId e = read(std::format("{} $k : Range (n). {}", op, with(body, "$k")));
        Denoter denoter(exprs, names, Powers::open);
        const std::expected<std::optional<XId>, Error> closed = denoter.closedScalar(e, at);
        ASSERT_TRUE(closed.has_value()) << op << " of " << body << " over Range " << extent << ": "
                                        << closed.error().message;
        if (!closed->has_value()) {
          continue; // no closed form: its points are visited
        }
        const XId want = points(op, extent, body, at);
        EXPECT_EQ(exprs.equals(**closed, want), Truth::yes)
            << op << " of " << body << " over Range " << extent << ": " << exprs.text(**closed)
            << " where its points give " << exprs.text(want);
      }
    }
  }
}

// 2e. A sum over a body that is a sum of t terms, each turning at its own point (t brackets [k < c_j]): its terms'
// sums, each term read in its own two pieces. The steps at twice the terms stay linear's (read whole, the body in t
// pieces was t readings of t terms: four times the steps at twice the terms).
TEST_F(BinderTest, ASumOfManyTermsIsItsTermsSums) {
  const Denoter::Variables at{{"i", {Integer(0)}}, {"j", {Integer(0)}}};
  const auto steps = [&](int terms) {
    std::string body = "[#k < 1]";
    for (int j = 1; j < terms; ++j) {
      body += std::format(" + [#k < {}]", (4 * j) + 1);
    }
    names.params.insert_or_assign("n", Integer(std::int64_t{8} * terms));       // more points than the body has nodes
    EXPECT_TRUE(binder("sum", "n", body, at).has_value()) << terms << " terms"; // interns its nodes
    std::uint64_t spent = 0;
    const std::expected<XId, Error> value = binder("sum", "n", body, at, Powers::open, &spent);
    EXPECT_TRUE(value.has_value()) << terms << " terms";
    if (value.has_value()) { // Σ_j (4j + 1) = t·(2t − 1)
      EXPECT_EQ(exprs.rational(*value), Rational(Integer(std::int64_t{terms} * ((2 * terms) - 1))))
          << terms << " terms";
    }
    return std::max<std::uint64_t>(spent, 1);
  };
  const std::uint64_t few = steps(32);
  const std::uint64_t many = steps(64);
  EXPECT_LE(static_cast<double>(many), testing::kLinear * static_cast<double>(few))
      << few << " steps for 32 terms, " << many << " for 64";
}

// A generated body over everything a closed form reads: sums, products, powers of a number, quotients, comparisons and
// conditionals that cut the range, floors, residues, shifts and bits, with fractions and negative numbers in any
// position and the outer variables and the size in its cuts. The same bodies for the same seed on every platform
// (SplitMix64 and a remainder, no library distribution). Built in a loop, each step wrapping what it has.
class GeneratedBody {
public:
  explicit GeneratedBody(std::uint64_t seed) : state_(seed) {}

  // A sum's body: one to three chains of operations, joined.
  std::string summand() {
    std::string body = wrapped();
    for (std::size_t more = below(3); more > 0; --more) {
      body = std::format("({} {} {})", body, pick({"+", "+", "-", "*"}), wrapped());
    }
    return body;
  }
  // A product's factor: short, its values of a size the points can be multiplied at.
  std::string factor() {
    switch (below(6)) {
    case 0:
      return std::format("({} ^ {})", ratio(), linear());
    case 1:
      return "((#k + 1) / (#k + 2))";
    case 2:
      return std::format("(1 + {} ^ #k)", ratio());
    case 3:
      return std::format("(if {} then {} else 1)", condition(), simple());
    case 4:
      return std::format("({} * {} ^ {})", linear(), ratio(), linear());
    default:
      return std::format("([{}] + {})", condition(), pick({"1", "2", "@c", "(-1)"}));
    }
  }

private:
  std::uint64_t next() { // SplitMix64
    state_ += 0x9E3779B97F4A7C15U;
    std::uint64_t z = state_;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9U;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBU;
    return z ^ (z >> 31U);
  }
  std::size_t below(std::size_t count) { return static_cast<std::size_t>(next() % count); }
  std::string pick(std::initializer_list<std::string_view> from) {
    return std::string(*(from.begin() + below(from.size())));
  }

  std::string number() {
    return pick({"0", "1", "1", "2", "2", "3", "4", "5", "7", "8", "11", "16", "(-1)", "(-3)", "(-8)"});
  }
  std::string fraction() { return pick({"@c", "@d", "0.5", "(-0.25)", "(1 / 3)", "(7 / 4)", "(-5 / 2)"}); }
  std::string ratio() {
    return pick({"2", "3", "0.5", "(1 / 3)", "(-2)", "(-0.5)", "(3 / 2)", "(-1)", "1", "@c", "@d", "5"});
  }
  // a·k + b, the numbers whole or not: what an exponent, a shift or a cut usually is.
  std::string linear() {
    const std::string b = below(4) == 0 ? fraction() : pick({"1", "2", "3", "4", "5", "7", "12"});
    switch (below(9)) {
    case 0:
      return "#k";
    case 1:
      return std::format("(#k + {})", b);
    case 2:
      return std::format("(#k - {})", b);
    case 3:
      return std::format("({} * #k)", pick({"2", "3", "4", "0.5", "(3 / 2)"}));
    case 4:
      return std::format("({} * #k + {})", pick({"2", "3", "0.5"}), b);
    case 5:
      return std::format("({} - #k)", b);
    case 6:
      return "(n - 1 - #k)";
    case 7:
      return "(#k - $i)";
    default:
      return std::format("({} * #k - {})", pick({"2", "3"}), b);
    }
  }
  std::string simple() {
    switch (below(8)) {
    case 0:
    case 1:
      return "#k";
    case 2:
      return number();
    case 3:
      return fraction();
    case 4:
      return pick({"$i", "$j", "n", "(n - 1)"});
    case 5:
      return std::format("({} ^ {})", ratio(), linear());
    default:
      return linear();
    }
  }
  std::string condition() {
    const std::string left = below(3) == 0 ? simple() : linear();
    const std::string right =
        below(4) == 0 ? fraction() : pick({"0", "1", "2", "3", "5", "8", "$i", "$j", "n", "(n - 2)"});
    return std::format("{} {} {}", left, pick({"<", "<=", "==", "!=", ">=", ">"}), right);
  }
  // One operand wrapped by up to four operations, each taking what the last made: a floor of a floor, a residue of a
  // shift, a bit of a quotient.
  std::string wrapped() {
    std::string term = simple();
    for (std::size_t steps = below(5); steps > 0; --steps) {
      switch (below(19)) {
      case 0:
      case 1:
        term = std::format("({} + {})", term, simple());
        break;
      case 2:
        term = std::format("({} - {})", term, simple());
        break;
      case 3:
        term = std::format("({} * {})", term, simple());
        break;
      case 4:
      case 5:
        term = std::format("({} div {})", term,
                           pick({"1", "2", "3", "4", "(-2)", "(-3)", "0", "n", "@c", "(3 / 2)", "(2 ^ #k)",
                                 "(2 ^ (#k + 1))", "(3 ^ #k)", "(2 ^ (#k + @c))"}));
        break;
      case 6:
      case 7:
        term = std::format("({} mod {})", term,
                           pick({"2", "3", "5", "7", "(-3)", "0", "n", "(-n)", "@c", "(3 / 2)", "1", "(2 ^ #k)",
                                 "(3 ^ #k)", "(2 ^ (#k + @c))"}));
        break;
      case 8:
        term = std::format("({} >> {})", term, pick({"1", "2", "(#k mod 3)", "0.5", "#k", "(#k + @c)"}));
        break;
      case 9:
        term = std::format("({} << {})", term, pick({"1", "2", "(#k mod 3)"}));
        break;
      case 10:
        term = std::format("({} & {})", term, pick({"1", "3", "7", "12"}));
        break;
      case 11:
        term = std::format("({} xor {})", term, pick({"0", "1", "5", "$j"}));
        break;
      case 12:
        term = std::format("([{}] * {})", condition(), term);
        break;
      case 13:
        term = std::format("(if {} then {} else {})", condition(), term, simple());
        break;
      case 14:
        term = std::format("({} / {})", term, pick({"2", "(-4)", "(#k + 1)", "(2 * #k + 1)", "(#k - 3)", "@d"}));
        break;
      case 15:
        term = std::format("(({} >> {}) & {})", pick({"21", "37", "1000", "$j", "(-19)"}), linear(), pick({"1", "3"}));
        break;
      case 16: // a digit by a division: its position whole, or half a place off
        term = std::format("((({} div ({} ^ {})) mod {}) + {})", pick({"3", "21", "1000", "$j"}), pick({"2", "2", "3"}),
                           below(2) == 0 ? linear() : std::format("(#k + {})", fraction()), pick({"2", "3"}), term);
        break;
      case 17: // a power beside a rest that is whole or not, under a residue, then a floor
        term = std::format("((((({} ^ #k) + {}) mod {}) div {}) + {})", pick({"2", "2", "3"}),
                           pick({"1", "5", "@c", "@d", "0.5"}), pick({"1", "1", "2", "3", "(2 ^ #k)"}),
                           pick({"1", "@c", "0.5", "2"}), term);
        break;
      default: // a digit over a growing power: the dividend another digit
        term = std::format("((({} >> #k) & {}) {} ({} ^ #k))", pick({"19", "21", "1000", "$j"}), pick({"1", "3"}),
                           pick({"div", "mod"}), pick({"2", "3"}));
        break;
      }
    }
    return term;
  }

  std::uint64_t state_;
};

// 2f. Generated bodies. Whatever closed form a reading gives is its points' value, at every extent from one point up,
// so that each of a body's cuts has extents on both sides of it: fractions and negative numbers in any position (a
// crossing between two points, a quotient that is no integer, a shift by a fraction). closedScalar visits no point,
// so every value compared is a closed form's.
TEST_F(BinderTest, GeneratedBodiesCloseToTheirPointsValues) {
  constexpr std::uint64_t kBodies = 600;
  const Denoter::Variables at{{"i", {Integer(5)}}, {"j", {Integer(44)}}};
  std::size_t closedForms = 0;
  std::size_t byDigits = 0;
  for (std::uint64_t seed = 0; seed < kBodies; ++seed) {
    GeneratedBody generated(seed);
    const std::string_view op = seed % 8 == 7 ? "prod" : "sum";
    const std::string body = op == "prod" ? generated.factor() : generated.summand();
    for (const int extent : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 17, 33}) {
      names.params.insert_or_assign("n", Integer(extent));
      const std::string where = std::format("seed {}: {} over Range {} of {}", seed, op, extent, body);
      const ExprId e = read(std::format("{} $k : Range (n). {}", op, with(body, "$k")));
      Denoter denoter(exprs, names, Powers::open);
      const std::expected<std::optional<XId>, Error> closed = denoter.closedScalar(e, at);
      ASSERT_TRUE(closed.has_value()) << where << ": " << closed.error().message;
      if (!closed->has_value()) {
        continue; // no closed form: its points are visited
      }
      ++closedForms;
      const XId want = points(op, extent, body, at);
      const std::string detail =
          std::format("{}: {} where its points give {}", where, exprs.text(**closed), exprs.text(want));
      const Truth same = exprs.equals(**closed, want);
      if (same == Truth::unknown) {
        // equal values the decider does not tell equal ((1/2)^(4/5) against (1/2)^(3/10)·½√2): by their digits
        ++byDigits;
        EXPECT_EQ(exprs.decimal(**closed, 40), exprs.decimal(want, 40)) << detail;
      } else {
        EXPECT_EQ(same, Truth::yes) << detail;
      }
    }
  }
  EXPECT_GT(closedForms, kBodies) << "fewer closed forms than bodies: little was compared";
  EXPECT_LT(100 * byDigits, closedForms) << "one in a hundred compared by digits: the decider's equality is the test's";
  RecordProperty("closedForms", static_cast<int>(closedForms));
}

// 3. Brackets comparing k with values free of it: the range cut where they turn, a polynomial on each piece.
TEST_F(BinderTest, ComparisonsOfTheVariable) {
  const std::vector<std::string_view> bodies{"[#k <= $i]",
                                             "[#k <= n + -1]",
                                             "[#k < n - 1] * #k",
                                             "[2 <= #k and #k < $i] * (#k * #k)",
                                             "[#k == $i] * @c + [#k != $j] * #k",
                                             "[3 * #k > $i + 2]",
                                             "[n - #k >= $j] * (#k + 1)",
                                             "if #k < $i then #k else $j",
                                             "[not #k < $j] * 2 + [#k >= $i or #k == 1]",
                                             "[(#k, $i) == ($j, $i)]"};
  for (const std::string_view body : bodies) {
    for (const auto &[i, j] : kPoints) {
      for (const int extent : {1, 3, 8, 30}) {
        agrees("sum", body, extent, i, j);
      }
    }
    flat("sum", "n", body, 5, 4);
  }
  for (const auto &[i, j] : kPoints) {
    agrees("prod", "[#k < $i] + 1", 20, i, j);
    agrees("prod", "1 + [#k == $j] * @c", 20, i, j);
  }
  flat("prod", "n", "[#k < $i] + 1", 5, 4);
  // an extent of 2^(2^40), a cut at a number below it: the count is the number
  names.params.insert_or_assign("n", power2(40));
  const std::expected<XId, Error> five = binder("sum", "2 ^ n", "[#k < 5]", {{"i", {Integer(0)}}, {"j", {Integer(0)}}});
  ASSERT_TRUE(five.has_value()) << five.error().message;
  EXPECT_EQ(exprs.rational(*five), Rational(5));
}

// 4. Bits, shifts, xor and residues of numbers: constant in k past the numbers' bits, the points below them visited,
// and a residue by the extent's ring cut where it wraps.
TEST_F(BinderTest, BitsShiftsAndResiduesOfNumbers) {
  // sis_ring and tasep_ring's bodies, each one string over two lines
  const std::string_view sisRing =
      "([$i == $j xor (1 << #k)] - [$i == $j]) * (@c * (($j >> #k) & 1) + @d * (1 - (($j >> #k) & 1)) * "
      "((($j >> ((#k - 1) mod n)) & 1) + (($j >> ((#k + 1) mod n)) & 1)))";
  const std::string_view tasepRing = "@c * [(($j >> #k) & 1) == 1 and (($j >> ((#k + 1) mod n)) & 1) == 0] * "
                                     "([$i == $j xor (1 << #k) xor (1 << ((#k + 1) mod n))] - [$i == $j])";
  const std::vector<std::string_view> bodies{
      "($j >> #k) & 1",
      "(($i >> #k) & 1) * (($j >> #k) & 1)",
      "[(($i >> #k) & 1) == (($j >> #k) & 1)]",
      "1 - 2 * (($j >> #k) & 1)",
      "(-1) ^ (($j >> #k) & 1)",
      "[$i == $j xor (1 << #k)]",
      "[$i == $j xor (1 << #k) xor (1 << ((#k + 1) mod n))]",
      "(($j >> #k) & 1) << (n - 1 - #k)",
      "($j div 4 ^ #k) mod 4",
      "parity($j >> #k) + 1",
      "(#k + 1) mod n",
      "($j >> ((#k + n - 1) mod n)) & 1",
      "[$i == $j xor (3 << #k)] * [(($j >> #k) & 1) == 0 and (($j >> (#k + 1)) & 1) == 1]",
      sisRing,
      tasepRing};
  for (const std::string_view body : bodies) {
    for (const auto &[i, j] : kPoints) {
      for (const int extent : {1, 3, 7, 12}) {
        agrees("sum", body, extent, i, j);
      }
    }
    flat("sum", "n", body, 5, 4);
    flat("sum", "n", body, 37, 37);
  }
  // L19's entry: a product of p or 1 − p by the bits of i and j
  const std::string_view entry = "if (($i >> #k) & 1) == (($j >> #k) & 1) then 1 - @c else @c";
  for (const auto &[i, j] : kPoints) {
    for (const int extent : {1, 4, 9}) {
      agrees("prod", entry, extent, i, j);
    }
  }
  flat("prod", "n", entry, 5, 4);
}

// L38's occupations and hops: digits of a number in base d, a parameter, and a comparison with a power of d. The digit
// is 0 past the number's digits (d^k above it), the comparison false where d^k passes the difference.
TEST_F(BinderTest, DigitsAndPowersOfAParameter) {
  const std::vector<std::string_view> bodies{"(($j div d ^ #k) mod d) * (($j div d ^ #k) mod d - 1) * @c",
                                             "[$i == $j - d ^ #k] + [$i + d ^ (#k + 1) == $j]",
                                             "[$i < d ^ #k + $j] * #k"};
  for (const std::int64_t d : {2, 3, 7}) {
    names.params.insert_or_assign("d", Integer(d));
    for (const std::string_view body : bodies) {
      for (const auto &[i, j] : kPoints) {
        for (const int extent : {1, 4, 9}) {
          agrees("sum", body, extent, i, j);
        }
      }
      flat("sum", "n", body, 5, 44);
      flat("sum", "n", body, 37, 37);
    }
  }
}

// 5. Geometric bodies: c·r^k times a polynomial in k, summed; c·r^k multiplied.
TEST_F(BinderTest, GeometricBodies) {
  for (const std::string_view body : {"0.5 ^ #k", "#k * 2 ^ #k", "@c ^ #k * (#k + 1)",
                                      "(1 << #k) * #k - @d ^ (2 * #k + 1)", "[#k < $i] * 3 ^ #k + 1"}) {
    for (const auto &[i, j] : kPoints) {
      for (const int extent : {1, 6, 15}) {
        agrees("sum", body, extent, i, j);
      }
    }
    flat("sum", "n", body, 5, 4);
  }
  for (const auto &[i, j] : kPoints) {
    agrees("prod", "@c ^ #k * 2", 9, i, j);
    agrees("prod", "2 ^ (#k + $i)", 9, i, j);
  }
  flat("prod", "n", "@c ^ #k * 2", 5, 4);
}

// A body no closed form takes (a residue that turns many times, a square's residue, a lookup of k, a product of a
// polynomial) still has its points' value, each visited.
TEST_F(BinderTest, ABodyNoClosedFormTakesIsVisited) {
  for (const std::string_view op : {"sum", "prod"}) {
    for (const std::string_view body :
         {"#k mod 3 + 1", "[(#k * #k) mod 7 == 1] + 1", "@vel[#k mod 3] + 2", "#k + $i + 1"}) {
      if (op == "sum" && body == "#k + $i + 1") {
        continue; // a polynomial's sum is closed
      }
      for (const auto &[i, j] : kPoints) {
        const int extent = 10;
        agrees(op, body, extent, i, j);
        std::uint64_t steps = 0;
        ASSERT_TRUE(binder(op, "n", body, {{"i", {Integer(i)}}, {"j", {Integer(j)}}}, Powers::open, &steps));
        EXPECT_GE(steps, std::uint64_t{extent}) << op << " of " << body << ": its points visited";
      }
    }
  }
}

// The closed form's value in Powers::numbers (lowering's) is the same number.
TEST_F(BinderTest, ItsNumbersAreLoweringsToo) {
  for (const std::string_view body : {"[#k <= $i] * #k", "($j >> #k) & 1", "0.5 ^ #k"}) {
    names.params.insert_or_assign("n", Integer(9));
    const Denoter::Variables at{{"i", {Integer(4)}}, {"j", {Integer(13)}}};
    const XId numbers = value_or_fail(binder("sum", "n", body, at, Powers::numbers));
    EXPECT_TRUE(exprs.rational(numbers).has_value()) << body;
    EXPECT_EQ(exprs.equals(numbers, points("sum", 9, body, at)), Truth::yes) << body;
  }
}

// A size polynomial's isum and iprod (the certifier's bounds at a size) are read in closed form through their
// formulas: the evaluator's value at a small n, the same steps at n = 2^20 and n = 2^40.
TEST_F(BinderTest, ASizesSumsAreReadInClosedForm) {
  ASSERT_TRUE(ctx.param("n").has_value());
  const auto at = [&](std::string_view text, const Integer &n) {
    names.params.insert_or_assign("n", n);
    const PolyId p = value_or_fail(canonical(ctx, formulas, read(text)));
    return std::pair(p, exprs.at(exprs.size(p), names, Powers::open));
  };
  // the steps of one reading on an arena of its own (this one keeps a size's value once made: a second reading here
  // would be a look-up), after a first on another has interned the polynomial layer's nodes
  const auto steps = [&](std::string_view text, const Integer &n) {
    names.params.insert_or_assign("n", n);
    const PolyId p = value_or_fail(canonical(ctx, formulas, read(text)));
    std::uint64_t spent = 0;
    for (int reading = 0; reading < 2; ++reading) {
      ExactExprs own{ctx, formulas};
      Names here = names; // the consts' values as that arena's numbers: an expression belongs to its arena
      for (auto &[name, value] : here.consts) {
        value = own.number(exprs.rational(value).value_or(Rational(0))); // the fixtures' consts are numbers
      }
      const std::uint64_t before = ctx.work_spent();
      EXPECT_TRUE(own.at(own.size(p), here, Powers::open).has_value()) << text;
      spent = ctx.work_spent() - before;
    }
    EXPECT_GT(spent, 0U) << text << ": nothing charged: no reading was measured";
    return spent;
  };
  for (const std::string_view text :
       {"sum $k : Range n. (45 >> $k) & 1", "sum $k : Range n. [$k <= 3] * $k",
        "sum $k : Range n. 1 - 2 * ((37 >> $k) & 1)", "prod $k : Range n. 1 + ((9 >> $k) & 1)",
        "sum $k : Range n. (($k + 1) mod n) * [$k < 4]"}) {
    const auto [p, value] = at(text, 7);
    ASSERT_TRUE(value.has_value()) << text << ": " << value.error().message;
    Assignment point;
    point.set(value_or_fail(ctx.param("n")), Integer(7));
    const Rational want = value_or_fail(ctx.evaluate(p, point));
    EXPECT_EQ(exprs.rational(*value), want) << text;
    const std::uint64_t first = steps(text, power2(20));
    const std::uint64_t second = steps(text, power2(40));
    EXPECT_LE(second, 2 * std::max<std::uint64_t>(first, 1)) << text << ": " << first << " and " << second << " steps";
    EXPECT_LE(first, 2 * std::max<std::uint64_t>(second, 1)) << text << ": " << first << " and " << second << " steps";
  }
}

// A size's value is made once for the compilation: a second reader of the same expression at the same names (another
// candidate's alpha, a bound) pays a look-up, not the work again; another size, other consts and another way of
// making powers are other values; a value that reads a found bound follows the bound; and nothing made after the
// meter refused a charge is kept.
TEST_F(BinderTest, ASizesValueIsMadeOnce) {
  ASSERT_TRUE(ctx.param("n").has_value());
  const PolyId sum = value_or_fail(canonical(ctx, formulas, read("sum $k : Range n. ($k + 1) ^ 200")));
  const XId asked = exprs.add(exprs.size(sum), exprs.number(Rational(3)));
  const auto at = [&](const Names &point, Powers powers, std::uint64_t *steps = nullptr) {
    const std::uint64_t before = ctx.work_spent();
    const std::expected<XId, Error> value = exprs.at(asked, point, powers);
    if (steps != nullptr) {
      *steps = ctx.work_spent() - before;
    }
    return value_or_fail(value);
  };
  names.params.insert_or_assign("n", power2(30));
  std::uint64_t first = 0;
  std::uint64_t again = 0;
  const XId value = at(names, Powers::open, &first);
  const Names copy = names; // the same point in another object: a reader's own Names
  EXPECT_EQ(at(copy, Powers::open, &again), value);
  EXPECT_GT(first, 100U) << "the sum's own work";
  EXPECT_LE(again * 20, first) << first << " steps the first time, " << again << " the second";
  // another size, and the first size again after it
  Names larger = names;
  larger.params.insert_or_assign("n", power2(30) + Integer(1));
  std::uint64_t other = 0;
  const XId more = at(larger, Powers::open, &other);
  EXPECT_EQ(exprs.less(value, more), Truth::yes);
  EXPECT_GT(other * 20, first) << "another size is another value, made by its own work";
  EXPECT_EQ(at(names, Powers::open, &again), value);
  EXPECT_LE(again * 20, first);
  // the other way of making powers is asked apart
  std::uint64_t numbers = 0;
  EXPECT_EQ(exprs.equals(at(names, Powers::numbers, &numbers), value), Truth::yes);
  EXPECT_GT(numbers * 20, first);
}

// The store's other edges: a const of another value and a table of other entries are other points (made by their own
// work, the const's value in the result); a reading the meter refused is kept by nobody, and the next reading makes the
// value; and a value made inside a development check is made, and charged, again outside it.
TEST_F(BinderTest, ASizesValueIsKeptOnlyForItsOwnPoint) {
  ASSERT_TRUE(ctx.param("n").has_value());
  const XId asked = exprs.scalar(read("@c * (sum $k : Range n. ($k + 1) ^ 200)"));
  const auto at = [&](const Names &point, std::uint64_t *steps = nullptr) {
    const std::uint64_t before = ctx.work_spent();
    const std::expected<XId, Error> value = exprs.at(asked, point, Powers::open);
    if (steps != nullptr) {
      *steps = ctx.work_spent() - before;
    }
    return value;
  };
  names.params.insert_or_assign("n", power2(30));
  std::uint64_t first = 0;
  const XId value = value_or_fail(at(names, &first));
  ASSERT_GT(first, 100U) << "the sum's own work";
  // another const
  Names scaled = names;
  scaled.consts.insert_or_assign("c", exprs.number(*Rational::fraction(Integer(7), Integer(10))));
  std::uint64_t other = 0;
  const XId more = value_or_fail(at(scaled, &other));
  EXPECT_EQ(exprs.equals(exprs.mul(value, exprs.number(*Rational::fraction(Integer(7), Integer(3)))), more),
            Truth::yes);
  // other entries of a table, read or not: another point, made by its own work
  Names tabled = names;
  tabled.tables.at("vel").entries.front() = read("5");
  EXPECT_EQ(value_or_fail(at(tabled, &other)), value);
  EXPECT_GT(other * 20, first) << first << " steps the first time, " << other << " at the other table";
  // a refusal keeps nothing: the reading after it makes the value
  names.params.insert_or_assign("n", power2(30) + Integer(1));
  {
    const MeterScope tight(ctx, ScopeKind::attempt, 5);
    EXPECT_FALSE(at(names).has_value());
  }
  std::uint64_t after = 0;
  const XId next = value_or_fail(at(names, &after));
  EXPECT_GT(after * 20, first) << "made after the refusal, not found: " << after << " steps";
  EXPECT_EQ(exprs.less(value, next), Truth::yes);
  // a development check's value is made again outside it
  names.params.insert_or_assign("n", power2(30) + Integer(2));
  {
    const MeterScope check(ctx, ScopeKind::check, ctx.budget().compilation_steps);
    EXPECT_TRUE(at(names).has_value());
  }
  std::uint64_t outside = 0;
  EXPECT_TRUE(at(names, &outside).has_value());
  EXPECT_GT(outside * 20, first) << "made and charged again outside the check: " << outside << " steps";
  std::uint64_t again = 0;
  EXPECT_TRUE(at(names, &again).has_value());
  EXPECT_LE(again * 20, first) << "and kept from there on: " << again << " steps";
}

TEST_F(BinderTest, AValueReadingAFoundBoundFollowsTheBound) {
  ASSERT_TRUE(ctx.param("n").has_value());
  names.params.insert_or_assign("n", Integer(9));
  const XId asked = exprs.add(exprs.found(7), exprs.size(value_or_fail(ctx.parse("n + 1"))));
  names.found.insert_or_assign(7, exprs.number(Rational(5)));
  EXPECT_EQ(exprs.rational(value_or_fail(exprs.at(asked, names, Powers::open))), Rational(15));
  names.found.insert_or_assign(7, exprs.number(Rational(6)));
  EXPECT_EQ(exprs.rational(value_or_fail(exprs.at(asked, names, Powers::open))), Rational(16));
  names.found.clear();
  EXPECT_FALSE(exprs.rational(value_or_fail(exprs.at(asked, names, Powers::open))).has_value()) << "the bound open";
}

// The bounds the certificate reads at a size, as it writes them (the corpus and eval programs at every size parameter
// = 4096: L19, L26, L29, L32, L33, L34, L35, L36, L38, schwinger_hopping_links, sis_ring, tasep_ring), each binder of
// them once. A formula's: its text, and the text around its binder, the binder's operator, extent and body, from which
// its points are written out for the reference. A size polynomial's: its text (Context::parse).
struct RealBound {
  const char *programs;
  bool size = false;
  bool declines = false; // no closed form here: a rising factorial, whose function waits for approval
  const char *text;
  const char *prefix = "";
  const char *op = "";
  const char *extent = "";
  const char *body = "";
  const char *suffix = "";
};
const std::vector<RealBound> kRealBounds{
    {.programs = "L19",
     .text = R"(prod $1 : Range n. if 2 ^ n + -1 >> $1 & 1 == 2 ^ n + -1 >> $1 & 1 then 1 - @p else @p)",
     .op = "prod",
     .extent = R"(n)",
     .body = R"(if 2 ^ n + -1 >> $1 & 1 == 2 ^ n + -1 >> $1 & 1 then 1 - @p else @p)"},
    {.programs = "L19",
     .text = R"(prod $1 : Range n. if 2 ^ n + -1 >> $1 & 1 == 0 >> $1 & 1 then 1 - @p else @p)",
     .op = "prod",
     .extent = R"(n)",
     .body = R"(if 2 ^ n + -1 >> $1 & 1 == 0 >> $1 & 1 then 1 - @p else @p)"},
    {.programs = "L19",
     .text = R"(prod $1 : Range n. if 0 >> $1 & 1 == 2 ^ n + -1 >> $1 & 1 then 1 - @p else @p)",
     .op = "prod",
     .extent = R"(n)",
     .body = R"(if 0 >> $1 & 1 == 2 ^ n + -1 >> $1 & 1 then 1 - @p else @p)"},
    {.programs = "L19",
     .text = R"(prod $1 : Range n. if 0 >> $1 & 1 == 0 >> $1 & 1 then 1 - @p else @p)",
     .op = "prod",
     .extent = R"(n)",
     .body = R"(if 0 >> $1 & 1 == 0 >> $1 & 1 then 1 - @p else @p)"},
    {.programs = "L26",
     .text = R"(sum $1 : Range N. [$1 <= N + -1])",
     .op = "sum",
     .extent = R"(N)",
     .body = R"([$1 <= N + -1])"},
    {.programs = "L26",
     .text = R"(sum $1 : Range N. [$1 <= 0])",
     .op = "sum",
     .extent = R"(N)",
     .body = R"([$1 <= 0])"},
    {.programs = "L29, L35, L36", .size = true, .text = R"(isum[n](pow(-1, and(div(2^n - 1, pow(2, $1)), 1))))"},
    {.programs = "L32", .size = true, .text = R"(isum[n](and(div(2^n - 1, pow(2, $1)), 1)))"},
    {.programs = "L33",
     .text = R"([2 ^ n + -1 == (sum $1 : Range n. (2 ^ n + -1 >> $1 & 1) << n - 1 - $1)])",
     .prefix = R"([2 ^ n + -1 == ()",
     .op = "sum",
     .extent = R"(n)",
     .body = R"((2 ^ n + -1 >> $1 & 1) << n - 1 - $1)",
     .suffix = R"()])"},
    {.programs = "L33",
     .text = R"([0 == (sum $1 : Range n. (2 ^ n + -1 >> $1 & 1) << n - 1 - $1)])",
     .prefix = R"([0 == ()",
     .op = "sum",
     .extent = R"(n)",
     .body = R"((2 ^ n + -1 >> $1 & 1) << n - 1 - $1)",
     .suffix = R"()])"},
    {.programs = "L34", .size = true, .declines = true, .text = R"(iprod[m](N + $1 - 1))"},
    {.programs = "L34", .size = true, .text = R"(iprod[m]($1))"},
    {.programs = "L34",
     .text = R"([N + -1 == (prod $1 : Range m. N + -1 + $1) mod N])",
     .prefix = R"([N + -1 == ()",
     .op = "prod",
     .extent = R"(m)",
     .body = R"(N + -1 + $1)",
     .suffix = R"() mod N])"},
    {.programs = "L34",
     .text = R"([0 == (prod $1 : Range m. $1) mod N])",
     .prefix = R"([0 == ()",
     .op = "prod",
     .extent = R"(m)",
     .body = R"($1)",
     .suffix = R"() mod N])"},
    {.programs = "L34",
     .text = R"([N + -1 == (prod $1 : Range m. 0 + $1) mod N])",
     .prefix = R"([N + -1 == ()",
     .op = "prod",
     .extent = R"(m)",
     .body = R"(0 + $1)",
     .suffix = R"() mod N])"},
    {.programs = "L34",
     .text = R"([N + -1 == (prod $1 : Range m. $1) mod N])",
     .prefix = R"([N + -1 == ()",
     .op = "prod",
     .extent = R"(m)",
     .body = R"($1)",
     .suffix = R"() mod N])"},
    {.programs = "L34",
     .text = R"([0 == (prod $1 : Range m. N + -1 + $1) mod N])",
     .prefix = R"([0 == ()",
     .op = "prod",
     .extent = R"(m)",
     .body = R"(N + -1 + $1)",
     .suffix = R"() mod N])"},
    {.programs = "L34",
     .text = R"([0 == (prod $1 : Range m. 0 + $1) mod N])",
     .prefix = R"([0 == ()",
     .op = "prod",
     .extent = R"(m)",
     .body = R"(0 + $1)",
     .suffix = R"() mod N])"},
    {.programs = "L38",
     .text = R"(sum $1 : Range L. @U / 2 * (0 div d ^ $1 mod d) * ((0 div d ^ $1 mod d) - 1))",
     .op = "sum",
     .extent = R"(L)",
     .body = R"(@U / 2 * (0 div d ^ $1 mod d) * ((0 div d ^ $1 mod d) - 1))"},
    {.programs = "L38",
     .text = R"(sum $1 : Range L. @U / 2 * ((d ^ L + -1) div d ^ $1 mod d) * (((d ^ L + -1) div d ^ $1 mod d) - 1))",
     .op = "sum",
     .extent = R"(L)",
     .body = R"(@U / 2 * ((d ^ L + -1) div d ^ $1 mod d) * (((d ^ L + -1) div d ^ $1 mod d) - 1))"},
    {.programs = "schwinger_hopping_links",
     .text =
         R"(sum $1 : Range (N - 1). @x * [2 ^ N + -1 == 3 << $1] * ([0 >> $1 & 1 == 0 and 0 >> $1 + 1 & 1 == 1] * [2 ^ (2 * N) + -1 == 0 - (0 div 4 ^ $1 mod 4 * 4 ^ $1) + (((0 div 4 ^ $1 mod 4) + 1) mod 4 * 4 ^ $1)] + [0 >> $1 & 1 == 1 and 0 >> $1 + 1 & 1 == 0] * [2 ^ (2 * N) + -1 == 0 - (0 div 4 ^ $1 mod 4 * 4 ^ $1) + (((0 div 4 ^ $1 mod 4) + 3) mod 4 * 4 ^ $1)]))",
     .op = "sum",
     .extent = R"((N - 1))",
     .body =
         R"(@x * [2 ^ N + -1 == 3 << $1] * ([0 >> $1 & 1 == 0 and 0 >> $1 + 1 & 1 == 1] * [2 ^ (2 * N) + -1 == 0 - (0 div 4 ^ $1 mod 4 * 4 ^ $1) + (((0 div 4 ^ $1 mod 4) + 1) mod 4 * 4 ^ $1)] + [0 >> $1 & 1 == 1 and 0 >> $1 + 1 & 1 == 0] * [2 ^ (2 * N) + -1 == 0 - (0 div 4 ^ $1 mod 4 * 4 ^ $1) + (((0 div 4 ^ $1 mod 4) + 3) mod 4 * 4 ^ $1)]))"},
    {.programs = "schwinger_hopping_links",
     .text =
         R"(sum $1 : Range (N - 1). @x * [2 ^ N + -1 == 2 ^ N + -1 xor 3 << $1] * ([2 ^ N + -1 >> $1 & 1 == 0 and 2 ^ N + -1 >> $1 + 1 & 1 == 1] * [2 ^ (2 * N) + -1 == 2 ^ (2 * N) + -1 - ((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4 * 4 ^ $1) + ((((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4) + 1) mod 4 * 4 ^ $1)] + [2 ^ N + -1 >> $1 & 1 == 1 and 2 ^ N + -1 >> $1 + 1 & 1 == 0] * [2 ^ (2 * N) + -1 == 2 ^ (2 * N) + -1 - ((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4 * 4 ^ $1) + ((((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4) + 3) mod 4 * 4 ^ $1)]))",
     .op = "sum",
     .extent = R"((N - 1))",
     .body =
         R"(@x * [2 ^ N + -1 == 2 ^ N + -1 xor 3 << $1] * ([2 ^ N + -1 >> $1 & 1 == 0 and 2 ^ N + -1 >> $1 + 1 & 1 == 1] * [2 ^ (2 * N) + -1 == 2 ^ (2 * N) + -1 - ((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4 * 4 ^ $1) + ((((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4) + 1) mod 4 * 4 ^ $1)] + [2 ^ N + -1 >> $1 & 1 == 1 and 2 ^ N + -1 >> $1 + 1 & 1 == 0] * [2 ^ (2 * N) + -1 == 2 ^ (2 * N) + -1 - ((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4 * 4 ^ $1) + ((((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4) + 3) mod 4 * 4 ^ $1)]))"},
    {.programs = "schwinger_hopping_links",
     .text =
         R"(sum $1 : Range (N - 1). @x * [0 == 3 << $1] * ([0 >> $1 & 1 == 0 and 0 >> $1 + 1 & 1 == 1] * [0 == 0 - (0 div 4 ^ $1 mod 4 * 4 ^ $1) + (((0 div 4 ^ $1 mod 4) + 1) mod 4 * 4 ^ $1)] + [0 >> $1 & 1 == 1 and 0 >> $1 + 1 & 1 == 0] * [0 == 0 - (0 div 4 ^ $1 mod 4 * 4 ^ $1) + (((0 div 4 ^ $1 mod 4) + 3) mod 4 * 4 ^ $1)]))",
     .op = "sum",
     .extent = R"((N - 1))",
     .body =
         R"(@x * [0 == 3 << $1] * ([0 >> $1 & 1 == 0 and 0 >> $1 + 1 & 1 == 1] * [0 == 0 - (0 div 4 ^ $1 mod 4 * 4 ^ $1) + (((0 div 4 ^ $1 mod 4) + 1) mod 4 * 4 ^ $1)] + [0 >> $1 & 1 == 1 and 0 >> $1 + 1 & 1 == 0] * [0 == 0 - (0 div 4 ^ $1 mod 4 * 4 ^ $1) + (((0 div 4 ^ $1 mod 4) + 3) mod 4 * 4 ^ $1)]))"},
    {.programs = "schwinger_hopping_links", .text = R"(sum $1 : Range (N - 1). @x * [0 == 2 ^ N + -1 xor 3 << $1] * ([2 ^ N + -1 >> $1 & 1 == 0 and 2 ^ N + -1 >> $1 + 1 & 1 == 1] * [0 == 2 ^ (2 * N) + -1 - ((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4 * 4 ^ $1) + ((((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4) + 1) mod 4 * 4 ^ $1)] + [2 ^ N + -1 >> $1 & 1 == 1 and 2 ^ N + -1 >> $1 + 1 & 1 == 0] * [0 == 2 ^ (2 * N) + -1 - ((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4 * 4 ^ $1) + ((((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4) + 3) mod 4 * 4 ^ $1)]))", .op = "sum", .extent = R"((N - 1))", .body = R"(@x * [0 == 2 ^ N + -1 xor 3 << $1] * ([2 ^ N + -1 >> $1 & 1 == 0 and 2 ^ N + -1 >> $1 + 1 & 1 == 1] * [0 == 2 ^ (2 * N) + -1 - ((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4 * 4 ^ $1) + ((((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4) + 1) mod 4 * 4 ^ $1)] + [2 ^ N + -1 >> $1 & 1 == 1 and 2 ^ N + -1 >> $1 + 1 & 1 == 0] * [0 == 2 ^ (2 * N) + -1 - ((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4 * 4 ^ $1) + ((((2 ^ (2 * N) + -1) div 4 ^ $1 mod 4) + 3) mod 4 * 4 ^ $1)]))"},
    {.programs = "sis_ring",
     .text =
         R"(sum $1 : Range L. [2 ^ L + -1 == 1 << $1] * (@delta * (0 >> $1 & 1) + @lam * (1 - (0 >> $1 & 1)) * ((0 >> ($1 - 1) mod L & 1) + (0 >> ($1 + 1) mod L & 1))))",
     .op = "sum",
     .extent = R"(L)",
     .body =
         R"([2 ^ L + -1 == 1 << $1] * (@delta * (0 >> $1 & 1) + @lam * (1 - (0 >> $1 & 1)) * ((0 >> ($1 - 1) mod L & 1) + (0 >> ($1 + 1) mod L & 1))))"},
    {.programs = "sis_ring",
     .text =
         R"(sum $1 : Range L. [0 == 2 ^ L + -1 xor 1 << $1] * (@delta * (2 ^ L + -1 >> $1 & 1) + @lam * (1 - (2 ^ L + -1 >> $1 & 1)) * ((2 ^ L + -1 >> ($1 - 1) mod L & 1) + (2 ^ L + -1 >> ($1 + 1) mod L & 1))))",
     .op = "sum",
     .extent = R"(L)",
     .body =
         R"([0 == 2 ^ L + -1 xor 1 << $1] * (@delta * (2 ^ L + -1 >> $1 & 1) + @lam * (1 - (2 ^ L + -1 >> $1 & 1)) * ((2 ^ L + -1 >> ($1 - 1) mod L & 1) + (2 ^ L + -1 >> ($1 + 1) mod L & 1))))"},
    {.programs = "sis_ring",
     .text =
         R"(sum $1 : Range L. @delta * (2 ^ L + -1 >> $1 & 1) + @lam * (1 - (2 ^ L + -1 >> $1 & 1)) * ((2 ^ L + -1 >> ($1 - 1) mod L & 1) + (2 ^ L + -1 >> ($1 + 1) mod L & 1)))",
     .op = "sum",
     .extent = R"(L)",
     .body =
         R"(@delta * (2 ^ L + -1 >> $1 & 1) + @lam * (1 - (2 ^ L + -1 >> $1 & 1)) * ((2 ^ L + -1 >> ($1 - 1) mod L & 1) + (2 ^ L + -1 >> ($1 + 1) mod L & 1)))"},
    {.programs = "sis_ring",
     .text =
         R"(sum $1 : Range L. @delta * (0 >> $1 & 1) + @lam * (1 - (0 >> $1 & 1)) * ((0 >> ($1 - 1) mod L & 1) + (0 >> ($1 + 1) mod L & 1)))",
     .op = "sum",
     .extent = R"(L)",
     .body =
         R"(@delta * (0 >> $1 & 1) + @lam * (1 - (0 >> $1 & 1)) * ((0 >> ($1 - 1) mod L & 1) + (0 >> ($1 + 1) mod L & 1)))"},
    {.programs = "sis_ring",
     .text =
         R"(sum $1 : Range L. ([2 ^ L + -1 == 2 ^ L + -1 xor 1 << $1] - 1) * (@delta * (2 ^ L + -1 >> $1 & 1) + @lam * (1 - (2 ^ L + -1 >> $1 & 1)) * ((2 ^ L + -1 >> ($1 - 1) mod L & 1) + (2 ^ L + -1 >> ($1 + 1) mod L & 1))))",
     .op = "sum",
     .extent = R"(L)",
     .body =
         R"(([2 ^ L + -1 == 2 ^ L + -1 xor 1 << $1] - 1) * (@delta * (2 ^ L + -1 >> $1 & 1) + @lam * (1 - (2 ^ L + -1 >> $1 & 1)) * ((2 ^ L + -1 >> ($1 - 1) mod L & 1) + (2 ^ L + -1 >> ($1 + 1) mod L & 1))))"},
    {.programs = "sis_ring",
     .text =
         R"(sum $1 : Range L. ([0 == 1 << $1] - 1) * (@delta * (0 >> $1 & 1) + @lam * (1 - (0 >> $1 & 1)) * ((0 >> ($1 - 1) mod L & 1) + (0 >> ($1 + 1) mod L & 1))))",
     .op = "sum",
     .extent = R"(L)",
     .body =
         R"(([0 == 1 << $1] - 1) * (@delta * (0 >> $1 & 1) + @lam * (1 - (0 >> $1 & 1)) * ((0 >> ($1 - 1) mod L & 1) + (0 >> ($1 + 1) mod L & 1))))"},
    {.programs = "tasep_ring",
     .text = R"(sum $1 : Range L. [2 ^ L + -1 >> $1 & 1 == 1] * [2 ^ L + -1 >> ($1 + 1) mod L & 1 == 0])",
     .op = "sum",
     .extent = R"(L)",
     .body = R"([2 ^ L + -1 >> $1 & 1 == 1] * [2 ^ L + -1 >> ($1 + 1) mod L & 1 == 0])"},
    {.programs = "tasep_ring",
     .text = R"(sum $1 : Range L. [0 >> $1 & 1 == 1] * [0 >> ($1 + 1) mod L & 1 == 0])",
     .op = "sum",
     .extent = R"(L)",
     .body = R"([0 >> $1 & 1 == 1] * [0 >> ($1 + 1) mod L & 1 == 0])"},
    {.programs = "tasep_ring",
     .text =
         R"(sum $1 : Range L. @p * [2 ^ L + -1 >> $1 & 1 == 1 and 2 ^ L + -1 >> ($1 + 1) mod L & 1 == 0] * [0 == 2 ^ L + -1 xor 1 << $1 xor 1 << ($1 + 1) mod L])",
     .op = "sum",
     .extent = R"(L)",
     .body =
         R"(@p * [2 ^ L + -1 >> $1 & 1 == 1 and 2 ^ L + -1 >> ($1 + 1) mod L & 1 == 0] * [0 == 2 ^ L + -1 xor 1 << $1 xor 1 << ($1 + 1) mod L])"},
    {.programs = "tasep_ring",
     .text =
         R"(sum $1 : Range L. @p * [2 ^ L + -1 >> $1 & 1 == 1 and 2 ^ L + -1 >> ($1 + 1) mod L & 1 == 0] * ([2 ^ L + -1 == 2 ^ L + -1 xor 1 << $1 xor 1 << ($1 + 1) mod L] - 1))",
     .op = "sum",
     .extent = R"(L)",
     .body =
         R"(@p * [2 ^ L + -1 >> $1 & 1 == 1 and 2 ^ L + -1 >> ($1 + 1) mod L & 1 == 0] * ([2 ^ L + -1 == 2 ^ L + -1 xor 1 << $1 xor 1 << ($1 + 1) mod L] - 1))"},
    {.programs = "tasep_ring",
     .text =
         R"(sum $1 : Range L. @p * [0 >> $1 & 1 == 1 and 0 >> ($1 + 1) mod L & 1 == 0] * [2 ^ L + -1 == 1 << $1 xor 1 << ($1 + 1) mod L])",
     .op = "sum",
     .extent = R"(L)",
     .body =
         R"(@p * [0 >> $1 & 1 == 1 and 0 >> ($1 + 1) mod L & 1 == 0] * [2 ^ L + -1 == 1 << $1 xor 1 << ($1 + 1) mod L])"},
    {.programs = "tasep_ring",
     .text =
         R"(sum $1 : Range L. @p * [0 >> $1 & 1 == 1 and 0 >> ($1 + 1) mod L & 1 == 0] * ([0 == 1 << $1 xor 1 << ($1 + 1) mod L] - 1))",
     .op = "sum",
     .extent = R"(L)",
     .body =
         R"(@p * [0 >> $1 & 1 == 1 and 0 >> ($1 + 1) mod L & 1 == 0] * ([0 == 1 << $1 xor 1 << ($1 + 1) mod L] - 1))"},
};

class RealBoundTest : public ::testing::Test {
protected:
  void SetUp() override {
    const auto q = [&](std::int64_t p, std::int64_t r) {
      return exprs.number(*Rational::fraction(Integer(p), Integer(r)));
    };
    names.consts = {{"p", q(3, 10)}, {"delta", q(2, 7)}, {"lam", q(-5, 11)}, {"x", q(1, 3)},
                    {"U", q(7, 5)},  {"J", q(1, 2)},     {"h", q(3, 2)}};
    for (const char *name : {"L", "n", "N", "m", "d"}) {
      ASSERT_TRUE(ctx.param(name).has_value());
    }
  }
  // every size parameter at `size`
  void sized(const Integer &size) {
    for (const char *name : {"L", "n", "N", "m", "d"}) {
      names.params.insert_or_assign(name, size);
    }
  }
  // The bound's closed value: a formula's by closedScalar, which visits no point (nullopt where a binder has no closed
  // form); a size's by ExactExprs::at, which reads its binders so and is the evaluator's where they decline. Its steps
  // in `steps`.
  std::optional<XId> closed(const RealBound &bound, std::uint64_t *steps = nullptr) {
    const std::uint64_t before = ctx.work_spent();
    std::optional<XId> out;
    if (bound.size) {
      const PolyId p = value_or_fail(ctx.parse(bound.text));
      const std::expected<XId, Error> value = exprs.at(exprs.size(p), names, Powers::open);
      EXPECT_TRUE(value.has_value()) << bound.text << ": " << (value ? "" : value.error().message);
      out = value ? std::optional(*value) : std::nullopt;
    } else {
      Denoter denoter(exprs, names, Powers::open);
      const std::expected<std::optional<XId>, Error> value =
          denoter.closedScalar(value_or_fail(parse_formula(formulas, bound.text)), {});
      EXPECT_TRUE(value.has_value()) << bound.text << ": " << (value ? "" : value.error().message);
      out = value ? *value : std::nullopt;
    }
    if (steps != nullptr) {
      *steps = ctx.work_spent() - before;
    }
    return out;
  }
  // The steps of closing the bound on an arena of its own, after a first reading on another has interned the
  // Context's and the formulas' nodes; none where it does not close. An arena keeps a size's value once made
  // (ExactExprs::at), so a second reading on one arena would be a look-up and measure nothing.
  std::optional<std::uint64_t> closingSteps(const RealBound &bound) {
    std::optional<std::uint64_t> steps;
    for (const bool measured : {false, true}) {
      ExactExprs own{ctx, formulas};
      Names here = names; // the consts' values as that arena's numbers: an expression belongs to its arena
      for (auto &[name, value] : here.consts) {
        value = own.number(exprs.rational(value).value_or(Rational(0))); // the fixtures' consts are numbers
      }
      const std::uint64_t before = ctx.work_spent();
      bool closes = false;
      if (bound.size) {
        const PolyId p = value_or_fail(ctx.parse(bound.text));
        closes = own.at(own.size(p), here, Powers::open).has_value();
      } else {
        Denoter denoter(own, here, Powers::open);
        const std::expected<std::optional<XId>, Error> value =
            denoter.closedScalar(value_or_fail(parse_formula(formulas, bound.text)), {});
        closes = value.has_value() && value->has_value();
      }
      if (measured && closes) {
        steps = ctx.work_spent() - before;
      }
    }
    return steps;
  }
  // The bound at its points, one at a time: a formula's binder written out as its points' sum (or product), no binder
  // left; a size's by the evaluator, which visits them.
  XId visited(const RealBound &bound) {
    if (bound.size) {
      const PolyId p = value_or_fail(ctx.parse(bound.text));
      Assignment point;
      for (const auto &[name, value] : names.params) {
        point.set(value_or_fail(ctx.param(name)), value);
      }
      return exprs.number(value_or_fail(ctx.evaluate(p, point)));
    }
    Denoter denoter(exprs, names, Powers::numbers);
    const IndexValue extent = value_or_fail(denoter.index(value_or_fail(parse_formula(formulas, bound.extent)), {}));
    const bool sum = std::string_view(bound.op) == "sum";
    std::string points = sum ? "0" : "1";
    for (Integer k(0); k < extent.front(); k += Integer(1)) {
      std::string body(bound.body);
      for (std::size_t at = body.find("$1"); at != std::string::npos; at = body.find("$1", at)) {
        body.replace(at, 2, k.text());
      }
      points += std::format(" {} ({})", sum ? "+" : "*", body);
    }
    const std::string text = std::format("{}({}){}", bound.prefix, points, bound.suffix);
    return value_or_fail(denoter.scalar(value_or_fail(parse_formula(formulas, text)), {}));
  }

  Formulas formulas;
  Context ctx;
  ExactExprs exprs{ctx, formulas};
  Names names;
};

// Each bound's closed value is its points' at sizes 4, 5, 8 and 16 (every size parameter at the size).
TEST_F(RealBoundTest, EachClosesToItsPointsValue) {
  for (const RealBound &bound : kRealBounds) {
    if (bound.declines) {
      continue;
    }
    for (const std::int64_t size : {4, 5, 8, 16}) {
      sized(size);
      const std::optional<XId> value = closed(bound);
      ASSERT_TRUE(value.has_value()) << bound.programs << ": " << bound.text << " at " << size << " is not closed";
      const XId want = visited(bound);
      EXPECT_EQ(exprs.equals(*value, want), Truth::yes)
          << bound.programs << ": " << bound.text << " at " << size << ": " << exprs.text(*value)
          << " where its points give " << exprs.text(want);
    }
  }
}

// Each bound closes at sizes 2^12, 2^20 and 2^40, its steps at any two within a factor of 2 (closingSteps: a reading
// on an arena of its own). At 2^40 no point could be visited: a value is a closed one.
TEST_F(RealBoundTest, EachClosesInStepsThatDoNotGrowWithTheSize) {
  for (const RealBound &bound : kRealBounds) {
    if (bound.declines) {
      continue;
    }
    std::vector<std::uint64_t> steps;
    for (const std::uint64_t bits : {12U, 20U, 40U}) {
      sized(power2(bits));
      const std::optional<std::uint64_t> spent = closingSteps(bound);
      ASSERT_TRUE(spent.has_value()) << bound.programs << ": " << bound.text << " at 2^" << bits;
      ASSERT_GT(*spent, 0U) << bound.programs << ": nothing charged: no reading was measured";
      steps.push_back(*spent);
    }
    EXPECT_LE(*std::ranges::max_element(steps), 2 * *std::ranges::min_element(steps))
        << bound.programs << ": " << bound.text << ": " << steps[0] << ", " << steps[1] << " and " << steps[2]
        << " steps at 2^12, 2^20 and 2^40";
  }
}

// L34's product of N − 1 + k over Range m, a rising factorial, has no closed form until its function is approved: the
// closed reading declines at once, in steps that do not grow with m, and ExactExprs::at is the evaluator's, as before.
TEST_F(RealBoundTest, ARisingFactorialDeclinesAtOnce) {
  for (const RealBound &bound : kRealBounds) {
    if (!bound.declines) {
      continue;
    }
    std::vector<std::uint64_t> steps;
    for (const std::uint64_t bits : {12U, 20U}) {
      sized(power2(bits));
      const PolyId p = value_or_fail(ctx.parse(bound.text));
      const ExprId written = value_or_fail(formula_of(ctx, formulas, p, ctx.budget()));
      Denoter denoter(exprs, names, Powers::open);
      const std::uint64_t before = ctx.work_spent();
      const std::expected<std::optional<XId>, Error> value = denoter.closedScalar(written, {});
      ASSERT_TRUE(value.has_value()) << value.error().message;
      EXPECT_FALSE(value->has_value()) << bound.text << " at 2^" << bits;
      steps.push_back(std::max<std::uint64_t>(ctx.work_spent() - before, 1));
    }
    EXPECT_LE(steps[1], 2 * steps[0]) << steps[0] << " and " << steps[1] << " steps at 2^12 and 2^20";
    sized(5);
    const std::optional<XId> value = closed(bound);
    ASSERT_TRUE(value.has_value()) << bound.text << " at 5 is not closed";
    EXPECT_EQ(exprs.equals(*value, visited(bound)), Truth::yes);
  }
}

// A body no rule closes, over 2^12 and 2^20 points: the closed reading declines before visiting any, in the same steps
// at both (each then visits them, as before: its value at a small extent is its points').
TEST_F(RealBoundTest, ABodyNoRuleClosesDeclinesBeforeVisiting) {
  for (const std::string_view text : {"sum $k : Range n. [($k * $k) mod 7 == 1]", "sum $k : Range n. $k mod 3",
                                      "prod $k : Range n. ($k + 2)", "sum $k : Range n. ($k * $k) >> 2"}) {
    std::vector<std::uint64_t> steps;
    for (const std::uint64_t bits : {12U, 20U}) {
      sized(power2(bits));
      Denoter denoter(exprs, names, Powers::open);
      const std::uint64_t before = ctx.work_spent();
      const std::expected<std::optional<XId>, Error> value =
          denoter.closedScalar(value_or_fail(parse_formula(formulas, text)), {});
      ASSERT_TRUE(value.has_value()) << text << ": " << value.error().message;
      EXPECT_FALSE(value->has_value()) << text << " at 2^" << bits;
      steps.push_back(std::max<std::uint64_t>(ctx.work_spent() - before, 1));
    }
    EXPECT_LE(steps[1], 2 * steps[0]) << text << ": " << steps[0] << " and " << steps[1] << " steps at 2^12 and 2^20";
  }
}

// L29, L32, L35 and L36's sums at n = 2^12 cost no more steps than the evaluator, which visits their points, spends.
TEST_F(RealBoundTest, ASizesSumCostsNoMoreThanItsVisit) {
  sized(power2(12));
  for (const RealBound &bound : kRealBounds) {
    if (!bound.size || bound.declines) {
      continue;
    }
    std::uint64_t mine = 0;
    ASSERT_TRUE(closed(bound, &mine).has_value());
    Context fresh;
    const PolyId p = value_or_fail(fresh.parse(bound.text));
    Assignment point;
    for (const char *name : {"n", "m", "N"}) {
      point.set(value_or_fail(fresh.param(name)), power2(12));
    }
    const std::uint64_t before = fresh.work_spent();
    ASSERT_TRUE(fresh.evaluate(p, point).has_value()) << bound.text;
    const std::uint64_t visit = fresh.work_spent() - before;
    EXPECT_LE(mine, visit) << bound.programs << ": " << bound.text << ": " << mine << " steps, the visit " << visit;
  }
}

} // namespace
} // namespace marble::math
