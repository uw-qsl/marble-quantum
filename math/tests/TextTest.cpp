// The text form: canonical printing, lenient reading, round trips, and every rejection.

#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Context.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using testing::canonical;
using testing::domain_of;
using testing::read;
using testing::value_or_fail;

TEST(Text, Numbers) {
  EXPECT_EQ(Integer(0).text(), "0");
  EXPECT_EQ(Integer(-42).text(), "-42");
  EXPECT_EQ((*Integer::from_decimal("-000123")).text(), "-123");
  EXPECT_EQ((*Rational::fraction(Integer(6), Integer(-4))).text(), "-3/2");
  EXPECT_EQ(Rational(Integer(7)).text(), "7");
  EXPECT_EQ((*Rational::from_text("10/4")).text(), "5/2");
}

TEST(Text, Symbols) {
  Context ctx;
  EXPECT_EQ(canonical(ctx, "$j.2 + $c1 + lookup[vel]($i.1)"), "$c1 + $j.2 + lookup[vel]($i.1)");
  EXPECT_EQ(canonical(ctx, "2^n * 3^(n + 1) * d^L"), "2^n * 3^(n + 1) * d^L");
  EXPECT_EQ(canonical(ctx, "3 * 2^n * 3^n"), "2^n * 3^(n + 1)");
  EXPECT_EQ(canonical(ctx, "3/2 * N - 1/2"), "3/2 * N - 1/2");
  EXPECT_EQ(canonical(ctx, "(N^2 + N) / 2"), "1/2 * N^2 + 1/2 * N");
}

// Reading then printing gives the canonical text; printing then reading, as the value's sort, gives the same id.
TEST(Text, RoundTrips) {
  Context ctx(domain_of("n >= 1"));
  const std::vector<const char *> kExamples = {
      "N^2 + N + 1", "2^(n + 1) - 1", "3 * 2^(n - 1) + n", "d^(L + 1) - L", "mod($i + 1, N) * div($j.2, 4)",
      "xor($i, $j) - and($i, 3) + shr($i, 1) + shl(1, n) + parity($i)", "pow($i, $j) + pow(2, n - 3)",
      "isum[N]($1^2) + iprod[2, M]($1.1 + $1.2)", "lookup[t]($i, $j.1) + 1/3", "-x",
      // Laurent powers merge always, and read back
      // (the merged exponent here was not decidable)
      "2^((n - 1)^2) * 2^((m - 1)^2)", "2^-1 * 3^(n - 2) + 1/6 * 3^n"};
  for (const char *example : kExamples) {
    const PolyId p = read(ctx, example);
    const std::string text = ctx.text(p);
    EXPECT_EQ(read(ctx, text, ctx.sort(p)), p) << example << " -> " << text;
    EXPECT_EQ(ctx.text(read(ctx, text, ctx.sort(p))), text);
  }
  // An index value's prime power reads back as index: 2^((n - 1)^2) on n >= 1 is 2 * 2^(n^2 - 2 * n), printed
  // 2^(n^2 - 2 * n + 1), since in 2 * 2^(n^2 - 2 * n) the power is 0 at n = 1.
  const PolyId index = read(ctx, "2^((n - 1)^2)", Sort::index);
  EXPECT_EQ(ctx.text(index), "2^(n^2 - 2 * n + 1)");
  EXPECT_EQ(read(ctx, ctx.text(index), Sort::index), index);
  // The printed order is graded: N^2 before M, where an order ignoring total degree puts M first.
  EXPECT_EQ(ctx.text(read(ctx, "M + N^2 + M * N")), "M * N + N^2 + M");
}

struct Rejection {
  const char *text;
  ErrorCode code;
  const char *message;  // a part of the diagnostic
  std::uint32_t offset; // where it points
};

// A value's text read as its sort is the value (the scalar 0 of "1/2 * 0" must not print as
// 0, which as written is the index 0; nor 776^(7/7 - q)'s exponent, the scalar 1 - q, as the index one).
// Scalar text is embedded; as written, an integer literal is index; an exponent is index.
TEST(Text, AValueReadsBackAsItsSort) {
  Context ctx(domain_of("n >= 0"));
  for (const char *text : {"1/2 * 0", "1/2 * 2 * n + 1", "n^2 + 3", "1/2 * n + 1/2", "2 - 776^(7/7 - q)"}) {
    const PolyId scalar = value_or_fail(ctx.parse(text, Sort::scalar));
    EXPECT_EQ(ctx.sort(scalar), Sort::scalar) << text;
    EXPECT_EQ(value_or_fail(ctx.parse(ctx.text(scalar), Sort::scalar)), scalar) << text;
    const PolyId written = value_or_fail(ctx.parse(text));
    EXPECT_EQ(value_or_fail(ctx.parse(ctx.text(written), ctx.sort(written))), written) << text;
  }
  EXPECT_EQ(ctx.sort(value_or_fail(ctx.parse("n + 1"))), Sort::index);
  EXPECT_EQ(ctx.sort(value_or_fail(ctx.parse("n + 1", Sort::scalar))), Sort::scalar);
}

TEST(Text, Rejections) {
  // One malformed input for each rejection, plus the budget and the binders.
  const std::vector<Rejection> kRejections = {
      {.text = "N +", .code = ErrorCode::parse, .message = "expected an operand", .offset = 3},        // malformed text
      {.text = "(N + 1", .code = ErrorCode::parse, .message = "expected ')'", .offset = 6},            // malformed text
      {.text = "N ! 2", .code = ErrorCode::parse, .message = "unexpected character '!'", .offset = 2}, // malformed text
      {.text = "N N",
       .code = ErrorCode::parse,
       .message = "after a complete expression",
       .offset = 2},                                                                           // malformed text
      {.text = "12abc", .code = ErrorCode::parse, .message = "malformed number", .offset = 2}, // malformed text
      {.text = "N / M",
       .code = ErrorCode::parse,
       .message = "divided only by a nonzero number",
       .offset = 2}, // not a polynomial operation
      {.text = "N / 0", .code = ErrorCode::parse, .message = "divided only by a nonzero number", .offset = 2},
      {.text = "mod(N)", .code = ErrorCode::parse, .message = "takes 2 argument(s), not 1", .offset = 0},
      {.text = "ceil(N)",
       .code = ErrorCode::parse,
       .message = "unknown operation 'ceil'",
       .offset = 0}, // an unknown operation name
      {.text = "isum(N)", .code = ErrorCode::parse, .message = "expected '['", .offset = 4},
      {.text = "$j.0",
       .code = ErrorCode::parse,
       .message = "not a list of positive integers",
       .offset = 3}, // a var path
      {.text = "$j.x", .code = ErrorCode::parse, .message = "not a list of positive integers", .offset = 3},
      {.text = "$j.", .code = ErrorCode::parse, .message = "not a list of positive integers", .offset = 3},
      {.text = "$1", .code = ErrorCode::parse, .message = "outside any binder", .offset = 0},
      {.text = "isum[N]($1.2)", .code = ErrorCode::parse, .message = "does not name a component", .offset = 8},
      {.text = "d^(L - 1)",
       .code = ErrorCode::domain,
       .message = "cannot decide L - 1 >= 0",
       .offset = 1}, // a parameter's power, which may be 0^-1 (a prime's is Laurent: 2^(n - 1) reads)
      {.text = "N^(M - N)", .code = ErrorCode::domain, .message = "cannot decide", .offset = 1},
      {.text = "x^-1", .code = ErrorCode::domain, .message = "not a natural number", .offset = 1},
      {.text = "(N + 1)^n", .code = ErrorCode::parse, .message = "write pow(base, exponent)", .offset = 0},
      {.text = "(a + b + c + d + e)^64", .code = ErrorCode::budget_exceeded, .message = "budget", .offset = 19},
      // 9^9^9 is the atom 3^774840978 (a power past any number), which no exponent is: towers are not read
      {.text = "9^9^9^9", .code = ErrorCode::parse, .message = "not 3^774840978", .offset = 1},
      {.text = "x^4000000000 * x^4000000000",
       .code = ErrorCode::budget_exceeded,
       .message = "past 2^32 - 1",
       .offset = 13},
      {.text = "(x^65536)^65536", .code = ErrorCode::budget_exceeded, .message = "past 2^32 - 1", .offset = 9},
  };
  for (const Rejection &rejection : kRejections) {
    Context ctx;
    const std::expected<PolyId, Error> p = ctx.parse(rejection.text);
    ASSERT_FALSE(p.has_value()) << rejection.text << " was accepted as " << ctx.text(*p);
    EXPECT_EQ(p.error().code, rejection.code) << rejection.text << ": " << p.error().message;
    EXPECT_NE(p.error().message.find(rejection.message), std::string::npos)
        << rejection.text << ": " << p.error().message;
    EXPECT_EQ(p.error().offset, rejection.offset) << rejection.text << ": " << p.error().message;
  }
}

// Reading this power must not run the decider on its exponent for long.
TEST(Text, AnUndecidableExponentIsRejectedQuickly) {
  Context ctx;
  const std::expected<PolyId, Error> p = ctx.parse("N^-( -(N + 1)^20+ 1)^20 0+00 - 1");
  ASSERT_FALSE(p.has_value());
  EXPECT_EQ(p.error().code, ErrorCode::domain);
}

// A power of a 129-digit literal must not run FLINT's general factoring.
// Splitting a base into primes is bounded now (prime_factors), and this base is refused: no symbol stands for its power
// (error.domain, the method's limit and not a budget).
TEST(Text, AHugeLiteralBaseIsRefusedQuickly) {
  Context ctx;
  const std::expected<PolyId, Error> p = ctx.parse("22 *" + std::string(129, '2') + "^n *22^nN^n");
  ASSERT_FALSE(p.has_value());
  EXPECT_EQ(p.error().code, ErrorCode::domain);
}

TEST(Text, DeepNestingIsRefusedNotACrash) {
  Context ctx;
  const std::string deep = std::string(5000, '(') + "N" + std::string(5000, ')');
  const std::expected<PolyId, Error> p = ctx.parse(deep);
  ASSERT_FALSE(p.has_value());
  EXPECT_EQ(p.error().code, ErrorCode::budget_exceeded); // a limit, as formula()'s
  EXPECT_NE(p.error().message.find("nests deeper"), std::string::npos);
  const std::string minus = std::string(5000, '-') + "N";
  EXPECT_FALSE(ctx.parse(minus).has_value());
}

// A literal past the bits budget is refused before it is converted, by both readers under their budgets.
// Only the check before converting counts digits.
TEST(Text, ALiteralPastTheBitsBudgetIsRefusedBeforeItIsConverted) {
  const std::string digits(6'000'000, '7'); // more than 3 * 5,999,999 > 2^24 bits
  Context ctx;
  Formulas formulas;
  const std::expected<PolyId, Error> p = ctx.parse(digits + " * N");
  const std::expected<ExprId, Error> e = parse_formula(formulas, digits + " * N");
  for (const Error &error : {p.error(), e.error()}) {
    EXPECT_EQ(error.code, ErrorCode::budget_exceeded);
    EXPECT_NE(error.message.find("a literal of 6000000 digits"), std::string::npos) << error.message;
  }
  const Budget small{.number_bits = 64};
  EXPECT_EQ(Integer::from_decimal(std::string(20, '9'), small).error().code, ErrorCode::budget_exceeded); // 67 bits
  EXPECT_TRUE(Integer::from_decimal(std::string(19, '9'), small).has_value());                            // 64 bits
}

TEST(Text, Domains) {
  EXPECT_EQ(domain_of("n >= 1, N >= 2").text(), "N >= 2, n >= 1");
  EXPECT_EQ(domain_of("n>=1,n>=3").minimum("n"), Integer(3));
  EXPECT_EQ(domain_of("").minimum("n"), Integer(0));
  EXPECT_FALSE(Domain::parse("n >= -1").has_value());
  EXPECT_FALSE(Domain::parse("n > 1").has_value());
  EXPECT_FALSE(Domain::parse("2n >= 1").has_value());
  EXPECT_FALSE(Domain::parse("n >= 1,").has_value());
  // a constraint on an expression is kept as written, after the minima, each once (Range (n − m) needs n − m
  // >= 1, c^(n − m) needs n − m >= 0), and read back as it
  const Domain irregular = domain_of("n >= 1, 0 - m + n >= 0, m >= 0, 2^(n - m) + 1 >= 1, 0 - m + n >= 0");
  EXPECT_EQ(irregular.text(), "m >= 0, n >= 1, 0 - m + n >= 0, 2^(n - m) + 1 >= 1");
  EXPECT_EQ(irregular.constraints().size(), 2U);
  EXPECT_EQ(domain_of(irregular.text()), irregular);
  EXPECT_EQ(irregular.minimum("m"), Integer(0));
  EXPECT_FALSE(Domain::parse("n - >= 1").has_value()); // no expression
  EXPECT_FALSE(Domain::parse(">= 1").has_value());
  EXPECT_FALSE(Domain::parse("n - m >= x").has_value());
  // a comma inside a constraint's formula is no separator
  const Domain inner = domain_of("n >= 1, phase(n, 2) >= 0, m >= 2");
  EXPECT_EQ(inner.constraints().size(), 1U);
  EXPECT_EQ(inner.constraints().front().expr, "phase(n, 2)");
  EXPECT_EQ(inner.minimum("m"), Integer(2));
  EXPECT_EQ(domain_of(inner.text()), inner);
}

} // namespace
} // namespace marble::math
