// construct::linear (Construct/Registers.h): whether an index polynomial is a·x + b in one variable, a and b free of
// it. The answer for every form, against the definition worked out here (p − (p(1) − p(0))·x − p(0) is 0). That the
// answer for (x + 1)^k costs the same at any literal k (the definition would write 2^k out) is
// tests/test_power_of_any_exponent.py's ladder below the bits a number may have.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "Construct/Registers.h"
#include "marble/math/Context.h"

namespace marble::construct {
namespace {

math::PolyId read(math::Context &ctx, const std::string &text) {
  const std::expected<math::PolyId, math::Error> p = ctx.parse(text, math::Sort::index);
  EXPECT_TRUE(p.has_value()) << text << ": " << (p.has_value() ? "" : p.error().message);
  return p.value_or(ctx.constant(math::Rational(0)));
}

// The definition, by substitution: p is linear in x exactly where p − (p(1) − p(0))·x − p(0) is 0.
std::optional<Linear> byDefinition(math::Context &ctx, math::PolyId p, math::SymbolId variable) {
  const std::pair<math::SymbolId, math::PolyId> zero{variable, ctx.constant(math::Rational(0))};
  const std::pair<math::SymbolId, math::PolyId> one{variable, ctx.constant(math::Rational(1))};
  const math::PolyId b = *ctx.substitute(p, std::span(&zero, 1));
  const math::PolyId a = *ctx.sub(*ctx.substitute(p, std::span(&one, 1)), b);
  const math::PolyId rest = *ctx.sub(p, *ctx.add(*ctx.mul(a, ctx.symbol(variable)), b));
  return ctx.constant_value(rest) == std::optional(math::Rational(0)) ? std::optional(Linear{.a = a, .b = b})
                                                                      : std::nullopt;
}

TEST(LinearInIndex, EveryFormHasTheDefinitionsAnswer) {
  math::Context ctx;
  const math::SymbolId x = *ctx.var("x");
  const std::vector<std::pair<std::string, bool>> forms{
      {"3 * $x + N", true},
      {"$x * N + 2^N", true}, // a power that does not read x is a coefficient
      {"$x * $y + 1", true},
      {"5", true},
      {"N^2 + 2^(N + 1)", true}, // x nowhere: a = 0
      {"$x^2", false},
      {"$x * $x * N + $x", false},
      {"2^$x", false}, // x in an exponent
      {"$x * 2^$x", false},
      {"mod($x, 4)", false}, // x in an operation's argument
      {"$x + mod($x + N, 2)", false},
      {"mod(N, 4) * $x + div(N, 2)", true},
      {"$x + mod(div(mod($y, 7), 2), 5)", true},
      {"mod(div(mod($x, 7), 2), 5)", false}, // read three symbols down
      {"pow($x + 1, N)", false},             // a power kept as an operation, whose base reads x
      {"$x + pow($y + 1, N)", true},
  };
  for (const auto &[text, linearInX] : forms) {
    const math::PolyId p = read(ctx, text);
    const std::expected<std::optional<Linear>, math::Error> found = linear(ctx, p, x);
    ASSERT_TRUE(found.has_value()) << text << ": " << found.error().message;
    const std::optional<Linear> &got = *found;
    const std::optional<Linear> wanted = byDefinition(ctx, p, x);
    EXPECT_EQ(wanted.has_value(), linearInX) << text;
    ASSERT_EQ(got.has_value(), wanted.has_value()) << text;
    if (got.has_value() && wanted.has_value()) {
      EXPECT_EQ(got->a, wanted->a) << text;
      EXPECT_EQ(got->b, wanted->b) << text;
    }
  }
}

} // namespace
} // namespace marble::construct
