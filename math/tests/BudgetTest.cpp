// Each budget at each public operation that takes a Context, the
// operation's inputs built first: a value or a clean refusal, error.budget_exceeded naming the budget, never an
// internal error. The work budget is set to exactly what the inputs used, so an operation that spends anything more
// refuses itself (at zero, most cases refused building their inputs); nodes and bits to the inputs' largest, degree to
// 0.

#include <algorithm>
#include <array>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Canonical.h"
#include "marble/math/Decide.h"
#include "marble/math/Interval.h"
#include "marble/math/Views.h"

namespace marble::math {
namespace {

using testing::domain_of;
using testing::refused;
using testing::value_or_fail;

template <class T> std::optional<Error> error_of(const std::expected<T, Error> &out) {
  return out.has_value() ? std::nullopt : std::optional(out.error());
}

struct Inputs {
  std::vector<PolyId> p; // read as written
  std::vector<ExprId> e; // formulas
};

struct Case {
  const char *name;
  std::vector<const char *> polys;
  std::vector<const char *> formulas;
  std::function<std::optional<Error>(Context &, Formulas &, const Inputs &)> run;
};

const std::vector<Case> &cases() {
  static const std::vector<Case> all = {
      {.name = "param", .run = [](Context &ctx, Formulas &, const Inputs &) { return error_of(ctx.param("q")); }},
      {.name = "var", .run = [](Context &ctx, Formulas &, const Inputs &) { return error_of(ctx.var("y")); }},
      {.name = "power",
       .polys = {"n + 3"},
       .run = [](Context &ctx, Formulas &, const Inputs &in) { return error_of(ctx.power(Integer(12), in.p[0])); }},
      {.name = "opaque",
       .polys = {"n + 1"},
       .run =
           [](Context &ctx, Formulas &, const Inputs &in) {
             const std::array args = {in.p[0], ctx.constant(Rational(2))};
             return error_of(ctx.opaque(OpaqueOp::div, args));
           }},
      {.name = "bind",
       .polys = {"n", "$x * n + 1"},
       .run =
           [](Context &ctx, Formulas &, const Inputs &in) {
             return error_of(ctx.bind(OpaqueOp::isum, "x", std::span(in.p).first(1), in.p[1]));
           }},
      {.name = "add",
       .polys = {"n^2 + 1", "n + 7"},
       .run = [](Context &ctx, Formulas &, const Inputs &in) { return error_of(ctx.add(in.p[0], in.p[1])); }},
      {.name = "sum",
       .polys = {"n^2 + 1", "n + 7", "m"},
       .run = [](Context &ctx, Formulas &, const Inputs &in) { return error_of(ctx.sum(in.p)); }},
      {.name = "sub",
       .polys = {"n^2 + 1", "m"},
       .run = [](Context &ctx, Formulas &, const Inputs &in) { return error_of(ctx.sub(in.p[0], in.p[1])); }},
      {.name = "neg",
       .polys = {"n^2 + 1"},
       .run = [](Context &ctx, Formulas &, const Inputs &in) { return error_of(ctx.neg(in.p[0])); }},
      {.name = "mul",
       .polys = {"n^2 + 1", "n + m"},
       .run = [](Context &ctx, Formulas &, const Inputs &in) { return error_of(ctx.mul(in.p[0], in.p[1])); }},
      {.name = "scale",
       .polys = {"n^2 + 1"},
       .run = [](Context &ctx, Formulas &, const Inputs &in) { return error_of(ctx.scale(in.p[0], Rational(6))); }},
      {.name = "pow",
       .polys = {"n + 2^n + 1"},
       .run = [](Context &ctx, Formulas &, const Inputs &in) { return error_of(ctx.pow(in.p[0], 5)); }},
      {.name = "substitute",
       .polys = {"n^3 + n", "m + 1"},
       .run =
           [](Context &ctx, Formulas &, const Inputs &in) {
             const std::array map = {std::pair(*ctx.param("n"), in.p[1])};
             return error_of(ctx.substitute(in.p[0], map));
           }},
      {.name = "evaluate",
       .polys = {"n^3 + 2^n"},
       .run =
           [](Context &ctx, Formulas &, const Inputs &in) {
             Assignment at;
             at.set(*ctx.param("n"), Integer(40));
             return error_of(ctx.evaluate(in.p[0], at));
           }},
      {.name = "parse",
       .run = [](Context &ctx, Formulas &,
                 const Inputs &) { return error_of(ctx.parse("n * (n + 1) / 2", Sort::index)); }},
      {.name = "sign",
       .polys = {"n^3 - 10 * n^2 + 1"},
       .run = [](Context &ctx, Formulas &, const Inputs &in) { return error_of(sign(ctx, in.p[0])); }},
      {.name = "nonneg",
       .polys = {"n^2 - 3 * n + 3 + div(n, 2)"},
       .run = [](Context &ctx, Formulas &, const Inputs &in) { return error_of(nonneg(ctx, in.p[0])); }},
      {.name = "canonical",
       .formulas = {"(n + 1)^2 - n * (n + 2)"},
       .run = [](Context &ctx, Formulas &f, const Inputs &in) { return error_of(canonical(ctx, f, in.e[0])); }},
      {.name = "equal",
       .formulas = {"(n + 1)^2", "n^2 + 2 * n + 1"},
       .run = [](Context &ctx, Formulas &f, const Inputs &in) { return error_of(equal(ctx, f, in.e[0], in.e[1])); }},
      {.name = "reads",
       .formulas = {"$x + $y - $x"},
       .run = [](Context &ctx, Formulas &f, const Inputs &in) { return error_of(reads(ctx, f, in.e[0])); }},
      {.name = "reading",
       .formulas = {"$x * $y + $x"},
       .run = [](Context &ctx, Formulas &f, const Inputs &in) { return error_of(reading(ctx, f, in.e[0], "x", "y")); }},
      {.name = "check_declared",
       .formulas = {"$x + n"},
       .run = [](Context &ctx, Formulas &f, const Inputs &in) { return error_of(check_declared(ctx, f, in.e[0])); }},
      {.name = "interval",
       .formulas = {"(n + 5) mod 7"},
       .run = [](Context &ctx, Formulas &f, const Inputs &in) -> std::optional<Error> {
         const std::expected<std::optional<Interval>, Error> range = interval(ctx, f, in.e[0]);
         if (!range.has_value() || !range->has_value()) {
           return error_of(range);
         }
         return error_of(width(ctx, **range));
       }},
      {.name = "components",
       .formulas = {"$x + $y + 1"},
       .run = [](Context &ctx, Formulas &f, const Inputs &in) { return error_of(components(ctx, f, in.e[0])); }},
      {.name = "declare",
       .polys = {"n + 1"},
       .run = [](Context &ctx, Formulas &, const Inputs &in) -> std::optional<Error> {
         const std::optional<Error> table = error_of(declare_table(ctx, Table{.name = "t",
                                                                              .sort = Sort::index,
                                                                              .shape = {ctx.constant(Rational(2))},
                                                                              .entries = {in.p[0], in.p[0]}}));
         return table.has_value() ? table : error_of(declare_const(ctx, "a"));
       }},
      {.name = "cut",
       .polys = {"n + 1"},
       .run =
           [](Context &ctx, Formulas &, const Inputs &in) {
             Context cut(domain_of("n >= 3, m >= 0"), ctx); // its own zeros held, on the shared meter
             const std::expected<PolyId, Error> p = cut.parse(ctx.text(in.p[0]));
             return p.has_value() ? error_of(cut.mul(*p, *p)) : p.error();
           }},
  };
  return all;
}

const char *const kDomain = "n >= 0, m >= 0";

// The case's inputs, read in ctx; nullopt (a test failure) when they are refused.
std::optional<Inputs> prepare(Context &ctx, Formulas &formulas, const Case &c) {
  Inputs in;
  for (const char *text : c.polys) {
    const std::expected<PolyId, Error> p = ctx.parse(text);
    if (!p.has_value()) {
      ADD_FAILURE() << c.name << ": the input " << text << " was refused: " << p.error().message;
      return std::nullopt;
    }
    in.p.push_back(*p);
  }
  for (const char *text : c.formulas) {
    in.e.push_back(value_or_fail(parse_formula(formulas, text)));
  }
  return in;
}

// What a case's inputs use, and whether its operation spends more, at the defaults.
struct Use {
  std::uint64_t work = 0;
  std::uint64_t nodes = 0;
  std::uint64_t bits = 0;
  bool spends = false;
};

Use measured(const Case &c) {
  Context ctx(domain_of(kDomain));
  Formulas formulas;
  const std::optional<Inputs> in = prepare(ctx, formulas, c);
  Use use{.work = ctx.work_spent()};
  for (const PolyId p : in.has_value() ? in->p : std::vector<PolyId>()) {
    use.nodes = std::max<std::uint64_t>(use.nodes, ctx.terms(p).size());
    for (const Term &term : ctx.terms(p)) {
      use.bits = std::max(use.bits, term.coefficient.numerator_bits() + term.coefficient.denominator_bits());
    }
  }
  const std::optional<Error> error = in.has_value() ? c.run(ctx, formulas, *in) : std::nullopt;
  EXPECT_FALSE(error.has_value()) << c.name << " at the defaults: " << (error ? error->message : "");
  EXPECT_FALSE(ctx.internal_error().has_value()) << c.name;
  use.spends = ctx.work_spent() > use.work;
  return use;
}

TEST(Budgets, EachLimitAtWhatTheInputsUseGivesAValueOrACleanRefusal) {
  for (const Case &c : cases()) {
    const Use use = measured(c);
    struct Limit {
      const char *name;
      Budget budget;
      bool must_refuse;
    };
    const std::array<Limit, 4> limits = {{
        {.name = "compilation_steps", .budget = Budget{.compilation_steps = use.work}, .must_refuse = use.spends},
        {.name = "value_size", .budget = Budget{.value_size = use.nodes}, .must_refuse = false},
        {.name = "number_bits", .budget = Budget{.number_bits = use.bits}, .must_refuse = false},
        {.name = "decider_degree", .budget = Budget{.decider_degree = 0}, .must_refuse = false},
    }};
    for (const Limit &limit : limits) {
      Context ctx(domain_of(kDomain), limit.budget);
      Formulas formulas;
      const std::optional<Inputs> in = prepare(ctx, formulas, c);
      if (!in.has_value()) {
        continue;
      }
      const std::optional<Error> error = c.run(ctx, formulas, *in);
      EXPECT_FALSE(ctx.internal_error().has_value()) << limit.name << " at " << c.name;
      if (limit.must_refuse) {
        EXPECT_TRUE(error.has_value()) << limit.name << " at " << c.name << ": it spends more than its inputs";
      }
      if (error.has_value()) {
        EXPECT_EQ(error->code, ErrorCode::budget_exceeded) << limit.name << " at " << c.name << ": " << error->message;
        EXPECT_NE(error->message.find("budget"), std::string::npos) << error->message;
      }
    }
  }
}

// One shape for every refusal: its kind, for a resource its name, the amount used and the
// amount allowed, its site (tests/ledger/refusal_sites.tsv), and the message ending with them. Fault refusal-no-kind
// leaves them out.
TEST(Budgets, ARefusalHasItsKindResourceAndAmounts) {
  const auto expect_resource = [](const std::expected<PolyId, Error> &out, std::string_view site,
                                  std::string_view resource, std::uint64_t allowed) {
    ASSERT_FALSE(out.has_value());
    const Error &error = out.error();
    EXPECT_EQ(error.code, ErrorCode::budget_exceeded);
    ASSERT_TRUE(error.kind().has_value());
    EXPECT_EQ(*error.kind(), RefusalKind::resource);
    ASSERT_TRUE(error.resource().has_value());
    EXPECT_EQ(error.resource()->name, resource);
    EXPECT_EQ(error.resource()->allowed, allowed);
    EXPECT_EQ(error.site(), site);
    const std::string tail = std::format(
        "[out of a resource: {}: {}, allowed {}]", resource,
        error.resource()->used.has_value() ? std::format("used {}", *error.resource()->used) : std::string("used more"),
        allowed);
    EXPECT_TRUE(error.message.ends_with(tail)) << error.message;
  };
  Context work(domain_of("n >= 0"), Budget{.compilation_steps = 100});
  expect_resource(work.parse("(n + m + 1)^30"), "math.work", "compilation_steps", 100);
  Context bits(Domain(), Budget{.number_bits = 64});
  expect_resource(bits.parse(std::string(40, '9')), "math.value-bits", "number_bits", 64);
  Context nodes(Domain(), Budget{.value_size = 10});
  expect_resource(nodes.parse("(a + b + c + d)^6"), "math.nodes", "value_size", 10);
  Context deep{Domain()};
  expect_resource(deep.parse(std::string(500, '(') + "1" + std::string(500, ')')), "math.levels", "levels", 403);
}

TEST(Budgets, ResourceAdviceUsesEveryKnobsUnitAndOneCommand) {
  for (const auto &setting : budgetKnobs) {
    SCOPED_TRACE(setting.name);
    const Error error = over_resource("test.resource", setting.name, 1050, 900, "test operation").error();
    ASSERT_TRUE(error.resource().has_value());
    const auto command = std::format("--budget {}=1050", setting.name);
    const auto optionAt = error.message.find(command);
    ASSERT_NE(optionAt, std::string::npos);
    EXPECT_EQ(error.message.find(command, optionAt + command.size()), std::string::npos);
    const auto advice = error.resource()->adviceFor("test operation");
    ASSERT_TRUE(advice.has_value());
    EXPECT_EQ(*advice, std::format("The test operation needs 1,050 {}, more than {} = 900; raise it with "
                                   "--budget {}=1050.",
                                   setting.unit, setting.name, setting.name));
  }
}

// An undecided answer an operation needs is a refusal of its own kind, error.domain, with no resource.
TEST(Budgets, AnUndecidedRefusalIsNotAResource) {
  Context ctx(domain_of("n >= 0"));
  const std::expected<PolyId, Error> out = ctx.parse("d^(n - 1)");
  ASSERT_FALSE(out.has_value());
  EXPECT_EQ(out.error().code, ErrorCode::domain);
  ASSERT_TRUE(out.error().kind().has_value());
  EXPECT_EQ(*out.error().kind(), RefusalKind::undecided);
  EXPECT_FALSE(out.error().resource().has_value());
  EXPECT_EQ(out.error().site(), "math.undecided-exponent");
  EXPECT_TRUE(out.error().message.ends_with(" [undecided]")) << out.error().message;
}

} // namespace
} // namespace marble::math
