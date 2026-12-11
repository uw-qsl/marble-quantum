#pragma once

// Helpers for marble_math's unit tests: read a polynomial from text, failing the test on a rejection.

#include <cstdlib>
#include <format>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>

#include <gtest/gtest.h>

#include "marble/math/Context.h"
#include "marble/math/Domain.h"
#include "marble/math/Measure.h"

namespace marble::math::testing {

// A cost in the units of the work budget (Budget.h): the steps that `run` charges to a fresh Context on `domain` under
// `budget`, the same on every build and machine. In the measure build, the compiler's count of the code `run` runs
// there instead (Measure.h): the measure the cost promise is tested by, which no uncharged loop escapes, so that the
// same tests assert the promise on it. The tests assert costs so, never in seconds, which measure the machine as much
// as the code.
template <class Run>
std::uint64_t work_of(Run &&run, const Domain &domain = Domain(), const Budget &budget = Budget{}) {
  Context ctx(domain, budget);
  if constexpr (kCompilerCounts) {
    const std::uint64_t before = compiler_count();
    run(ctx);
    return compiler_count() - before;
  } else {
    run(ctx);
    return ctx.work_spent();
  }
}

// The work of `step` alone, on a Context that already holds its input: its steps, or in the measure build its
// compiler's count (work_of).
template <class Step> std::uint64_t work_in([[maybe_unused]] Context &ctx, Step &&step) {
  if constexpr (kCompilerCounts) {
    const std::uint64_t before = compiler_count();
    step();
    return compiler_count() - before;
  } else {
    const std::uint64_t before = ctx.work_spent();
    step();
    return ctx.work_spent() - before;
  }
}

// The meter's steps that `run` charges to a fresh Context, and that `step` charges, in every build: for a test of the
// meter's own charges, refusals and budgets, which the compiler's count does not stand in for.
template <class Run>
std::uint64_t steps_of(Run &&run, const Domain &domain = Domain(), const Budget &budget = Budget{}) {
  Context ctx(domain, budget);
  run(ctx);
  return ctx.work_spent();
}
template <class Step> std::uint64_t steps_in(Context &ctx, Step &&step) {
  const std::uint64_t before = ctx.work_spent();
  step();
  return ctx.work_spent() - before;
}

// How a cost grows when its size doubles: the work of `run(ctx, 2 n)` over that of `run(ctx, n)`, or what `run` returns
// when it measures a step itself (work_in). A linear cost keeps it near 2, a quadratic one near 4, a cubic one near 8
// and a quartic one near 16: kLinear, kQuadratic and kCubic, between them, tell them apart.
inline constexpr double kLinear = 3;
inline constexpr double kQuadratic = 6;
inline constexpr double kCubic = 12;
template <class Run> double growth(Run &&run, std::uint64_t n, const Domain &domain = Domain()) {
  const auto cost = [&](std::uint64_t size) {
    if constexpr (std::is_void_v<std::invoke_result_t<Run &, Context &, std::uint64_t>>) {
      return work_of([&](Context &ctx) { run(ctx, size); }, domain);
    } else {
      Context ctx(domain);
      return static_cast<std::uint64_t>(run(ctx, size));
    }
  };
  const std::uint64_t small = cost(n);
  const std::uint64_t large = cost(2 * n);
  EXPECT_GT(small, 0U) << "nothing charged: a growth of no work proves nothing";
  return small == 0 ? static_cast<double>(large) : static_cast<double>(large) / static_cast<double>(small);
}

inline Domain domain_of(std::string_view text) {
  std::expected<Domain, Error> domain = Domain::parse(text);
  EXPECT_TRUE(domain.has_value()) << text;
  return domain.has_value() ? *domain : Domain();
}

// The polynomial `text` reads as, on the Context's domain; the zero polynomial (and a test failure) when it is
// rejected.
inline PolyId read(Context &ctx, std::string_view text, std::optional<Sort> sort = std::nullopt) {
  const std::expected<PolyId, Error> p = ctx.parse(text, sort);
  EXPECT_TRUE(p.has_value()) << "'" << text << "' was rejected: " << (p.has_value() ? "" : p.error().message);
  return p.has_value() ? *p : PolyId(0);
}

// The value of `result`; a test failure, and T{}, when it is an error: a refused operation fails the test instead of
// crashing it.
template <class T> T value_or_fail(std::expected<T, Error> result) {
  if (!result.has_value()) {
    ADD_FAILURE() << "error: " << result.error().message;
    return T{};
  }
  return *std::move(result);
}

// Whether `result` is a refusal over the budget, with `part` in its message.
template <class T>
::testing::AssertionResult refused(const std::expected<T, Error> &result, std::string_view part = "") {
  if (result.has_value()) {
    return ::testing::AssertionFailure() << "accepted, not refused";
  }
  if (result.error().code != ErrorCode::budget_exceeded || !result.error().message.contains(part)) {
    return ::testing::AssertionFailure() << "rejected otherwise: " << result.error().message;
  }
  return ::testing::AssertionSuccess();
}

// (name0 + name1 + ... + name(n-1)).
inline std::string sum_of(std::string_view name, int n) {
  std::string out = "(";
  for (int i = 0; i < n; ++i) {
    out += std::format("{}{}{}", i == 0 ? "" : " + ", name, i);
  }
  return out + ")";
}

// A Context on `domain` whose budget is `limits` with its work raised by what reading `texts` costs a fresh Context:
// one budget serves a whole compilation, so a test of one operation's budget reads its operands first, as cheaply.
inline std::unique_ptr<Context> budgeted(Budget limits, std::initializer_list<std::string_view> texts = {},
                                         const Domain &domain = {}) {
  Context probe(domain);
  for (const std::string_view text : texts) {
    EXPECT_TRUE(probe.parse(text).has_value()) << text;
  }
  limits.compilation_steps += probe.work_spent();
  return std::make_unique<Context>(domain, limits);
}

// The canonical text of what `text` reads as.
inline std::string canonical(Context &ctx, std::string_view text) { return ctx.text(read(ctx, text)); }

} // namespace marble::math::testing
