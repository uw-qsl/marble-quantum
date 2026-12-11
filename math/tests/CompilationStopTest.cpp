// A stop asked from outside a compilation (CompilationStop.h): it ends the compilation at its meter's next charge,
// however small the charge and however much room the meter has, from whatever scope, as a fault and never as a cut or
// an undecided answer; the fault says where the compilation was, its steps so far, the process's memory and what to
// do. Every kind of scope, and both reasons.

#include <gtest/gtest.h>

#include <string>

#include "Metered.h"
#include "TestUtil.h"
#include "marble/math/CompilationStop.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

constexpr MemoryReading kReading{.atStart = 1'000,
                                 .now = 950'000,
                                 .inUse = 940'000,
                                 .mayUse = 1'000'000,
                                 .mayUseSource = "the machine's memory",
                                 .raise = "use a machine with more memory"};

// The stop request this thread answers to while it lives.
class AnsweringStops {
public:
  explicit AnsweringStops(CompilationStop &stop) { set_compilation_stop_of_this_thread(&stop); }
  ~AnsweringStops() { set_compilation_stop_of_this_thread(nullptr); }
  AnsweringStops(const AnsweringStops &) = delete;
  AnsweringStops &operator=(const AnsweringStops &) = delete;
  AnsweringStops(AnsweringStops &&) = delete;
  AnsweringStops &operator=(AnsweringStops &&) = delete;
};

// The next charge after a request, of no operations: it is the one refused. (A meter that settled its accounts in
// batches answered only at its next settling, up to 1,024 charges on: under a loaded machine the watcher then ended
// the process on a compilation that was about to stop.)
std::expected<void, Error> theNextCharge(const Context &ctx) {
  return ctx.spend_ops(SaturatingCount(0), "the next charge");
}

TEST(CompilationStop, EndsTheCompilationAtTheNextChargeFromEveryScopeAsAFault) {
  for (const ScopeKind kind : {ScopeKind::attempt, ScopeKind::decision, ScopeKind::pricing, ScopeKind::certificate,
                               ScopeKind::circuit, ScopeKind::optional_read}) {
    for (const CompilationStop::Reason reason : {CompilationStop::Reason::interrupt, CompilationStop::Reason::memory}) {
      SCOPED_TRACE(static_cast<int>(kind));
      SCOPED_TRACE(static_cast<int>(reason));
      Context ctx;
      CompilationStop stop;
      const AnsweringStops answering(stop);
      (void)value_or_fail(ctx.parse("(n + 1)^4")); // work before the request goes on as ever
      {
        const MeterScope scope(ctx, kind, 1'000'000);
        const MeterSite site(ctx, {.stage = "selection", .ruleOrConstruction = "diagonal"});
        ASSERT_TRUE(ctx.spend_ops(SaturatingCount(1), "a charge before the request").has_value());
        stop.request(reason, kReading);
        const std::expected<void, Error> charged = theNextCharge(ctx);
        ASSERT_FALSE(charged.has_value());
        const Error &fault = charged.error();
        EXPECT_EQ(fault.code, ErrorCode::internal);
        EXPECT_EQ(fault.outside_stop,
                  reason == CompilationStop::Reason::interrupt ? OutsideStop::interrupt : OutsideStop::memory);
        EXPECT_NE(fault.message.find(" during selection (`diagonal`), after "), std::string::npos) << fault.message;
        EXPECT_NE(fault.message.find(" steps of compilation_steps"), std::string::npos) << fault.message;
        EXPECT_NE(fault.message.find("held 1000 bytes when the compilation started and 950000 bytes now"),
                  std::string::npos)
            << fault.message;
        EXPECT_NE(fault.message.find(reason == CompilationStop::Reason::interrupt ? "compile the program again"
                                                                                  : "free memory your session holds"),
                  std::string::npos)
            << fault.message;
        // what decided a memory stop: the memory in use, what the process holds less the freed blocks it holds
        EXPECT_EQ(fault.message.find("950000 bytes now, 940000 of them in use") != std::string::npos,
                  reason == CompilationStop::Reason::memory)
            << fault.message;
      }
      // the scope's end passes the fault on: the compilation is ended, never cut, and no decision is left undecided
      ASSERT_TRUE(ctx.meter_refusal().has_value());
      EXPECT_EQ(ctx.meter_refusal()->outside_stop,
                reason == CompilationStop::Reason::interrupt ? OutsideStop::interrupt : OutsideStop::memory);
      EXPECT_EQ(ctx.undecided(), 0U);
      EXPECT_FALSE(ctx.parse("n + 1").has_value());
    }
  }
}

TEST(CompilationStop, TheFirstReasonStaysAndNoRequestStopsNothing) {
  Context ctx;
  CompilationStop stop;
  const AnsweringStops answering(stop);
  EXPECT_FALSE(stop.requested());
  (void)value_or_fail(ctx.parse("(n + m + 1)^6")); // no request: the compilation goes on
  stop.request(CompilationStop::Reason::memory, kReading);
  stop.request(CompilationStop::Reason::interrupt, kReading);
  ASSERT_TRUE(stop.requested());
  const std::expected<void, Error> charged = theNextCharge(ctx);
  ASSERT_FALSE(charged.has_value());
  EXPECT_EQ(charged.error().outside_stop, OutsideStop::memory);
}

// Where the process must end before the compilation reaches a point where it could stop, the text has the reason, the
// memory and what to do, and no place.
TEST(CompilationStop, TheTextWithNoPlaceSaysWhyAndTheMemory) {
  const std::string text = compilation_stop_text(CompilationStop::Reason::memory, kReading, "");
  EXPECT_NE(text.find("the compilation was stopped by the memory net: a fault of this run"), std::string::npos) << text;
  EXPECT_NE(text.find("held 1000 bytes when the compilation started and 950000 bytes now"), std::string::npos) << text;
  EXPECT_NE(text.find("or use a machine with more memory"), std::string::npos) << text;
  EXPECT_EQ(text.find(" during "), std::string::npos) << text;
}

// Where nothing the process holds is in freed blocks, the memory in use is all of it.
TEST(CompilationStop, TheTextSaysWhenAllTheMemoryHeldIsInUse) {
  MemoryReading reading = kReading;
  reading.inUse = reading.now;
  const std::string text = compilation_stop_text(CompilationStop::Reason::memory, reading, "");
  EXPECT_NE(text.find("950000 bytes now, all of them in use"), std::string::npos) << text;
}

TEST(CompilationStop, TheNetIsNinetyPercentExactlyForEveryCount) {
  EXPECT_EQ(memory_net_limit(1'000), 900U);
  EXPECT_EQ(memory_net_limit(17'179'869'184), 15'461'882'265U); // 16 GiB
  EXPECT_EQ(memory_net_limit(~std::uint64_t{0}), ~std::uint64_t{0} / 100 * 90 + (~std::uint64_t{0} % 100 * 90 / 100));
  EXPECT_EQ(memory_net_limit(0), 0U);
}

} // namespace
} // namespace marble::math
