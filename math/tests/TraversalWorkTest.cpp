#include <cstdint>
#include <string>
#include <vector>

#include <gmp.h>
#include <gtest/gtest.h>

#include "IsolatedTest.h"

#include "ExactAlgebraic.h"
#include "TraversalAllocations.h"
#include "marble/math/Assignment.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

class IntegerAllocationCount {
public:
  IntegerAllocationCount() {
    mp_get_memory_functions(&allocate_, &resize_, &free_);
    bytes_ = 0;
    mp_set_memory_functions(&allocate, &resize, free_);
  }
  IntegerAllocationCount(const IntegerAllocationCount &) = delete;
  IntegerAllocationCount &operator=(const IntegerAllocationCount &) = delete;
  ~IntegerAllocationCount() { mp_set_memory_functions(allocate_, resize_, free_); }
  [[nodiscard]] std::size_t bytes() const { return bytes_; }

private:
  static void *allocate(std::size_t size) {
    bytes_ += size;
    return allocate_(size);
  }
  static void *resize(void *pointer, std::size_t oldSize, std::size_t newSize) {
    bytes_ += newSize;
    return resize_(pointer, oldSize, newSize);
  }

  inline static std::size_t bytes_ = 0;
  inline static void *(*allocate_)(std::size_t) = nullptr;
  inline static void *(*resize_)(void *, std::size_t, std::size_t) = nullptr;
  inline static void (*free_)(void *, std::size_t) = nullptr;
};

TEST(TraversalWork, PrintingAWideSumAllocatesForTheOutput) {
  std::size_t previous = 0;
  for (const std::size_t width : {128, 512, 2048, 8192}) {
    Formulas formulas;
    const auto leaf = parse_formula(formulas, "N");
    ASSERT_TRUE(leaf);
    const auto sum = formula(formulas, Formula{.op = FormulaOp::add, .args = std::vector<ExprId>(width, *leaf)});
    ASSERT_TRUE(sum);
    std::string expected = "N";
    for (std::size_t i = 1; i < width; ++i) {
      expected += " + N";
    }
    std::string printed;
    std::size_t calls;
    {
      const test::AllocationCount counted;
      printed = text(formulas, *sum);
      calls = counted.calls;
    }
    RecordProperty("width_" + std::to_string(width), std::to_string(calls));
    EXPECT_EQ(printed, expected);
    if (previous != 0) {
      EXPECT_LE(calls, 2 * previous) << width;
    }
    previous = calls;
  }
}

TEST(TraversalWork, PropagatingAMissingParameterKeepsOneMessage) {
  std::size_t first = 0;
  for (const std::size_t depth : {8, 32, 128}) {
    Context context;
    Formulas formulas;
    ExactExprs values(context, formulas);
    const std::string name(depth * 64, 'n');
    std::string input;
    for (std::size_t i = 0; i < depth; ++i) {
      input += "pow(2, ";
    }
    input += name;
    input.append(depth, ')');
    const auto size = context.parse(input);
    ASSERT_TRUE(size);
    const auto evaluate = [&] {
      const test::AllocationCount counted(name.size());
      auto answer = values.size_at(*size, Assignment{});
      return std::pair(std::move(answer), counted.messageCalls);
    };
    const auto [answer, calls] = evaluate();
    RecordProperty("depth_" + std::to_string(depth), std::to_string(calls));
    ASSERT_FALSE(answer);
    EXPECT_EQ(answer.error().code, ErrorCode::misuse);
    EXPECT_EQ(answer.error().message, "no value for " + name);
    if (first == 0) {
      first = calls;
    }
    EXPECT_GT(calls, 0U);
    EXPECT_LE(calls, 2 * first) << depth;
  }
}

struct PhaseCost {
  std::uint64_t steps;
  std::size_t bytes;
};

PhaseCost declinedPhase(std::size_t width, std::size_t coefficientBits) {
  Context context;
  Formulas formulas;
  ExactExprs values(context, formulas);
  std::vector<XId> summands;
  XId term = values.number(2);
  for (std::size_t i = 0; i < width; ++i) {
    term = values.exp(term);
    summands.push_back(term);
  }
  const XId turn = values.butterfly(values.add(summands), values.pi(), false);
  const XId angle = values.mul(values.number(Rational(power2(coefficientBits - 1))), turn);
  const auto before = context.work_spent();
  const IntegerAllocationCount counted;
  const auto phase = values.algebraic().phase_value(angle);
  const auto bytes = counted.bytes();
  EXPECT_FALSE(phase);
  EXPECT_FALSE(context.meter_refused());
  return {.steps = context.work_spent() - before, .bytes = bytes};
}

TEST(TraversalWorkDeathTest, DecliningAnAngleAllocatesForTheVisitedTermsAndTheirCoefficient) {
  marble::test::expectChildSuccess([] {
    for (const std::size_t width : {128, 512, 2048, 8192}) {
      const std::size_t bits = width * 32 + 1;
      const auto narrow = declinedPhase(2, bits);
      const auto wide = declinedPhase(width, bits);
      EXPECT_GT(narrow.bytes, 0U);
      EXPECT_LE(wide.bytes, 2 * narrow.bytes) << width;
      EXPECT_LE(wide.steps, 2 * (narrow.steps + 1)) << width;
    }
  });
}

} // namespace
} // namespace marble::math
