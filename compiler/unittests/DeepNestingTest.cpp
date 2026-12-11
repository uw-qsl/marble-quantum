// What deep nesting needs around MLIR's own code (Support/DeepNesting.h): the text's nesting found in one pass, the
// stack sized from it, a thread given that stack or the system's refusal as a located message, and nested operations
// freed without recursion.

#include <atomic>
#include <cstdint>
#include <format>
#include <limits>
#include <string>

#include <pthread.h>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Support/DeepNesting.h"

namespace marble {
namespace {

TEST(DeepNesting, TheNestingIsTheDeepestBracketOutsideStringsAndComments) {
  EXPECT_EQ(nestingOf("").depth, 0U);
  const TextNesting nested = nestingOf("a {b [c] {d}}");
  EXPECT_EQ(nested.depth, 2U);
  EXPECT_EQ(nested.deepestOffset, 5U);                 // the `[`, the first bracket at depth 2
  EXPECT_EQ(nestingOf(R"(x = "{{{[[[" y)").depth, 0U); // a string's brackets are text
  EXPECT_EQ(nestingOf(R"("\"{{" {)").depth, 1U);       // an escaped quote does not end the string
  EXPECT_EQ(nestingOf("// {{{\n{").depth, 1U);         // a comment runs to the end of its line
  EXPECT_EQ(nestingOf("(a) -> (b)").depth, 1U);        // the arrow closes nothing
  EXPECT_EQ(nestingOf("<(d0 >= 0) {").depth, 2U);      // nor does a comparison
  EXPECT_EQ(nestingOf("tuple<tuple<i1>>").depth, 2U);
  EXPECT_EQ(nestingOf("}}}] {").depth, 1U); // a closing bracket with nothing open is passed over
  EXPECT_EQ(nestingOf("{{{").depth, 3U);    // a text that does not parse has a nesting too
}

TEST(DeepNesting, TheStackGrowsWithTheDepthAndSaturates) {
  EXPECT_GE(stackForNesting(0), std::uint64_t{8} << 20U); // the stack every compilation had
  EXPECT_LT(stackForNesting(10), stackForNesting(11));
  EXPECT_EQ(stackForNesting(2'000'000) - stackForNesting(1'000'000),
            stackForNesting(1'000'000) - stackForNesting(0)); // the same room each level
  EXPECT_EQ(stackForNesting(std::numeric_limits<std::uint64_t>::max()), std::numeric_limits<std::uint64_t>::max());
}

// The stack of the calling thread, as the system reports it.
std::size_t thisThreadsStack() {
#ifdef __APPLE__
  return pthread_get_stacksize_np(pthread_self());
#else
  pthread_attr_t attributes;
  std::size_t size = 0;
  if (pthread_getattr_np(pthread_self(), &attributes) == 0) {
    pthread_attr_getstacksize(&attributes, &size);
    pthread_attr_destroy(&attributes);
  }
  return size;
#endif
}

TEST(DeepNesting, TheWorkRunsOnAThreadWithTheStackAsked) {
  constexpr std::uint64_t kAsked = std::uint64_t{64} << 20U;
  std::size_t given = 0;
  bool ran = false;
  const std::expected<void, std::string> done = runOnThreadWithStack(kAsked, [&] {
    given = thisThreadsStack();
    ran = true;
  });
  ASSERT_TRUE(done.has_value()) << done.error();
  EXPECT_TRUE(ran);
  EXPECT_GE(given, kAsked);
}

// A stack past what any system gives (2^62 bytes), and one past the sizes a thread can be asked for: the system's
// reason, the work not run, the process alive.
TEST(DeepNesting, AStackTheSystemRefusesIsAMessageAndTheWorkDoesNotRun) {
  for (const std::uint64_t bytes : {std::uint64_t{1} << 62U, std::numeric_limits<std::uint64_t>::max()}) {
    bool ran = false;
    const std::expected<void, std::string> done = runOnThreadWithStack(bytes, [&] { ran = true; });
    ASSERT_FALSE(done.has_value()) << bytes;
    EXPECT_FALSE(done.error().empty());
    EXPECT_FALSE(ran);
  }
}

// The refusal is rendered as MLIR renders an error, at the deepest point of the text, with the depth, the stack and the
// system's reason, and ends with the kind and the amounts of a refusal out of a resource.
TEST(DeepNesting, TheRefusalIsLocatedAtTheDeepestPoint) {
  const std::string text = "module {\n  x = [[[1]]]\n}\n";
  const TextNesting nesting = nestingOf(text);
  ASSERT_EQ(nesting.depth, 4U);
  const std::string refusal = stackRefusal(text, "<marble>", nesting, 12345, "Cannot allocate memory");
  EXPECT_TRUE(refusal.starts_with("<marble>:2:9: error: the program nests 4 levels deep here;")) << refusal;
  EXPECT_NE(refusal.find("a stack of 12345 bytes"), std::string::npos) << refusal;
  EXPECT_NE(refusal.find("(Cannot allocate memory)"), std::string::npos) << refusal;
  EXPECT_NE(refusal.find("[out of a resource: stack: used 12345, allowed 0]"), std::string::npos) << refusal;
}

// Sums nested inside sums, freed: every nested operation erased, the innermost first, and the module left with its one
// emptied block.
TEST(DeepNesting, NestedOperationsAreErasedInnermostFirst) {
  mlir::DialectRegistry registry;
  registerMarbleDialect(registry);
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadDialect<MarbleDialect>();
  constexpr unsigned kDepth = 200;
  std::string text = "!m = !marble.matrix<[\"N\"], [\"N\"]>\nmarble.program \"N >= 2\" {\n";
  for (unsigned k = 0; k < kDepth; ++k) {
    text += std::format("%{} = marble.sum \"s{}\" : !marble.shape<[\"2\"]> {{\n", k + 1, k);
  }
  text += std::format("%{} = marble.comp \"i\", \"j\" (#marble.scalar<\"$i\">) : !m\n", kDepth + 1);
  for (unsigned k = kDepth; k >= 1; --k) {
    text += std::format("marble.yield %{} : !m\n}} : !m\n", k + 1);
  }
  text += "marble.return %1 : !m\n}\n";
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  ASSERT_TRUE(module);
  std::size_t operations = 0;
  module->walk([&](mlir::Operation *) { ++operations; });
  EXPECT_EQ(operations, (2 * kDepth) + 4); // the module, the program, the sums and yields, the comprehension, return
  eraseNestedOperations(module->getOperation());
  EXPECT_TRUE(module->getBody()->empty());
}

} // namespace
} // namespace marble
