// Lowering block matrices nested one inside another (Lower.cpp: a blocks node lowers each of its parts,
// LowerBlocks.cpp) uses a stack that does not grow with the nesting: the parts are lowered on the shared frames
// (marble/math/TraversalFrame.h), never by a call per level.

#include <format>
#include <memory>
#include <string>
#include <vector>

#include <pthread.h>
#include <unistd.h>

#include "marble/math/ThreadCaches.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include "Certify/Facts.h"
#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

// X_(l+1) = E(0, 1) ⊗ X_l + E(1, 0) ⊗ I, `depth` levels over X_0 the shift on Qubits n: the weighted blocks, each
// level's first block the level below. Each level's I is I_2 ⊗ the level below's, so that each Kronecker product's
// operand is a term used twice.
std::string nestedBlocks(unsigned depth) {
  const auto shape = [](unsigned level) {
    std::string out = "[";
    for (unsigned k = 0; k < level; ++k) {
      out += "\"2\", ";
    }
    return out + "\"2^n\"]";
  };
  std::string out;
  for (unsigned l = 0; l <= depth; ++l) {
    out += std::format("!m{} = !marble.matrix<{}, {}>\n", l, shape(l), shape(l));
  }
  out += "!s = !marble.matrix<[\"2\"], [\"2\"]>\nmodule {\n  marble.program \"n >= 1\" {\n";
  out += "    %S = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == 0 and $j == 1]\">) : !s\n";
  out += "    %T = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == 1 and $j == 0]\">) : !s\n";
  out += "    %I = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == $j]\">) : !s\n";
  out += "    %x0 = marble.comp \"i\", \"j\" (#marble.scalar<\"[$j == ($i + 1) mod 2 ^ n]\">) : !m0\n";
  out += "    %b0 = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == $j]\">) : !m0\n";
  for (unsigned l = 1; l <= depth; ++l) {
    const unsigned p = l - 1;
    out += std::format("    %sx{0} = marble.kron %S, %x{1} : (!s, !m{1}) -> !m{0}\n", l, p);
    out += std::format("    %tb{0} = marble.kron %T, %b{1} : (!s, !m{1}) -> !m{0}\n", l, p);
    out += std::format("    %x{0} = marble.add %sx{0}, %tb{0} : (!m{0}, !m{0}) -> !m{0}\n", l);
    out += std::format("    %b{0} = marble.kron %I, %b{1} : (!s, !m{1}) -> !m{0}\n", l, p);
  }
  return out + std::format("    marble.return %x{0} : !m{0}\n  }}\n}}\n", depth);
}

// The deepest the stack of a thread running `work` reaches: the thread's stack is a buffer filled with a pattern, and
// the deepest byte the work changed marks what it used.
std::size_t stackUsedBy(llvm::function_ref<void()> work) {
  constexpr std::size_t kStack = std::size_t{32} << 20U; // ample for one compilation at these depths
  constexpr unsigned char kPattern = 0xA5;
  const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  std::vector<unsigned char> buffer(kStack + page, kPattern); // the stack, aligned to a page inside it
  void *start = buffer.data();
  std::size_t room = buffer.size();
  auto *stack = static_cast<unsigned char *>(std::align(page, kStack, start, room));
  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  pthread_attr_setstack(&attributes, stack, kStack);
  pthread_t thread;
  const int created = pthread_create(
      &thread, &attributes,
      [](void *run) -> void * {
        (*static_cast<llvm::function_ref<void()> *>(run))();
        math::release_number_caches_of_this_thread(); // per thread, freed only by the thread that made them
        return nullptr;
      },
      &work);
  pthread_attr_destroy(&attributes);
  EXPECT_EQ(created, 0);
  if (created == 0) {
    pthread_join(thread, nullptr);
  }
  std::size_t untouched = 0; // the stack grows down, from the buffer's end
  while (untouched < kStack && stack[untouched] == kPattern) {
    ++untouched;
  }
  return kStack - untouched;
}

class LowerNestingTest : public CompileFixture {};

// Each depth compiled and lowered at n = 2, its headline the blocks nested `depth` deep, on a stack of its own. Over
// the upper half of the ladder the stack grows by less than 64 bytes a level: a call per level holds at least its
// return address, its frame pointer and the registers it saves, while a sort whose depth follows the logarithm of the
// program's size adds a frame per doubling, not one per level.
TEST_F(LowerNestingTest, TheStackDoesNotGrowWithTheBlocksNesting) {
  std::vector<std::pair<unsigned, std::size_t>> used;
  for (const unsigned depth : {8U, 16U, 32U}) {
    Request request;
    request.targets.push_back({{"n", "2"}});
    std::string headline;
    bool written = false;
    const std::size_t stack = stackUsedBy([&] {
      const mlir::FailureOr<std::unique_ptr<Compiled>> compiled = compile(nestedBlocks(depth), request);
      if (mlir::succeeded(compiled) && !(*compiled)->report().frontier.empty()) {
        headline = (*compiled)->report().frontier.front().realization;
        written = !(*compiled)->circuits().empty() && (*compiled)->circuits().front() != nullptr;
      }
    });
    ASSERT_TRUE(written) << depth << " levels: " << diagnostics_;
    std::size_t nested = 0;
    for (std::size_t at = headline.find("blocks⟨"); at != std::string::npos; at = headline.find("blocks⟨", at + 1)) {
      ++nested;
    }
    EXPECT_EQ(nested, depth) << headline.substr(0, 400);
    RecordProperty(std::format("stack bytes at {} levels", depth), std::to_string(stack));
    used.emplace_back(depth, stack);
  }
  const auto [lower, lowerStack] = used[used.size() - 2];
  const auto [upper, upperStack] = used.back();
  EXPECT_LT(upperStack, lowerStack + std::size_t{64} * (upper - lower))
      << "the stack at " << lower << " levels: " << lowerStack << " bytes, at " << upper << ": " << upperStack;
}

// A bound's derivation (Certify/Facts.h) nests as deep as the program: "⊗ of (⊗ of (…))", a piece a level, each
// holding the next. Its nest is written and freed on a stack that does not grow with it: twice the levels, less than
// 16 bytes a level more, the least a call a level takes (its return address and its frame pointer). The destructors
// the compiler writes freed a nest by a call per level, which no check of the source sees: no function is written.
TEST(DerivationNestingTest, ANestIsWrittenAndFreedOnAStackThatDoesNotGrowWithIt) {
  std::vector<std::pair<unsigned, std::size_t>> used;
  for (const unsigned levels : {20000U, 40000U}) {
    std::size_t written = 0;
    const std::size_t stack = stackUsedBy([&] {
      certify::Derivation nest("σ₁ of a map");
      for (unsigned k = 0; k < levels; ++k) {
        // two parts a level, the second shared with the level below it
        nest = certify::Derivation::around("⊗ of (", {nest, certify::Derivation("σ₁ of a map")}, " · ", ")");
      }
      const certify::Derivation shared = nest; // a second owner: the nest ends with the last one
      written = nest.text().size();
    });
    EXPECT_GT(written, std::size_t{levels}) << levels << " levels";
    used.emplace_back(levels, stack);
  }
  const auto [lower, lowerStack] = used.front();
  const auto [upper, upperStack] = used.back();
  EXPECT_LT(upperStack, lowerStack + std::size_t{16} * (upper - lower))
      << "the stack at " << lower << " levels: " << lowerStack << " bytes, at " << upper << ": " << upperStack;
}

} // namespace
} // namespace marble::compile::testing
