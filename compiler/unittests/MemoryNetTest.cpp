// The memory net's rules (lib/Support/MemoryNet.h) on its one measure, the memory in use (what the process holds less
// the freed blocks it holds where the system says so): the stop at 90% of the allowance; the end of the process for a
// compilation that has not answered, at the whole allowance, or, where the stop was asked past the whole, at the net's
// margin past that; and the freed blocks read only at the limit, a logarithmic number of times however long a
// compilation runs on there.

#include <bit>
#include <cstdint>

#include <gtest/gtest.h>

#include "Support/MemoryNet.h"

namespace marble {
namespace {

using Rule = MemoryNet::Rule;

constexpr std::uint64_t kMayUse = 1000;
constexpr std::uint64_t kNet = 900; // 90% of kMayUse

// The freed blocks the process holds, `freed` bytes, counting how often they are read.
struct FreedBlocks {
  std::uint64_t freed = 0;
  std::uint64_t reads = 0;
  std::uint64_t operator()() {
    ++reads;
    return freed;
  }
};

TEST(MemoryNet, BelowTheNetNothingIsAskedAndTheFreedBlocksAreNotRead) {
  MemoryNet net(kMayUse);
  FreedBlocks blocks;
  for (std::uint64_t holds = 0; holds < kNet; holds += 7) {
    EXPECT_EQ(net.rule(holds, blocks, false), Rule::none);
  }
  EXPECT_EQ(blocks.reads, 0U);
  EXPECT_FALSE(net.asked());
}

TEST(MemoryNet, TheMemoryInUseIsWhatTheProcessHoldsLessTheFreedBlocks) {
  // The host's data counts: 950 held, no freed block, is 950 in use, and the stop is asked once.
  MemoryNet hostData(kMayUse);
  FreedBlocks none;
  EXPECT_EQ(hostData.rule(950, none, false), Rule::stop);
  EXPECT_EQ(hostData.inUse(), 950U);
  EXPECT_TRUE(hostData.asked());
  // Freed blocks do not: 950 held, 100 of them freed, is 850 in use.
  MemoryNet freed(kMayUse);
  FreedBlocks hundred{.freed = 100};
  EXPECT_EQ(freed.rule(950, hundred, false), Rule::none);
  EXPECT_EQ(freed.inUse(), 850U);
  // Exactly at the net is reached; freed blocks past what is held leave nothing in use.
  MemoryNet atNet(kMayUse);
  FreedBlocks fifty{.freed = 50};
  EXPECT_EQ(atNet.rule(950, fifty, false), Rule::stop);
  MemoryNet allFreed(kMayUse);
  FreedBlocks more{.freed = 5000};
  EXPECT_EQ(allFreed.rule(950, more, false), Rule::none);
  EXPECT_EQ(allFreed.inUse(), 0U);
}

TEST(MemoryNet, PastTheWholeAllowanceFreedBlocksAreStillNotInUse) {
  // 1100 held, 600 of them freed blocks (a large block an earlier compilation freed, which the allocator keeps): 500
  // in use, nothing asked; the same 1100 all in use asks the stop.
  MemoryNet freed(kMayUse);
  FreedBlocks kept{.freed = 600};
  EXPECT_EQ(freed.rule(1100, kept, false), Rule::none);
  MemoryNet inUse(kMayUse);
  FreedBlocks none;
  EXPECT_EQ(inUse.rule(1100, none, false), Rule::stop);
}

TEST(MemoryNet, ACompilationAskedBelowTheWholeEndsTheProcessAtTheWholeUnlessItAnswers) {
  MemoryNet net(kMayUse);
  FreedBlocks none;
  EXPECT_EQ(net.rule(920, none, false), Rule::stop);
  EXPECT_EQ(net.rule(990, none, false), Rule::none); // asked, not yet at the whole
  EXPECT_EQ(net.rule(1000, none, false), Rule::end);
  MemoryNet answered(kMayUse);
  EXPECT_EQ(answered.rule(920, none, false), Rule::stop);
  EXPECT_EQ(answered.rule(5000, none, true), Rule::none); // answered: returning, however much it holds
}

TEST(MemoryNet, TheEndReadsTheSameMeasureAsTheStop) {
  // Asked at 920 in use; then 1100 held, 200 of them freed blocks: 900 in use, below the whole, so the process lives.
  MemoryNet net(kMayUse);
  FreedBlocks blocks;
  EXPECT_EQ(net.rule(920, blocks, false), Rule::stop);
  blocks.freed = 200;
  EXPECT_EQ(net.rule(1100, blocks, false), Rule::none);
  EXPECT_EQ(net.inUse(), 900U);
  blocks.freed = 0;
  EXPECT_EQ(net.rule(1100, blocks, false), Rule::end); // the freed blocks reused: 1100 in use
}

TEST(MemoryNet, ACompilationAskedPastTheWholeEndsTheProcessOnlyAtTheMarginPastIt) {
  // The host already holds 1300 in use when the stop is asked (the machine's memory with swap): the process is not
  // ended for that, nor until the compilation, not answering, adds the net's margin (100) to it.
  MemoryNet net(kMayUse);
  FreedBlocks none;
  EXPECT_EQ(net.rule(1300, none, false), Rule::stop);
  for (std::uint64_t holds = 1300; holds < 1400; holds += 10) {
    EXPECT_EQ(net.rule(holds, none, false), Rule::none) << holds;
  }
  EXPECT_EQ(net.rule(1400, none, false), Rule::end);
}

TEST(MemoryNet, FreedBlocksReusedAreSeenAtTheNextTimedReading) {
  // 950 held while the compilation reuses 100 of freed blocks: at reading 10 at the net 49 are left (901 in use); the
  // blocks are read at readings 1, 2, 4, 8, 16, so the stop is asked at reading 16, no later than twice the reading at
  // which the net was crossed.
  MemoryNet net(kMayUse);
  FreedBlocks blocks{.freed = 100};
  std::uint64_t askedAt = 0;
  for (std::uint64_t reading = 1; reading <= 64 && askedAt == 0; ++reading) {
    blocks.freed = reading < 10 ? 100 : 49;
    if (net.rule(950, blocks, false) == Rule::stop) {
      askedAt = reading;
    }
  }
  EXPECT_EQ(askedAt, 16U);
  EXPECT_EQ(blocks.reads, 5U);
}

TEST(MemoryNet, MemoryHeldThatGrowsReadsTheFreedBlocksAtOnce) {
  // Between the timed readings (1, 2, 4, 8), memory held that has gone half the way left to the whole allowance since
  // the last read reads the freed blocks at once: at reading 4, 930 held, half the way left is 965, and at reading 6,
  // 966 held with the freed blocks gone, so the stop is asked there.
  MemoryNet net(kMayUse);
  FreedBlocks blocks{.freed = 100};
  EXPECT_EQ(net.rule(920, blocks, false), Rule::none); // reading 1: read
  EXPECT_EQ(net.rule(925, blocks, false), Rule::none); // reading 2: read
  EXPECT_EQ(net.rule(930, blocks, false), Rule::none); // reading 3: not read
  EXPECT_EQ(net.rule(930, blocks, false), Rule::none); // reading 4: read
  EXPECT_EQ(net.rule(940, blocks, false), Rule::none); // reading 5: not read
  EXPECT_EQ(blocks.reads, 3U);
  blocks.freed = 0;
  EXPECT_EQ(net.rule(966, blocks, false), Rule::stop); // reading 6: read, 966 in use
  EXPECT_EQ(blocks.reads, 4U);
}

TEST(MemoryNet, AStaySteadyAtTheNetReadsTheFreedBlocksLogarithmicallyOften) {
  constexpr std::uint64_t kReadings = 1'000'000;
  MemoryNet net(kMayUse);
  FreedBlocks blocks{.freed = 500};
  for (std::uint64_t reading = 0; reading < kReadings; ++reading) {
    ASSERT_EQ(net.rule(950, blocks, false), Rule::none);
  }
  EXPECT_LE(blocks.reads, std::bit_width(kReadings)); // readings 1, 2, 4, ...: log2 + 1
}

TEST(MemoryNet, MemoryHeldClimbingToTheWholeReadsTheFreedBlocksLogarithmicallyOften) {
  // The memory held climbs one byte a reading from the net to just below the whole allowance of 2^40 bytes, and the
  // freed blocks keep the memory in use below the net: a read each time half the way left is covered, and the timed
  // ones.
  constexpr std::uint64_t kLarge = std::uint64_t{1} << 40U;
  constexpr std::uint64_t kReadings = 1'000'000;
  MemoryNet net(kLarge);
  FreedBlocks blocks{.freed = kLarge};
  const std::uint64_t start = kLarge - kReadings;
  for (std::uint64_t holds = start; holds < kLarge; ++holds) {
    ASSERT_EQ(net.rule(holds, blocks, false), Rule::none);
  }
  EXPECT_LE(blocks.reads, std::bit_width(kReadings) + std::bit_width(kLarge - start));
}

TEST(MemoryNet, MemoryHeldPastTheWholeReadsTheFreedBlocksAtEachMarginOfGrowth) {
  // Past the whole allowance the freed blocks are read again each time the memory held has grown by the net's margin
  // (100 of 1000) since the last read, and at the timed readings: from 1000 to 2000 a byte a reading, ten reads and the
  // timed ones.
  MemoryNet net(kMayUse);
  FreedBlocks blocks{.freed = 1'000'000};
  for (std::uint64_t holds = kMayUse; holds < 2 * kMayUse; ++holds) {
    ASSERT_EQ(net.rule(holds, blocks, false), Rule::none);
  }
  EXPECT_LE(blocks.reads, (kMayUse / (kMayUse - kNet)) + std::bit_width(kMayUse));
}

} // namespace
} // namespace marble
