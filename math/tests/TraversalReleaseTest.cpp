// The children of a node released without a native call per level (TraversalRelease.h): a chain of any depth goes in
// one loop, and a child shared by several parents goes with the last of them, once.

#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "IsolatedTest.h"

#include "marble/math/TraversalRelease.h"

namespace marble {
namespace {

// A node of a graph of shared nodes, as a realization is: it releases its parts iteratively and counts its own release.
struct Node {
  explicit Node(int &released) : released(released) {}
  Node(const Node &) = delete;
  Node &operator=(const Node &) = delete;
  Node(Node &&) = delete;
  Node &operator=(Node &&) = delete;
  ~Node() {
    releaseChildrenIteratively(parts);
    ++released;
  }

  std::vector<std::shared_ptr<const Node>> parts;
  int &released;
};

TEST(TraversalReleaseDeathTest, AChainNestedAMillionDeepIsReleasedInOneLoop) {
  test::expectChildSuccess([] {
    constexpr int kDepth = 1'000'000;
    int released = 0;
    {
      const auto top = std::make_shared<Node>(released);
      Node *at = top.get();
      for (int i = 0; i < kDepth; ++i) {
        auto next = std::make_shared<Node>(released);
        Node *below = next.get();
        at->parts.push_back(std::move(next));
        at = below;
      }
    }
    EXPECT_EQ(released, kDepth + 1);
  });
}

TEST(TraversalRelease, ASharedChildGoesWithItsLastOwnerOnce) {
  int released = 0;
  auto shared = std::make_shared<Node>(released);
  auto first = std::make_shared<Node>(released);
  auto second = std::make_shared<Node>(released);
  first->parts.push_back(shared);
  second->parts.push_back(shared);
  shared->parts.push_back(std::make_shared<Node>(released)); // the shared child's own part
  shared.reset();
  first.reset();
  EXPECT_EQ(released, 1); // the first parent alone: the shared child is still the second's
  second.reset();
  EXPECT_EQ(released, 4); // the second, the shared child and its part
}

TEST(TraversalReleaseDeathTest, AWideTreeOfChainsIsReleasedWhole) {
  test::expectChildSuccess([] {
    constexpr int kWidth = 100;
    constexpr int kDepth = 10'000;
    int released = 0;
    {
      const auto root = std::make_shared<Node>(released);
      for (int w = 0; w < kWidth; ++w) {
        auto path = std::make_shared<Node>(released);
        Node *at = path.get();
        for (int i = 0; i < kDepth; ++i) {
          auto next = std::make_shared<Node>(released);
          Node *below = next.get();
          at->parts.push_back(std::move(next));
          at = below;
        }
        root->parts.push_back(std::move(path));
      }
    }
    EXPECT_EQ(released, 1 + kWidth * (kDepth + 1));
  });
}

} // namespace
} // namespace marble
