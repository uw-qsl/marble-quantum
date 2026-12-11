// The realization's text uses the tree within the text budget when it is no larger than the graph. Otherwise a
// shared part has one definition #k=(…) and a reference #k at each later use.

#include <gtest/gtest.h>

#include "Compile/Frontier.h"

namespace marble::compile::testing {
namespace {

using select::Op;
using select::Realization;
using select::RealizationRef;

RealizationRef node(Op op, std::vector<RealizationRef> parts) {
  auto out = std::make_shared<Realization>(select::ExactCount{});
  out->op = op;
  out->parts = std::move(parts);
  return out;
}

TEST(Describe, SharedPartsAreLabelledWhenTheTreeOutgrowsTheGraphOrTheBudget) {
  const auto leaf = std::make_shared<Realization>(select::ExactCount{});
  leaf->leaf = std::make_unique<const construct::Leaf>(construct::Leaf{
      .construction = construct::catalogue().front(), .detail = "x", .countClaim = select::ExactCount{}});
  const std::string c = std::string(leaf->leaf->construction->name()) + "⟨x⟩";
  const RealizationRef sum = node(Op::add, {leaf, leaf});
  const RealizationRef square = node(Op::matmul, {sum, sum});
  const RealizationRef top = node(Op::add, {square, square}); // 15 nodes as a tree, 4 shared
  const auto text = [](const Realization &realization, std::uint64_t budget) {
    math::Context ctx(math::Domain(), math::Budget{.text_size = budget});
    math::Formulas formulas;
    math::ExactExprs x(ctx, formulas);
    return describe(realization, x);
  };
  const std::string pair = "(" + c + " + " + c + ")";
  EXPECT_EQ(text(*square, 7), "(" + pair + " @ " + pair + ")");
  EXPECT_EQ(text(*square, 6), "(#1=" + pair + " @ #1)");
  const std::string shared = "(#1=(#2=" + pair + " @ #2) + #1)"; // a leaf is never labelled
  EXPECT_EQ(text(*top, 15), shared);
  EXPECT_EQ(text(*top, 14), shared);
}

} // namespace
} // namespace marble::compile::testing
