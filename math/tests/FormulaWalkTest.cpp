// A question asked of a formula's subformulas on an explicit stack (FormulaWalk.h): found at any depth, the arguments
// read left to right, a node's arguments left unread where it says so.

#include <expected>
#include <string>
#include <vector>

#include "FormulaFixture.h"
#include "marble/math/FormulaWalk.h"

namespace marble::math::testing {
namespace {

class FormulaWalkTest : public FormulaFixture {};

TEST_F(FormulaWalkTest, AVariableIsFoundAtTheDeepestNestingAFormulaHolds) {
  ExprId e = read("$x");
  int depth = 0;
  for (; depth < 1'000'000; ++depth) { // as deep as the arena lets a formula nest (found here, not stated)
    const std::expected<ExprId, Error> deeper = formula(formulas, Formula{.op = FormulaOp::neg, .args = {e}});
    if (!deeper.has_value()) {
      break;
    }
    e = *deeper;
  }
  EXPECT_GT(depth, 100);
  const auto variableNamed = [&](const std::string &name) {
    return anySubformula(formulas, e, [&](const Formula &f) {
      return f.op == FormulaOp::variable && f.name == name ? AtSubformula::found : AtSubformula::readArguments;
    });
  };
  EXPECT_TRUE(variableNamed("x"));
  EXPECT_FALSE(variableNamed("y"));
}

TEST_F(FormulaWalkTest, ArgumentsAreReadLeftToRightAndAFindEndsTheWalk) {
  const ExprId e = read("($x + $y) * ($z - $t)");
  std::vector<std::string> names;
  const bool found = anySubformula(formulas, e, [&](const Formula &f) {
    if (f.op != FormulaOp::variable) {
      return AtSubformula::readArguments;
    }
    names.push_back(f.name);
    return f.name == "z" ? AtSubformula::found : AtSubformula::notHere;
  });
  EXPECT_TRUE(found);
  EXPECT_EQ(names, (std::vector<std::string>{"x", "y", "z"})); // t is never read
}

TEST_F(FormulaWalkTest, ANodeThatSaysNotHereKeepsItsArgumentsUnread) {
  const ExprId e = read("($x + $y) * $z");
  std::vector<std::string> names;
  EXPECT_FALSE(anySubformula(formulas, e, [&](const Formula &f) {
    if (f.op == FormulaOp::add) {
      return AtSubformula::notHere;
    }
    if (f.op == FormulaOp::variable) {
      names.push_back(f.name);
    }
    return AtSubformula::readArguments;
  }));
  EXPECT_EQ(names, std::vector<std::string>{"z"});
}

} // namespace
} // namespace marble::math::testing
