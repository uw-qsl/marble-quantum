// A listed state's angles (Construct/FixedVectorAngleCache.h): a table of any length is a state on the qubits that
// hold its codes, with amplitude 0 at the codes past its end.

#include <gtest/gtest.h>

#include <bit>

#include "Construct/FixedVectorAngleCache.h"
#include "Entry/Compilation.h"
#include "Normalize/Queries.h"
#include "Normalize/Transfer.h"

namespace marble::construct {
namespace {

constexpr std::string_view kProgram = R"mlir(module {
  marble.program "" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["8"], ["8"]>
    marble.return %id : !marble.matrix<["8"], ["8"]>
  }
})mlir";

TEST(FixedVectorAnglesTest, ATableOfAnyLengthIsAStateOnTheQubitsOfItsCodes) {
  compiler::detail::Compilation compilation{math::Budget{}};
  auto read = compilation.read(kProgram);
  ASSERT_TRUE(read.has_value()) << read.error();
  ProgramOp program = *read;
  normalize::Terms terms(program.getLoc());
  const mlir::Value matrix = mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue();
  const std::optional<normalize::TermId> imported = normalize::importTerm(terms, matrix);
  ASSERT_TRUE(imported.has_value());
  std::optional<normalize::Queries> queries = normalize::Queries::of(program, terms, true);
  ASSERT_TRUE(queries.has_value());
  math::ExactExprs x(queries->context(), queries->formulas());
  FixedVectorAngleCache cache;
  for (std::size_t length = 1; length <= 9; ++length) {
    std::vector<math::XId> values;
    values.reserve(length);
    for (std::size_t code = 0; code < length; ++code)
      values.push_back(x.sqrt(x.number(math::Rational(static_cast<std::int64_t>(code + 1)))));
    const auto prepared = cache.prepare(x, values);
    ASSERT_TRUE(prepared.has_value()) << length << ": " << prepared.error();
    const auto width = static_cast<std::size_t>(std::bit_width(length - 1));
    EXPECT_EQ((*prepared)->angles.levels.size(), width) << length;
    // the same angles as the table written out with its zeros
    std::vector<math::XId> padded = values;
    padded.resize(std::size_t{1} << width, x.number(math::Rational(0)));
    const auto whole = circuit::tableStateAngles(x, static_cast<unsigned>(width), padded);
    ASSERT_TRUE(whole.has_value());
    EXPECT_EQ((*prepared)->angles.levels, whole->levels) << length;
    EXPECT_TRUE(cache.hasPreparationFor(std::uint64_t{1} << width)) << length;
  }
}

// Halves whose squared norms are in a rational proportion have an angle that is read by its form, whatever the
// amplitudes are made of: four amplitudes each the root of one nested radical times a number (the Schur weights of
// blocks that share a subnormalization) split evenly at the top, so the top angle is a quarter turn, classified in
// the work of a few operations; so is a 1 to 3 split. The generator: radicals of depth 1 to 3 with long coefficients,
// times the pairs of numbers below.
TEST(FixedVectorAnglesTest, HalvesInARationalProportionHaveAnAngleReadByItsForm) {
  compiler::detail::Compilation compilation{math::Budget{}};
  auto read = compilation.read(kProgram);
  ASSERT_TRUE(read.has_value()) << read.error();
  ProgramOp program = *read;
  normalize::Terms terms(program.getLoc());
  std::optional<normalize::Queries> queries = normalize::Queries::of(program, terms, true);
  ASSERT_TRUE(queries.has_value());
  math::ExactExprs x(queries->context(), queries->formulas());
  const auto number = [&](std::int64_t v) { return x.number(math::Rational(v)); };
  const math::XId inner = x.sqrt(number(89));
  const math::XId middle = x.sqrt(x.add(number(171), x.mul(number(15), inner)));
  const std::vector<math::XId> radicals{
      x.add(number(906433532359344659), x.mul(number(151072255393224109), inner)),
      x.add(number(906433532359344659), x.mul(number(151072255393224109), middle)),
      x.add(number(7), x.mul(number(3), x.sqrt(x.add(number(5), middle)))),
  };
  for (const math::XId radical : radicals) {
    for (const auto &[lower, upper] : {std::pair{1, 1}, std::pair{1, 3}, std::pair{2, 2}}) {
      // two codes of weight `lower` then two of weight `upper`, each times the radical
      std::vector<math::XId> values;
      for (const int weight : {lower, lower, upper, upper})
        values.push_back(x.sqrt(x.mul(number(weight), radical)));
      x.context().settle_work();
      const std::uint64_t before = x.context().work_spent();
      const auto angles = circuit::tableStateAngles(x, 2, values);
      ASSERT_TRUE(angles.has_value()) << angles.error();
      const math::RotationClass top = x.rotation(angles->levels.front().front());
      EXPECT_TRUE(top.decided) << x.text(angles->levels.front().front());
      // cos^2 of half the angle is lower / (lower + upper): a half is a quarter turn, a quarter a sixth of a turn
      const math::XId expected = x.mul(
          number(2),
          x.acos(x.sqrt(x.number(*math::Rational::fraction(math::Integer(lower), math::Integer(lower + upper))))));
      EXPECT_EQ(x.equals(angles->levels.front().front(), expected), math::Truth::yes);
      // the pairs below it too: two equal amplitudes are a quarter turn
      for (const math::XId pair : angles->levels.back()) {
        EXPECT_TRUE(x.rotation(pair).decided) << x.text(pair);
        EXPECT_EQ(x.equals(pair, x.mul(number(2), x.acos(x.sqrt(x.number(*math::Rational::fraction(
                                                      math::Integer(1), math::Integer(2))))))),
                  math::Truth::yes);
      }
      EXPECT_LE(x.context().work_spent() - before, 64U) << x.text(radical);
    }
  }
}

} // namespace
} // namespace marble::construct
