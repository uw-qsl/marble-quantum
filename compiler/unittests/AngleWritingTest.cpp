#include <cmath>

#include <gtest/gtest.h>

#include "llvm/Support/JSON.h"

#include "../lib/Circuit/QasmAngle.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/compiler/Entry.h"

namespace marble::circuit {
namespace {

TEST(AngleWriting, OppositeCoefficientsOfEqualArctangentsCancel) {
  math::Context context;
  math::Formulas formulas;
  math::ExactExprs x(context, formulas);
  const auto number = [&](std::int64_t value) { return x.number(math::Rational(value)); };
  const math::XId denominator = x.add(number(2), x.sqrt(number(5)));
  const math::XId angle = x.atan(x.quotient(number(1), denominator));
  for (const std::int64_t scale : {2, 3, 7}) {
    const math::XId equal = x.atan(x.quotient(number(scale), x.mul(number(scale), denominator)));
    const math::XId difference = x.sub(angle, equal);
    const math::XId sum = x.butterfly(x.butterfly(angle, x.pi(), false), x.butterfly(equal, x.pi(), false), true);
    const math::XId oppositeOrder =
        x.butterfly(x.butterfly(angle, x.pi(), false), x.butterfly(x.pi(), equal, false), true);
    for (const math::XId zero : {difference, sum, oppositeOrder}) {
      for (const bool rotation : {false, true}) {
        const auto written = writeAngle(x, zero, rotation);
        EXPECT_TRUE(written.has_value()) << written.error();
        if (written) {
          EXPECT_EQ(written->text, "0.0");
          EXPECT_FALSE(written->negative);
        }
      }
      // The offset is below the enclosures' resolution at arctan's scale and still representable in a double.
      constexpr int exponent = 1060;
      const auto tiny = math::Rational::fraction(math::Integer(1), math::power2(exponent));
      ASSERT_TRUE(tiny.has_value());
      for (const bool negative : {false, true}) {
        const auto signedAngle = writeAngle(x, x.butterfly(zero, x.number(*tiny), negative), true);
        EXPECT_TRUE(signedAngle.has_value()) << signedAngle.error();
        if (signedAngle) {
          EXPECT_EQ(signedAngle->negative, negative);
          EXPECT_EQ(signedAngle->nearest, std::ldexp(1.0, -exponent));
        }
      }
    }
  }
}

TEST(AngleWriting, HalfArctangentsWithRationalSlopesSumToAPiMultiple) {
  math::Context context;
  math::Formulas formulas;
  math::ExactExprs x(context, formulas);
  const auto number = [&](std::int64_t value) { return x.number(math::Rational(value)); };
  const auto halfAngle = [&](std::int64_t rise, std::int64_t run) {
    return x.atan(x.quotient(number(rise), x.add(number(run), x.sqrt(number(run * run + rise * rise)))));
  };
  // atan(p/q) + atan((q−p)/(q+p)) = π/4 for 0 < p < q. Each term here is half that angle.
  const math::XId scale = x.quotient(number(3), number(4));
  for (const std::int64_t run : {2, 4, 8}) {
    const math::XId piOverEight = x.butterfly(halfAngle(1, run), halfAngle(run - 1, run + 1), false);
    const math::XId difference =
        x.butterfly(x.mul(scale, piOverEight), x.mul(scale, x.quotient(x.pi(), number(8))), true);
    for (const bool rotation : {false, true}) {
      const auto written = writeAngle(x, difference, rotation);
      EXPECT_TRUE(written.has_value()) << written.error();
      if (written) {
        EXPECT_EQ(written->text, "0.0");
      }
    }
  }
}

TEST(AngleWriting, EqualAnglesAgreeAwayFromZero) {
  math::Context context;
  math::Formulas formulas;
  math::ExactExprs x(context, formulas);
  const auto number = [&](std::int64_t value) { return x.number(math::Rational(value)); };
  const auto pi = [&](std::int64_t p, std::int64_t q) { return x.mul(x.quotient(number(p), number(q)), x.pi()); };
  const auto tiny = x.number(*math::Rational::fraction(math::Integer(1), math::power2(1060)));
  const auto denominator = x.add(number(2), x.sqrt(number(5)));
  const auto plain = x.atan(x.quotient(number(1), denominator));
  for (const std::int64_t scale : {-3, 3}) {
    SCOPED_TRACE(scale);
    const auto equal = x.atan(x.quotient(number(scale), x.mul(number(scale), denominator)));
    const auto zero = x.butterfly(plain, equal, true);
    EXPECT_EQ(x.rational(x.tcount(zero)), math::Rational(0));
    EXPECT_EQ(x.rational(x.rcount(zero)), math::Rational(0));
    for (const bool rotation : {false, true}) {
      for (const auto angle :
           {pi(1, 4), pi(4, 1), x.butterfly(pi(2, 1), tiny, false), x.butterfly(pi(2, 1), tiny, true)}) {
        SCOPED_TRACE(x.text(angle));
        const auto withZero = x.butterfly(angle, x.mul(x.number(math::Rational(math::power2(50))), zero), false);
        const auto literal = writeAngle(x, angle, rotation);
        const auto equivalent = writeAngle(x, withZero, rotation);
        EXPECT_TRUE(literal.has_value()) << literal.error();
        EXPECT_TRUE(equivalent.has_value()) << equivalent.error();
        if (literal && equivalent) {
          EXPECT_EQ(equivalent->text, literal->text);
          EXPECT_EQ(equivalent->negative, literal->negative);
          EXPECT_EQ(equivalent->fullTurn, literal->fullTurn);
        }
        EXPECT_EQ(x.rotation(withZero).rotation, x.rotation(angle).rotation);
        EXPECT_TRUE(x.rotation(withZero).decided);
      }
    }
  }
}

TEST(AngleWriting, RationalSlopesKeepTheirQuadrantsAndNearbyResiduals) {
  math::Context context;
  math::Formulas formulas;
  math::ExactExprs x(context, formulas);
  const auto ratio = [&](std::int64_t p, std::int64_t q) {
    return x.number(*math::Rational::fraction(math::Integer(p), math::Integer(q)));
  };
  const auto halfAngle = [&](std::int64_t rise, std::int64_t run, std::int64_t radicalSign) {
    return x.atan(x.quotient(ratio(rise, 1), x.add(ratio(run, 1), x.mul(ratio(radicalSign, 1), x.sqrt(ratio(5, 1))))));
  };
  const auto tiny = *math::Rational::fraction(math::Integer(1), math::power2(1060));
  for (const std::int64_t sign : {-1, 1}) {
    const auto offset = x.number(math::Rational(sign) * tiny);
    const auto mixed = x.butterfly(halfAngle(sign, -2, 1), halfAngle(sign, 2, 1), false);
    const auto vertical = x.butterfly(x.atan(ratio(2 * sign, 1)), x.atan(ratio(sign, 2)), false);
    const auto halfPi = x.mul(ratio(sign, 2), x.pi());
    for (const auto angle : {mixed, vertical}) {
      const auto written = writeAngle(x, angle, true);
      ASSERT_TRUE(written.has_value()) << written.error();
      EXPECT_EQ(written->piMultiple, *math::Rational::fraction(math::Integer(1), math::Integer(2)));
      EXPECT_EQ(written->negative, sign < 0);
      EXPECT_EQ(x.rotation(x.butterfly(angle, halfPi, true)).quarters, math::Integer(0));
    }
    const auto slope = x.add(ratio(2, 1), offset);
    const auto leftHalfPlane = x.butterfly(x.atan(slope), x.atan(ratio(3, 1)), false);
    const auto exactQuarter = x.mul(ratio(3, 4), x.pi());
    const auto residual = x.butterfly(leftHalfPlane, exactQuarter, true);
    const auto written = writeAngle(x, residual, true);
    ASSERT_TRUE(written.has_value()) << written.error();
    EXPECT_EQ(written->negative, sign < 0);
    EXPECT_EQ(written->nearest, std::ldexp(1.0, -1060) / 5);
    EXPECT_EQ(x.rotation(leftHalfPlane).rotation, math::Rotation::r);
    EXPECT_TRUE(x.rotation(leftHalfPlane).decided);
  }
}

TEST(AngleWriting, LiteralPiMultiplesKeepTheirClassesUnderACut) {
  math::Context context;
  math::Formulas formulas;
  math::ExactExprs x(context, formulas);
  for (std::int64_t denominator : {2, 4, 8}) {
    for (std::int64_t numerator : {-1, 0, 1}) {
      SCOPED_TRACE(denominator);
      SCOPED_TRACE(numerator);
      const auto multiple = *math::Rational::fraction(math::Integer(numerator), math::Integer(denominator));
      const auto angle = x.mul(x.number(multiple), x.pi());
      const auto expected = numerator == 0 || denominator == 2 ? math::Rotation::clifford
                            : denominator == 4                 ? math::Rotation::t
                                                               : math::Rotation::r;
      const math::MeterScope scope(context, math::ScopeKind::attempt, 0);
      const auto classification = x.rotation(angle);
      EXPECT_TRUE(classification.decided);
      EXPECT_EQ(classification.rotation, expected);
      const auto written = writeAngle(x, angle, true);
      ASSERT_TRUE(written.has_value()) << written.error();
      EXPECT_EQ(written->piMultiple, numerator < 0 ? -multiple : multiple);
      EXPECT_EQ(written->negative, numerator < 0);
    }
  }
}

TEST(AngleWriting, CommonRadicalScalesPreserveAngleClasses) {
  math::Context context;
  math::Formulas formulas;
  math::ExactExprs x(context, formulas);
  const auto number = [&](std::int64_t value) { return x.number(math::Rational(value)); };
  const auto quarter = x.mul(x.quotient(number(1), number(4)), x.pi());
  for (std::int64_t square : {2, 3}) {
    for (std::int64_t rise : {2, 3}) {
      for (std::int64_t sign : {-1, 1}) {
        SCOPED_TRACE(square);
        SCOPED_TRACE(rise);
        SCOPED_TRACE(sign);
        const auto scale = x.mul(number(sign), x.sqrt(number(square)));
        const auto run = scale;
        const auto height = x.mul(number(rise), scale);
        const auto radius = x.mul(x.sqrt(number(1 + rise * rise)), scale);
        const auto angle = x.atan(x.quotient(height, x.add(run, radius)));
        const auto reciprocal = x.atan(x.quotient(number(1), number(rise)));
        const auto sum = x.butterfly(x.mul(number(2), angle), reciprocal, false);
        EXPECT_EQ(x.rotation(sum).quarters, math::Integer(2));
        const auto offset = x.butterfly(sum, quarter, true);
        const auto written = writeAngle(x, offset, true);
        ASSERT_TRUE(written.has_value()) << written.error();
        EXPECT_EQ(written->piMultiple, *math::Rational::fraction(math::Integer(1), math::Integer(4)));
      }
    }
  }
}

TEST(AngleWriting, SignedHalfAnglesWithRationalRadiusHaveTheSameClassAndLiteral) {
  math::Context context;
  math::Formulas formulas;
  math::ExactExprs x(context, formulas);
  const auto number = [&](std::int64_t value) { return x.number(math::Rational(value)); };
  const auto quarter = x.mul(x.quotient(number(1), number(4)), x.pi());
  for (const std::int64_t numerator : {1, 2, 3, 5}) {
    for (const std::int64_t denominator : {1, 2, 3}) {
      SCOPED_TRACE(numerator);
      SCOPED_TRACE(denominator);
      const auto radius = number(numerator + denominator);
      const auto scale = x.quotient(radius, x.sqrt(number(numerator * numerator + denominator * denominator)));
      const auto run = x.mul(number(denominator), scale);
      const auto rise = x.mul(number(numerator), scale);
      const auto halfAngle = x.atan(x.quotient(rise, x.add(run, radius)));
      const auto complement = x.atan(x.quotient(number(denominator), number(numerator)));
      // Twice the half-angle plus its complementary angle is π/2, regardless of the positive scale.
      const auto angle = x.sub(x.add(x.mul(number(2), halfAngle), complement), quarter);
      for (const bool negative : {false, true}) {
        SCOPED_TRACE(negative);
        const auto signedAngle = negative ? x.neg(angle) : angle;
        const auto classification = x.rotation(signedAngle);
        EXPECT_TRUE(classification.decided);
        EXPECT_EQ(classification.rotation, math::Rotation::t);
        EXPECT_EQ(classification.quarters, math::Integer(negative ? -1 : 1));
        const auto written = writeAngle(x, signedAngle, true);
        ASSERT_TRUE(written.has_value()) << written.error();
        EXPECT_EQ(written->text, "pi/4");
        EXPECT_EQ(written->negative, negative);
      }
    }
  }
}

TEST(AngleWriting, WorkFollowsTheSharedWalshGraph) {
  std::uint64_t previous = 0;
  for (const std::size_t width : {64, 128, 256, 512}) {
    SCOPED_TRACE(width);
    math::Context context;
    math::Formulas formulas;
    math::ExactExprs x(context, formulas);
    const auto number = [&](std::int64_t value) { return x.number(math::Rational(value)); };
    const auto denominator = x.add(number(2), x.sqrt(number(5)));
    const auto first = x.atan(x.quotient(number(1), denominator));
    std::vector<math::XId> input;
    for (std::size_t i = 0; i < width; ++i) {
      const auto factor = number(static_cast<std::int64_t>(i) + 2);
      input.push_back(x.atan(x.quotient(factor, x.mul(factor, denominator))));
    }
    const auto before = context.work_spent();
    auto angles = walshAngles(x, input);
    ASSERT_EQ(angles.size(), width);
    for (std::size_t i = 0; i < angles.size(); ++i) {
      const auto written = writeAngle(x, angles[i], true);
      ASSERT_TRUE(written.has_value()) << written.error();
      if (i == 0) {
        const auto expected = writeAngle(x, first, true);
        ASSERT_TRUE(expected.has_value()) << expected.error();
        EXPECT_EQ(written->text, expected->text);
      } else {
        EXPECT_EQ(written->piMultiple, math::Rational(0)) << i;
      }
    }
    const auto steps = context.work_spent() - before;
    if (previous != 0) {
      // Doubling n grows n·log₂ n by less than 3, with slack for the limb work.
      EXPECT_LT(steps, 3 * previous);
    }
    previous = steps;
  }
}

TEST(AngleWriting, AllRankOneLoaderCircuitFilesAreWritten) {
  // The core form of tests/fault_cases/loader-complex-rank-one-angle.mb.
  constexpr std::string_view source = R"mb(marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($i + 1 + im) * $j">) : !marble.matrix<["3"], ["n"]>
    marble.return %0 : !marble.matrix<["3"], ["n"]>
  })mb";
  for (const std::string width : {"1", "2", "3", "4"}) {
    SCOPED_TRACE(width);
    const auto result = compiler::compile(source, {.targets = {{"n", {width}}}, .frontier = "⟨"});
    ASSERT_TRUE(result.has_value()) << result.error();
    auto json = llvm::json::parse(result->report);
    ASSERT_TRUE(static_cast<bool>(json)) << llvm::toString(json.takeError());
    const auto *report = json->getAsObject();
    ASSERT_NE(report, nullptr);
    const auto *circuits = report->getArray("circuits");
    const auto *frontier = report->getArray("frontier");
    ASSERT_NE(circuits, nullptr);
    ASSERT_NE(frontier, nullptr);
    ASSERT_FALSE(frontier->empty());
    ASSERT_EQ(circuits->size(), frontier->size());
    EXPECT_EQ(result->files.size(), 2 * circuits->size()) << result->diagnostics;
    std::size_t fileIndex = 0;
    for (const auto &entry : *circuits) {
      const auto *circuit = entry.getAsObject();
      ASSERT_NE(circuit, nullptr);
      const auto file = circuit->getString("file");
      const auto unitary = circuit->getString("unitaryFile");
      EXPECT_TRUE(file.has_value() && unitary.has_value()) << circuit->getString("refusal").value_or("").str();
      for (const auto &name : {file, unitary}) {
        if (name) {
          ASSERT_LT(fileIndex, result->files.size());
          const auto &[written, text] = result->files[fileIndex++];
          EXPECT_EQ(written, name->str());
          EXPECT_TRUE(text.starts_with("OPENQASM 3.0;")) << written;
        }
      }
      EXPECT_TRUE(circuit->getInteger("gates").has_value());
    }
  }
}

} // namespace
} // namespace marble::circuit
