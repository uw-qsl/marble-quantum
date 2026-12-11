// The order of two candidates that tie on every price (Select/SelectionContent.h): by what each holds, its exact
// values among it by their forms (marble_math's order_by_forms), its formulas by their texts. The order reads no text
// of a value, so no text budget enters it there; comparing two candidates reads each of their values once, however
// much the values share; and the comparison is charged for what it reads, its walk over the candidates' parts
// included.

#include "ExactSelectionFixedOffers.h"

#include <compare>
#include <memory>
#include <vector>

#include "Select/SelectionContent.h"
#include "marble/math/Measure.h"

namespace marble::select::exact_selection {
namespace {

// A candidate that holds `angles` and nothing else of its own: the multiplexed angles of a block's preparation.
RealizationRef withAngles(const FixedCycleOffers &f, std::vector<math::XId> angles) {
  auto made = std::make_shared<Realization>(ExactCount{});
  made->op = Op::blocks;
  made->type = f.type;
  made->blocks.prepare.push_back(std::move(angles));
  return made;
}

// A candidate that scales `body` by the formula `factor`.
RealizationRef scaledBy(const FixedCycleOffers &f, math::ExprId factor, RealizationRef body) {
  auto made = std::make_shared<Realization>(ExactCount{});
  made->op = Op::scale;
  made->type = f.type;
  made->factor = factor;
  made->parts.push_back(std::move(body));
  return made;
}

// The value at each level of a tower on `base`: every level is the cosine plus the sine of the level below, so the
// values share one expression, and written out the value at level k has 2^k parts.
std::vector<math::XId> towerLevels(math::ExactExprs &exact, math::XId base, std::size_t levels) {
  std::vector<math::XId> values;
  math::XId top = base;
  for (std::size_t level = 0; level < levels; ++level) {
    top = exact.add(exact.cos(top), exact.sin(top));
    values.push_back(top);
  }
  return values;
}

// A question is asked this many times over where a test reads the meter, so that the meter's steps resolve its work.
constexpr int kTimesAsked = 64;

// The work of `step`: the meter's steps, or in the measure build the compiler's count of the code it runs, which no
// uncharged loop escapes (marble/math/Measure.h).
template <class Step> std::uint64_t workOf(const math::Context &context, Step &&step) {
  const std::uint64_t before = math::kCompilerCounts ? math::compiler_count() : context.work_spent();
  step();
  return (math::kCompilerCounts ? math::compiler_count() : context.work_spent()) - before;
}

TEST(SelectionContentTest, TwoCandidatesAreOrderedByTheFirstOfTheirValuesThatDiffer) {
  withFixedOffers([](FixedCycleOffers &f) {
    const math::XId rootTwo = f.exact.sqrt(f.number(2));
    const math::XId rootThree = f.exact.sqrt(f.number(3));
    const math::XId rootFive = f.exact.sqrt(f.number(5));
    const RealizationRef first = withAngles(f, {f.number(1), rootTwo, rootFive});
    const RealizationRef second = withAngles(f, {f.number(1), rootThree, rootTwo});
    const RealizationRef sameAsFirst = withAngles(f, {f.number(1), rootTwo, rootFive});
    const SelectionContent content(f.exact, *f.seeded.terms);
    const std::strong_ordering order = content.compare(*first, *second);
    EXPECT_TRUE(std::is_neq(order));
    EXPECT_EQ(order, f.exact.order_by_forms(rootTwo, rootThree));
    EXPECT_EQ(content.compare(*second, *first), 0 <=> order);
    EXPECT_TRUE(std::is_eq(content.compare(*first, *sameAsFirst)));
    EXPECT_TRUE(std::is_eq(content.compare(*first, *first)));
    // a candidate with fewer values is another candidate, whichever values it has
    EXPECT_TRUE(std::is_neq(content.compare(*first, *withAngles(f, {f.number(1), rootTwo}))));
  });
}

// Two values too large to print within the text budget are still two values: the order of their candidates is the
// order of the values' forms, the same under every budget.
TEST(SelectionContentTest, ValuesPastTheTextBudgetStillOrderTheirCandidates) {
  for (const std::uint64_t textSize : {std::uint64_t{4}, math::Budget{}.text_size}) {
    withFixedOffers(
        [&](FixedCycleOffers &f) {
          const math::XId onTwo = towerLevels(f.exact, f.exact.sqrt(f.number(2)), 8).back();
          const math::XId onThree = towerLevels(f.exact, f.exact.sqrt(f.number(3)), 8).back();
          ASSERT_NE(onTwo, onThree);
          const SelectionContent content(f.exact, *f.seeded.terms);
          const std::strong_ordering order = content.compare(*withAngles(f, {onTwo}), *withAngles(f, {onThree}));
          EXPECT_TRUE(std::is_neq(order)) << "text size " << textSize;
          EXPECT_EQ(order, f.exact.order_by_forms(onTwo, onThree)) << "text size " << textSize;
        },
        math::Budget{.text_size = textSize});
  }
}

// Two candidates that differ in a scale's factor are ordered as the factors' texts are, their lengths first: the
// shorter text before the longer, whatever the numbers they write.
TEST(SelectionContentTest, TwoFormulasOrderTheirCandidatesAsTheirTextsDo) {
  withFixedOffers([](FixedCycleOffers &f) {
    math::Formulas &formulas = f.seeded.queries->formulas();
    const auto factor = [&](std::string_view text) {
      const auto read = math::parse_formula(formulas, text);
      EXPECT_TRUE(read.has_value()) << text;
      return read.value_or(math::ExprId());
    };
    const RealizationRef body = withAngles(f, {f.number(1)});
    const SelectionContent content(f.exact, *f.seeded.terms);
    const auto order = [&](std::string_view left, std::string_view right) {
      return content.compare(*scaledBy(f, factor(left), body), *scaledBy(f, factor(right), body));
    };
    EXPECT_TRUE(std::is_lt(order("1 / 2", "1 / 4"))); // one length: by the characters
    EXPECT_TRUE(std::is_gt(order("1 / 4", "1 / 2")));
    EXPECT_TRUE(std::is_lt(order("1 / 2 ^ 11", "1 / 2"))); // lengths 10 and 5: "10:" is before "5:"
    EXPECT_TRUE(std::is_eq(order("1 / 2", "1 / 2")));
  });
}

// Two candidates that hold the levels of one tower, k values that share one expression, and differ in their last
// value: comparing them reads each value once. The work is linear in k; written out, the values are 2^k parts, and
// with each value's shared expression written out for it, k² definitions.
TEST(SelectionContentGrowthTest, ComparingTwoCandidatesReadsEachOfTheirValuesOnce) {
  withFixedOffers([](FixedCycleOffers &f) {
    std::vector<std::pair<std::size_t, std::uint64_t>> measurements;
    for (const std::size_t values : {1024U, 2048U, 4096U, 8192U, 16384U}) {
      std::vector<math::XId> levels = towerLevels(f.exact, f.exact.sqrt(f.number(2)), values);
      const RealizationRef left = withAngles(f, levels);
      levels.back() = f.exact.cos(levels.back());
      const RealizationRef right = withAngles(f, levels);
      const std::uint64_t work = workOf(f.exact.context(), [&] {
        const SelectionContent content(f.exact, *f.seeded.terms);
        EXPECT_TRUE(std::is_neq(content.compare(*left, *right)));
      });
      ASSERT_GT(work, 0U) << values << " values compared and nothing charged";
      measurements.emplace_back(values, work);
    }
    checkWorkGrowth(measurements, "content comparison", 1);
  });
}

// Two candidates of k parts that are, part by part, one candidate: comparing them walks k pairs of parts, and the
// meter is charged for the walk.
TEST(SelectionContentGrowthTest, TheWalkOverPartsIsCharged) {
  withFixedOffers([](FixedCycleOffers &f) {
    const RealizationRef body = withAngles(f, {f.number(1)});
    std::vector<std::uint64_t> works;
    for (const std::size_t parts : {1024U, 16384U}) {
      const auto withParts = [&] {
        const auto made = std::make_shared<Realization>(ExactCount{});
        made->op = Op::blocks;
        made->type = f.type;
        made->parts.assign(parts, body);
        return RealizationRef(made);
      };
      const RealizationRef left = withParts();
      const RealizationRef right = withParts();
      const SelectionContent content(f.exact, *f.seeded.terms);
      ASSERT_TRUE(std::is_eq(content.compare(*left, *right))); // both contents kept
      works.push_back(workOf(f.exact.context(), [&] {
        for (int asked = 0; asked < kTimesAsked; ++asked) {
          EXPECT_TRUE(std::is_eq(content.compare(*left, *right)));
        }
      }));
    }
    ASSERT_GT(works.front(), 0U);
    EXPECT_GT(works.back(), 8 * works.front()) << works.front() << " to " << works.back(); // sixteen times the parts
  });
}

// Two candidates whose fields differ near their start are ordered there: comparing them again, their contents kept, is
// charged for what is read, whatever the number of values they hold.
TEST(SelectionContentGrowthTest, CandidatesThatDifferInTheirFieldsAreChargedForWhatIsRead) {
  withFixedOffers([](FixedCycleOffers &f) {
    std::vector<std::uint64_t> works;
    for (const std::size_t values : {1024U, 16384U}) {
      const std::vector<math::XId> levels = towerLevels(f.exact, f.exact.sqrt(f.number(2)), values);
      const auto blocksOfWidth = [&](unsigned levelWidth) {
        const auto made = std::make_shared<Realization>(ExactCount{});
        made->op = Op::blocks;
        made->type = f.type;
        made->blocks.levelWidth = levelWidth;
        made->blocks.prepare.push_back(levels);
        return RealizationRef(made);
      };
      const RealizationRef left = blocksOfWidth(1);
      const RealizationRef right = blocksOfWidth(2);
      const SelectionContent content(f.exact, *f.seeded.terms);
      ASSERT_TRUE(std::is_lt(content.compare(*left, *right))); // both contents kept
      works.push_back(workOf(f.exact.context(), [&] {
        for (int asked = 0; asked < kTimesAsked * kTimesAsked; ++asked) {
          EXPECT_TRUE(std::is_lt(content.compare(*left, *right)));
        }
      }));
    }
    ASSERT_GT(works.front(), 0U);
    EXPECT_LT(works.back(), 2 * works.front()) << works.front() << " to " << works.back();
  });
}

} // namespace
} // namespace marble::select::exact_selection
