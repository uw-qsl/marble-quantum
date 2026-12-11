// `minus` and the finite-part cache (compiler/lib/Normalize/OrdinalNumber.cpp): a finite
// part cached exact, read again at a smaller cap, is clamped there, so it is no longer exact above that cap; a parent
// that takes it as exact and caches the clamp as its own exact value then answers a later `minus` wrongly. The
// regression is three calls, and a pool that is shared by a thousand random calls against a fresh pool
// for each, which counts calls, never time.

#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "Ordinal.h"
#include "OrdinalModel.h"

namespace marble::normalize {
namespace {

using math::Integer;

constexpr std::uint64_t kText = 64; // terms printed, past every value these tests build

TEST(OrdinalsMinus, AnExactFinitePartRereadAtASmallerCapIsNotExactAboveIt) {
  Ordinals p;
  const Ordinal hundred = p.natural(100U);
  const Ordinal w = p.omegaTo(p.natural(1U));
  EXPECT_TRUE(p.minus(hundred, Integer(99)).has_value()); // 100's finite part, cached exact at the cap 100
  const Ordinal z = p.plus(w, hundred);                   // ω + 100
  EXPECT_TRUE(p.minus(z, Integer(4)).has_value());        // the cap 5: 100 is read as 5; z's finite part is 5 at cap 5
  EXPECT_TRUE(p.minus(z, Integer(6)).has_value());        // the cap 7: z's cached 5 is not exact, 100 is read again
  const std::optional<Ordinal> fifty = p.minus(z, Integer(50));
  ASSERT_TRUE(fifty.has_value()); // none when the 5 was taken as z's exact finite part
  Ordinals fresh;
  const std::optional<Ordinal> expected =
      fresh.minus(fresh.plus(fresh.omegaTo(fresh.natural(1U)), fresh.natural(100U)), Integer(50));
  ASSERT_TRUE(expected.has_value());
  EXPECT_EQ(p.text(*fifty, kText), "ω^(1) + 50");
  EXPECT_EQ(p.text(*fifty, kText), fresh.text(*expected, kText));
}

// A recipe: items built one from the earlier ones, each step replayed into any pool. A `minus` step that the finite
// part does not allow makes no item.
struct Step {
  enum class Op : std::uint8_t { natural, omega, omegaTo, plus, times, minus } op = Op::natural;
  std::size_t a = 0; // item indices
  std::size_t b = 0;
  Integer number;
};

struct Built {
  Ordinal value;
  Model model;
};

// The step in `pool`: the item, or nullopt for a minus the finite part does not hold. `items` is the earlier ones.
std::optional<Built> build(Ordinals &pool, const std::vector<Built> &items, const Step &s) {
  switch (s.op) {
  case Step::Op::natural:
    return Built{.value = *pool.naturalIfNonnegative(s.number),
                 .model = Model::natural(s.number.as_int64_safe_to_add().value_or(0))};
  case Step::Op::omega:
    return Built{.value = pool.omegaTo(pool.natural(1U)), .model = Model::omega(Model::natural(1))};
  case Step::Op::omegaTo:
    return Built{.value = pool.omegaTo(items[s.a].value), .model = Model::omega(items[s.a].model)};
  case Step::Op::plus:
    return Built{.value = pool.plus(items[s.a].value, items[s.b].value), .model = items[s.a].model + items[s.b].model};
  case Step::Op::times:
    return Built{.value = pool.times(items[s.a].value, items[s.b].value), .model = items[s.a].model * items[s.b].model};
  case Step::Op::minus: {
    const std::optional<Ordinal> out = pool.minus(items[s.a].value, s.number);
    if (!out.has_value()) {
      return std::nullopt;
    }
    return Built{.value = *out, .model = s.number.is_zero() ? items[s.a].model : items[s.a].model.minus(s.number)};
  }
  }
  return std::nullopt;
}

class Recipes {
public:
  explicit Recipes(unsigned seed) : gen_(seed) {}
  std::size_t below(std::size_t n) { return std::uniform_int_distribution<std::size_t>(0, n - 1)(gen_); }

  // The next step over `count` items: the numbers are the ones a cap clamps (a few, then around 100 and past it).
  Step next(std::size_t count) {
    static constexpr std::array<std::int64_t, 9> kNumbers = {0, 1, 2, 3, 5, 50, 99, 100, 101};
    const auto number = [&] { return Integer(kNumbers[below(kNumbers.size())]); };
    const auto item = [&] { return count > 4 && below(2) == 0 ? count - 1 - below(4) : below(count); };
    if (count < 2) {
      return {.op = below(3) == 0 ? Step::Op::omega : Step::Op::natural, .number = number()};
    }
    switch (below(8)) {
    case 0:
      return {.op = Step::Op::natural, .number = number()};
    case 1:
      return {.op = Step::Op::omega};
    case 2:
      return {.op = Step::Op::omegaTo, .a = item()};
    case 3:
    case 4:
      return {.op = Step::Op::plus, .a = item(), .b = item()};
    case 5:
      return {.op = Step::Op::times, .a = item(), .b = item()};
    default:
      return {.op = Step::Op::minus,
              .a = item(),
              .number = below(4) == 0 ? Integer(static_cast<std::int64_t>(below(130))) : number()};
    }
  }

private:
  std::mt19937_64 gen_;
};

TEST(OrdinalsMinus, ASharedPoolAnswersEveryMinusAsAFreshOneAndTheModelDo) {
  constexpr unsigned kSeeds = 200;
  constexpr std::size_t kSteps = 80;
  std::size_t calls = 0;
  std::size_t allowed = 0;
  for (unsigned seed = 1; seed <= kSeeds; ++seed) {
    Recipes recipes(seed);
    Ordinals shared;
    std::vector<Step> steps;
    std::vector<Built> items;
    for (std::size_t k = 0; k < kSteps; ++k) {
      const Step step = recipes.next(items.size());
      std::optional<Built> got = build(shared, items, step);
      if (step.op == Step::Op::minus) {
        ++calls;
        // the model: allowed exactly where the finite part holds n
        EXPECT_EQ(got.has_value(), items[step.a].model.finite() >= step.number) << "seed " << seed << " step " << k;
        // a fresh pool, the recipe up to here: the same answer, whatever the shared pool's caches held
        Ordinals fresh;
        std::vector<Built> mirror;
        for (const Step &earlier : steps) {
          std::optional<Built> made = build(fresh, mirror, earlier);
          ASSERT_TRUE(made.has_value());
          mirror.push_back(*std::move(made));
        }
        const std::optional<Built> expected = build(fresh, mirror, step);
        ASSERT_EQ(got.has_value(), expected.has_value()) << "seed " << seed << " step " << k;
        if (got.has_value() && expected.has_value()) {
          ++allowed;
          EXPECT_EQ(shared.text(got->value, kText), fresh.text(expected->value, kText))
              << "seed " << seed << " step " << k;
        }
      }
      if (got.has_value()) {
        steps.push_back(step);
        items.push_back(*std::move(got));
      } else if (step.op != Step::Op::minus) {
        FAIL() << "a step other than minus made no item";
      }
    }
  }
  EXPECT_GT(calls, 3000U); // the cases counted, and a good share of them allowed
  EXPECT_GT(allowed, 1000U);
}

} // namespace
} // namespace marble::normalize
