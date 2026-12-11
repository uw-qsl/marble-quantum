// The sizes of a request as identities (Compile/TargetValues.h): values made from one set are read by its ids, a vector
// listed as the request lists the sizes becomes values of the set only with one value per size, and an id of another
// set (the same sizes listed in another order, or fewer) is refused rather than read at its place.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <vector>

#include "Compile/TargetValues.h"
#include "marble/Dialect/Marble/MarbleDialect.h"

namespace marble::compile {
namespace {

using math::Integer;

TargetSet setOf(std::initializer_list<std::int64_t> sizes) {
  std::vector<math::Names> names;
  for (const std::int64_t n : sizes) {
    math::Names size;
    size.params["n"] = Integer(n);
    names.push_back(size);
  }
  return TargetSet(std::move(names), math::Names{});
}

std::int64_t sizeOf(const TargetSet &set, TargetId k, mlir::Location where) {
  const std::optional<const math::Names *> names = set.names(k, where);
  if (!names) {
    ADD_FAILURE() << "could not read the target";
    return -1;
  }
  return (*names)->params.at("n").as_int64_safe_to_add().value_or(-1);
}

TargetId idOf(const TargetSet &set, std::int64_t n, mlir::Location where) {
  for (const TargetId k : set.ids()) {
    if (sizeOf(set, k, where) == n) {
      return k;
    }
  }
  ADD_FAILURE() << "no size n = " << n;
  return set.byValue().front();
}

TEST(TargetValuesTest, ValuesDerivedFromOneSetAreReadByItsIds) {
  mlir::MLIRContext context(mlir::MLIRContext::Threading::DISABLED);
  context.getOrLoadDialect<MarbleDialect>();
  const mlir::Location where = mlir::FileLineColLoc::get(&context, "targets.mb", 7, 4);
  const TargetSet set = setOf({3, 1, 2});
  const TargetValues<std::int64_t> sizes = set.valuesOf(
      [](const math::Names &names, std::size_t) { return names.params.at("n").as_int64_safe_to_add().value_or(-1); });
  const TargetValues<std::int64_t> doubled = sizes.mapped([](std::int64_t n) { return 2 * n; });
  std::vector<std::int64_t> listed;
  for (const TargetId k : set.ids()) {
    const std::optional<const std::int64_t *> value = sizes.at(k, where);
    const std::optional<const std::int64_t *> twice = doubled.at(k, where);
    ASSERT_TRUE(value.has_value());
    ASSERT_TRUE(twice.has_value());
    EXPECT_EQ(**value, sizeOf(set, k, where));
    EXPECT_EQ(**twice, 2 * sizeOf(set, k, where));
    EXPECT_TRUE(set.owns(k));
    listed.push_back(**value);
  }
  EXPECT_EQ(listed, (std::vector<std::int64_t>{3, 1, 2})) << "ids() lists the sizes as the request does";
  std::vector<std::int64_t> byValue;
  for (const TargetId k : set.byValue()) {
    byValue.push_back(sizeOf(set, k, where));
  }
  EXPECT_EQ(byValue, (std::vector<std::int64_t>{1, 2, 3})) << "byValue() whatever the request's order";
  const std::optional<TargetId> largest = set.largest();
  ASSERT_TRUE(largest.has_value());
  EXPECT_EQ(sizeOf(set, *largest, where), 3);
  // a handle to the same sizes: its ids are the set's (the copy is what is tested)
  const TargetSet copy = set; // NOLINT(performance-unnecessary-copy-initialization)
  const std::optional<const std::int64_t *> copied = sizes.at(idOf(copy, 2, where), where);
  ASSERT_TRUE(copied.has_value());
  EXPECT_EQ(**copied, 2);
}

TEST(TargetValuesTest, AListedVectorIsValuesOfTheSetOnlyWithOneValuePerSize) {
  mlir::MLIRContext context(mlir::MLIRContext::Threading::DISABLED);
  context.getOrLoadDialect<MarbleDialect>();
  const mlir::Location where = mlir::FileLineColLoc::get(&context, "targets.mb", 7, 4);
  const TargetSet set = setOf({3, 1});
  EXPECT_FALSE(set.fromListed(std::vector<int>{7}).has_value()) << "fewer values than sizes";
  EXPECT_FALSE(set.fromListed(std::vector<int>{7, 8, 9}).has_value()) << "more values than sizes";
  const std::optional<TargetValues<int>> values = set.fromListed(std::vector<int>{7, 8});
  ASSERT_TRUE(values.has_value());
  const std::optional<const int *> first = values->at(idOf(set, 3, where), where);
  const std::optional<const int *> second = values->at(idOf(set, 1, where), where);
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(**first, 7) << "the first listed value is the first listed size's";
  EXPECT_EQ(**second, 8);
  EXPECT_TRUE(setOf({}).fromListed(std::vector<int>{}).has_value());
  EXPECT_FALSE(setOf({}).largest().has_value());
  const std::optional<std::size_t> firstPlace = set.placeOf(idOf(set, 3, where), where);
  const std::optional<std::size_t> secondPlace = set.placeOf(idOf(set, 1, where), where);
  ASSERT_TRUE(firstPlace.has_value());
  ASSERT_TRUE(secondPlace.has_value());
  EXPECT_EQ(*firstPlace, 0U) << "a size's place is where the request lists it";
  EXPECT_EQ(*secondPlace, 1U);
}

// gtest's convention: a death test's suite is so named
TEST(TargetValuesDeathTest, AnIdOfAnotherSetIsRefused) {
  mlir::MLIRContext context(mlir::MLIRContext::Threading::DISABLED);
  context.getOrLoadDialect<MarbleDialect>();
  const mlir::Location where = mlir::FileLineColLoc::get(&context, "targets.mb", 7, 4);
  const TargetSet set = setOf({3, 1});
  const TargetSet reordered = setOf({1, 3}); // the same sizes in another order: the id of n = 3 is at place 1 there
  const TargetSet shorter = setOf({3});
  const TargetValues<std::int64_t> sizes = set.valuesOf(
      [](const math::Names &names, std::size_t) { return names.params.at("n").as_int64_safe_to_add().value_or(-1); });
  EXPECT_FALSE(set.owns(idOf(reordered, 3, where)));
  EXPECT_FALSE(set.owns(idOf(shorter, 3, where)));
  for (const TargetId foreign : {idOf(reordered, 3, where), idOf(shorter, 3, where)}) {
    EXPECT_EXIT(
        {
          const bool refused = mlir::failed(sizes.at(foreign, where)) && mlir::failed(set.names(foreign, where)) &&
                               mlir::failed(set.placeOf(foreign, where));
          const std::optional<const std::int64_t *> next = sizes.at(idOf(set, 3, where), where);
          std::_Exit(refused && next && **next == 3 ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "targets.mb.*7:4.*compiler fault.*A size of another request");
  }
}

} // namespace
} // namespace marble::compile
