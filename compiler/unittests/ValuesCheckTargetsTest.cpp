// A candidate's price record holds one entry per target size in every per-target list. A list of another length is a
// located compiler fault before selection or lowering reads by target position, never a silent default: a missing
// rotation-count status must not read as `decided`, which would make the counts claim exact without proof.
#include <cstddef>

#include <gtest/gtest.h>

#include "Select/Realization.h"

namespace marble::select {
namespace {

Values valuesFor(std::size_t targets) {
  Values values;
  values.alpha.resize(targets);
  values.alphaBounds.resize(targets);
  values.t.resize(targets);
  values.r.resize(targets);
  values.qubits.resize(targets);
  values.gates.resize(targets);
  values.cliffords.resize(targets);
  values.rotationCounts.resize(targets);
  values.past.resize(targets);
  values.alphaOnly.resize(targets);
  values.openCounts.resize(targets);
  values.countsAreExact.resize(targets);
  values.open.resize(targets);
  return values;
}

TEST(ValuesCheckTargets, EveryPerTargetListMustMatchTheNumberOfTargets) {
  constexpr std::size_t targets = 2;
  EXPECT_TRUE(valuesFor(0).checkTargets(0).has_value());
  EXPECT_TRUE(valuesFor(targets).checkTargets(targets).has_value());
  const auto check = [&](auto field, const char *name) {
    SCOPED_TRACE(name);
    for (const std::size_t entries : {targets - 1, targets + 1}) {
      auto values = valuesFor(targets);
      (values.*field).resize(entries);
      const auto result = values.checkTargets(targets);
      ASSERT_FALSE(result.has_value());
      EXPECT_EQ(result.error().code, math::ErrorCode::internal);
    }
  };
  check(&Values::alpha, "alpha");
  check(&Values::alphaBounds, "alpha bound");
  check(&Values::t, "T");
  check(&Values::r, "R");
  check(&Values::qubits, "qubits");
  check(&Values::gates, "gates");
  check(&Values::cliffords, "Cliffords");
  check(&Values::rotationCounts, "rotation counts");
  check(&Values::past, "missing price");
  check(&Values::alphaOnly, "alpha only");
  check(&Values::openCounts, "open counts");
  check(&Values::countsAreExact, "count claim");
  check(&Values::open, "open");
}

TEST(ValuesCheckTargets, AMissingRotationCountNeverClaimsExactCounts) {
  auto values = valuesFor(2);
  values.countsAreExact = {true, true};
  values.rotationCounts = {Values::RotationCounts::decided, Values::RotationCounts::upperBound};
  EXPECT_TRUE(values.countsAreExactAt(0));
  EXPECT_FALSE(values.countsAreExactAt(1));
  values.rotationCounts.resize(1); // the list a pricing path forgot to fill
  EXPECT_FALSE(values.countsAreExactAt(1));
  EXPECT_FALSE(values.checkTargets(2).has_value());
}

} // namespace
} // namespace marble::select
