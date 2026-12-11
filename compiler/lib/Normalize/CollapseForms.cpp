// The equality pins that determine each axis of a bound index among the entry's factors.

#include "marble/Support/Check.h"
#include <algorithm>

#include "RuleReads.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::normalize {

namespace {

using math::Reading;

Reading opposite(Reading side) { return side == Reading::row_only ? Reading::column_only : Reading::row_only; }

// The side a list of images reads: one side, where each reads it or nothing and one reads it; else mixed.
Reading sideOf(llvm::ArrayRef<Reading> readings) {
  const bool row = std::ranges::any_of(readings, [](Reading r) { return r == Reading::row_only; });
  const bool col = std::ranges::any_of(readings, [](Reading r) { return r == Reading::column_only; });
  const bool mixed = std::ranges::any_of(readings, [](Reading r) { return r == Reading::mixed; });
  return mixed || row == col ? Reading::mixed : (row ? Reading::row_only : Reading::column_only);
}

} // namespace

mlir::FailureOr<std::optional<Collapse>> collapse(Queries &queries, const Term &comp, const Env &env,
                                                  std::string_view name, ShapeType shape,
                                                  llvm::ArrayRef<math::ExprId> factors) {
  const std::size_t axes = shape.getSizes().size();
  if (axes == 0) {
    return std::optional<Collapse>();
  }
  struct Found {
    std::size_t factor;
    math::ExprId image; // the axis's image
    Reading reading;
  };
  std::vector<std::vector<Found>> pins(axes);
  for (std::size_t i = 0; i < factors.size(); ++i) {
    const std::optional<Queries::Pin> pin = queries.pinOn(factors[i], name, axes);
    if (!pin.has_value()) {
      continue;
    }
    MARBLE_CHECK(read, queries.reads(comp, env, pin->image));
    if (std::ranges::any_of(*read, [&](const math::Axis &a) { return a.name == name; })) {
      continue; // e reads x
    }
    // e as it reads: it replaces x, which is then bound nowhere, so it must not name x, not even in a written form
    // where x cancels ([a == j * i + a - a])
    MARBLE_CHECK(e, queries.asRead(comp, env, pin->image));
    const std::size_t firstAxis = pin->slot.whole ? 0 : pin->slot.axis;
    const std::size_t limit = pin->slot.whole ? axes : firstAxis + 1;
    for (std::size_t j = firstAxis; j < limit; ++j) {
      MARBLE_CHECK(image, pin->slot.whole ? queries.component(*e, static_cast<std::uint32_t>(j + 1), axes) : *e);
      MARBLE_CHECK(reading, queries.reading(comp, env, *image));
      pins[j].push_back(Found{.factor = i, .image = *image, .reading = *reading});
    }
  }
  if (std::ranges::any_of(pins, [](const auto &axis) { return axis.empty(); })) {
    return std::optional<Collapse>();
  }
  Collapse plan;
  std::vector<math::ExprId> images;
  std::vector<Reading> readings;
  llvm::DenseSet<std::size_t> primaryFactors;
  for (const auto &axis : pins) {
    images.push_back(axis.front().image);
    readings.push_back(axis.front().reading);
    if (primaryFactors.insert(axis.front().factor).second) {
      plan.primaries.push_back(axis.front().factor);
    }
  }
  FormulaBuilder make(queries);
  // one image for each of the index's axes, of which it has one at least (above): a value
  MARBLE_CHECK(image, make.valueOfComponents(images));
  plan.image = **image;
  plan.side = sideOf(readings);
  if (plan.side != Reading::mixed) { // the other side's pins, one for each axis
    std::vector<math::ExprId> others;
    for (const auto &axis : pins) {
      const auto found = std::ranges::find_if(
          axis, [&](const Found &p) { return p.reading == opposite(plan.side) && !primaryFactors.contains(p.factor); });
      if (found == axis.end()) {
        break;
      }
      others.push_back(found->image);
    }
    if (others.size() == axes) {
      MARBLE_CHECK(other, make.valueOfComponents(others));
      plan.other = *other;
    }
  }
  return std::optional(std::move(plan));
}

} // namespace marble::normalize
