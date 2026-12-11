// What a plan covers (Map.h): every component once, the registers kept, the components of one value pinned.

#include "marble/Support/Check.h"
#include <ranges>

#include "Construct/Map.h"

namespace marble::construct {

std::vector<const Track *> tracksOf(const MapPlan &plan, std::size_t r) {
  std::vector<const Track *> out{&*plan.rows[r]};
  for (const Track &c : plan.equations[r]) {
    out.push_back(&c);
  }
  return out;
}

namespace {

// Whether column component d reaches the steps as it came: the source of a row component, no step, no equation.
bool kept(const MapPlan &plan, std::size_t d) {
  return std::ranges::any_of(plan.rows,
                             [&](const std::optional<Track> &row) { return row->column == d && row->steps.empty(); }) &&
         std::ranges::none_of(std::views::iota(std::size_t{0}, plan.rows.size()),
                              [&](std::size_t r) { return plan.rows[r]->column == d && !plan.equations[r].empty(); });
}

} // namespace

bool anyPin(const MapPlan &plan) {
  return std::ranges::any_of(plan.rows, [](const auto &c) { return c.has_value(); }) ||
         std::ranges::any_of(plan.pins, [](const auto &c) { return c.has_value(); });
}

bool covered(const MapPlan &plan, std::size_t colAxes) {
  std::vector<int> used(colAxes, 0);
  for (std::size_t r = 0; r < plan.rows.size(); ++r) {
    if (!plan.rows[r].has_value()) {
      return false;
    }
    for (const Track *track : tracksOf(plan, r)) {
      if (track->column != kNoColumn && ++used.at(track->column) > 1) {
        return false;
      }
    }
  }
  for (std::size_t c = 0; c < colAxes; ++c) {
    used[c] += plan.pins[c].has_value() ? 1 : 0;
    if (used[c] != 1) {
      return false;
    }
  }
  for (std::size_t r = 0; r < plan.rows.size(); ++r) {
    for (const Track *track : tracksOf(plan, r)) {
      for (const Step &s : track->steps) {
        if (s.reg.has_value() && !s.reg->family && !kept(plan, s.reg->component)) {
          return false;
        }
      }
    }
  }
  return true;
}

mlir::FailureOr<bool> pinSingles(MatchContext &cx, const normalize::Term &comp, MapPlan &plan) {
  const auto single = [&](ShapeType shape, std::size_t at) -> std::optional<bool> {
    std::optional<std::vector<math::PolyId>> extents = cx.queries.extents(shape);
    if (!extents) {
      return std::nullopt;
    }
    const std::optional<math::Rational> m = cx.queries.context().constant_value((*extents)[at]);
    return m.has_value() && *m == math::Rational(1);
  };
  std::optional<math::ExprId> zero = cx.build.integer(0);
  if (!zero) {
    return mlir::failure();
  }
  MARBLE_CHECK(steps, constantSteps(cx, *zero));
  std::vector<bool> used(plan.pins.size(), false);
  for (std::size_t r = 0; r < plan.rows.size(); ++r) {
    for (const Track *track : plan.rows[r].has_value() ? tracksOf(plan, r) : std::vector<const Track *>{}) {
      if (track->column != kNoColumn) {
        used[track->column] = true;
      }
    }
  }
  for (std::size_t r = 0; r < plan.rows.size(); ++r) {
    std::optional<bool> one = plan.rows[r].has_value() ? std::optional(false) : single(comp.type.getRows(), r);
    if (!one) {
      return mlir::failure();
    }
    if (*one) {
      plan.rows[r] = Track{.column = kNoColumn, .steps = *steps};
    }
  }
  for (std::size_t c = 0; c < plan.pins.size(); ++c) {
    std::optional<bool> one =
        used[c] || plan.pins[c].has_value() ? std::optional(false) : single(comp.type.getCols(), c);
    if (!one) {
      return mlir::failure();
    }
    if (*one) {
      plan.pins[c] = *zero;
    }
  }
  return true;
}

} // namespace marble::construct
