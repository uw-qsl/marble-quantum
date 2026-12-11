// Exact readings shared by constructions on indexed monomials.

#include <utility>

#include "marble/math/Canonical.h"

#include "Construct/AnchoredPlan.h"

namespace marble::construct {

namespace {

// Whether a monomial has the complication c: one case a member of Complications.def, with no default, so that a member
// added there does not compile until it is detected here.
bool has(Complication c, const Monomial &m) {
  const auto spaced = [](const Anchor &a) { return a.stride != 1; };
  const auto anyLocal = [&](const auto &test) {
    return std::ranges::any_of(m.factors, [&](const Factor &f) {
      const auto *local = std::get_if<Local>(&f);
      return local != nullptr && test(*local);
    });
  };
  switch (c) {
  case Complication::signInsideFactorDependsOnEarlierQubits:
    return anyLocal([](const Local &local) { return local.earlierQubitSign.has_value(); });
  case Complication::qubitPositionsAreNotConsecutive:
    return std::ranges::any_of(m.factors, [&](const Factor &f) {
      if (const auto *local = std::get_if<Local>(&f)) {
        return std::ranges::any_of(local->anchors, spaced) ||
               (local->earlierQubitSign && spaced(*local->earlierQubitSign));
      }
      return spaced(std::get<Tail>(f).anchor);
    });
  case Complication::weightReadsIndex:
    return m.weight.has_value();
  }
  return false;
}

} // namespace

std::vector<Complication> complicationsOf(const std::vector<Monomial> &monomials) {
  std::vector<Complication> out;
  for (const Complication c : kComplications) {
    if (std::ranges::any_of(monomials, [&](const Monomial &m) { return has(c, m); })) {
      out.push_back(c);
    }
  }
  return out;
}

std::optional<math::Rational> weightIfConstantAt(math::ExactExprs &x, const Weight &weight,
                                                 const std::vector<IndexSlot> &slots, const math::Names &names) {
  math::Context &ctx = x.context();
  math::Scope scope; // each index the weight reads over its extent at the size; Weight::vars is sorted by name
  for (const auto &[name, slot] : weight.vars) {
    const auto index = std::ranges::find_if(slots, [&](const IndexSlot &s) { return s.id == slot; });
    if (index == slots.end()) {
      return std::nullopt;
    }
    const std::expected<math::Integer, math::Error> extent = x.count(x.size(index->extent), names);
    if (!extent) {
      return std::nullopt;
    }
    scope.add({.name = name, .extents = {ctx.constant(math::Rational(*extent))}});
  }
  const std::expected<math::PolyId, math::Error> form = math::canonical(ctx, x.formulas(), weight.formula, scope);
  return form ? ctx.constant_value(*form) : std::nullopt;
}

std::optional<std::int64_t> asIntegerConstant(const math::Context &ctx, math::PolyId p, select::SearchOutcome *outcome,
                                              std::string_view attempt) {
  const std::optional<math::Rational> v = ctx.constant_value(p);
  if (!v || v->denominator() != math::Integer(1)) {
    return std::nullopt;
  }
  const std::optional<std::int64_t> value = v->numerator().as_int64_safe_to_negate();
  if (outcome != nullptr) {
    (void)outcome->permits(value.has_value(), attempt, select::UnfinishedReason::numberLimit);
  }
  return value;
}

std::optional<std::vector<IndexAssignment>>
assignmentsOfIndicesIfWithinLimit(const math::Context &ctx, const std::vector<IndexSlot> &slots, std::uint64_t most,
                                  select::SearchOutcome *outcome, std::string_view attempt) {
  const auto withinMost = [&](bool condition) {
    return outcome == nullptr ? condition : outcome->permits(condition, attempt, select::UnfinishedReason::sizeLimit);
  };
  std::vector<std::uint64_t> extents;
  std::uint64_t ways = 1;
  for (const IndexSlot &s : slots) {
    const std::optional<math::Rational> extent = ctx.constant_value(s.extent);
    if (!extent || extent->denominator() != math::Integer(1) || extent->sign() <= 0) {
      return std::nullopt;
    }
    const std::optional<std::uint64_t> e = extent->numerator().as_natural_at_most(most); // past 2^64 too
    if (!withinMost(e && ways <= most / *e)) {
      return std::nullopt;
    }
    ways *= *e;
    extents.push_back(*e);
  }
  if (!withinMost(ways <= most)) {
    return std::nullopt; // no index: the one way, past a `most` of 0
  }
  std::vector<IndexAssignment> out;
  out.reserve(ways);
  for (std::uint64_t code = 0; code < ways; ++code) {
    IndexAssignment values;
    std::uint64_t rest = code;
    for (std::size_t k = slots.size(); k-- > 0;) {
      values.emplace(slots[k].id, static_cast<std::int64_t>(rest % extents[k]));
      rest /= extents[k];
    }
    out.push_back(std::move(values));
  }
  return out;
}

std::optional<std::int64_t> shiftIfKnownAt(const math::Context &ctx, const Shift &shift, const IndexAssignment &values,
                                           select::SearchOutcome *outcome, std::string_view attempt) {
  switch (shift.kind) {
  case ShiftKind::none:
    return 0;
  case ShiftKind::constant:
    return asIntegerConstant(ctx, shift.constant, outcome, attempt);
  case ShiftKind::table: {
    const auto by = values.find(shift.by);
    if (by == values.end() || by->second < 0 || std::cmp_greater_equal(by->second, shift.amounts.size())) {
      return std::nullopt;
    }
    return shift.amounts[static_cast<std::size_t>(by->second)];
  }
  }
  return std::nullopt;
}

} // namespace marble::construct
