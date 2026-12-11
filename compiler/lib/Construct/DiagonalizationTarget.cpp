#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include <bit>
#include <format>

#include "Construct/Diagonalization.h"
#include "Construct/Registers.h"

namespace marble::construct {

using math::XId;

std::optional<MissingPrice> FourierEnergyOperands::missingPrice(math::ExactExprs &exact,
                                                                const math::Names &names) const {
  // L read exactly, whatever its size (a power past the bits budget by its exponent): a side not read so is no side
  // the route is known to apply at
  const std::expected<XId, math::Error> L = exact.at(exact.size(plan.side), names, math::Powers::open);
  const std::optional<std::optional<math::Integer>> b = L ? exact.two_power(*L) : std::nullopt;
  if (!b || !*b) {
    const std::string side = exact.context().text(plan.side);
    const auto parameter = exact.context().as_symbol(plan.side);
    const bool selectable = parameter && exact.context().data(*parameter).kind == math::SymbolKind::param;
    return MissingPrice::forPremise(
        b ? math::Truth::no : math::Truth::unknown,
        std::format("the construction needs {} to be a power of two (here {})", side,
                    L ? exact.text(*L) : L.error().message),
        selectable && plan.weights.empty()
            ? std::format("A construction whose alpha equals the norm applies when {} is a power of two.", side)
            : "");
  }
  const std::expected<FourierStencil, MissingPrice> atSize = planIfApplicableAt(exact, plan, names);
  return atSize.has_value() ? std::nullopt : std::optional(atSize.error());
}

// No diagonalization where the energies cannot be made: more cosines than the expressions' budget holds, or a sign
// not decided exactly. Nothing is written then, and the diagonalization's α stays open there.
std::optional<std::string> FourierEnergyOperands::refusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                          const math::Names &names) const {
  const std::expected<math::Integer, math::Error> side = exact.count(exact.size(plan.side), names);
  if (!side.has_value()) { // a side past the bits budget: its L² momenta are no sum to make
    return std::format("the diagonalization's side is past the {} limit: {}", math::knobName(math::Knob::number_bits),
                       side.error().message);
  }
  if (math::popcount(*side) != 1) {
    return std::nullopt; // missingPrice's
  }
  const math::Integer cosines = *side * *side * math::Integer(static_cast<std::int64_t>(plan.terms.size()));
  // The energy table retains L² entries; its allocation and bit reversals are outside exact arithmetic's meter.
  const std::uint64_t nodes = exact.context().budget().construction_plan_size;
  const std::optional<std::uint64_t> small = side->as_natural_at_most(nodes); // within the nodes as its cosines are
  if (!cosines.as_natural_at_most(nodes) || !small) {
    return select::NotFinished::forPlanSize("diagonalization", math::count_of(cosines), nodes).adviceForReport();
  }
  const std::expected<FourierStencil, MissingPrice> atSize = planIfApplicableAt(exact, plan, names);
  if (!atSize.has_value()) {
    return atSize.error().reason();
  }
  const auto all = energiesOf(exact, queries, *this, *atSize, *small);
  return all.has_value() ? std::nullopt : std::optional(all.error());
}

// The bound is given wherever the sum has a closed form (DiagonalizationClosed.cpp), at any side; elsewhere wherever
// the circuit's energies can be made.
std::optional<std::string> FourierEnergyOperands::foundRefusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                               const math::Names &names) const {
  const std::expected<FourierStencil, MissingPrice> atSize = planIfApplicableAt(exact, plan, names);
  if (!atSize.has_value()) {
    return atSize.error().reason();
  }
  const std::expected<XId, math::Error> side = exact.at(exact.size(plan.side), names, math::Powers::open);
  if (side.has_value() && closedAt(exact, *atSize, *side).has_value()) {
    return std::nullopt;
  }
  return refusal(exact, queries, names);
}

// Σ_k |ε(k)| exactly, an exact expression: in closed form where the stencil has one (the zero set a union of lines),
// else the sum of the energies' absolute values, which fold into a few cosines
mlir::LogicalResult FourierEnergyOperands::foundBound(LowerContext &lx, math::Names &bounds) const {
  if (bounds.found.contains(found)) {
    return mlir::success();
  }
  math::ExactExprs &x = lx.exact;
  const std::expected<FourierStencil, MissingPrice> atSize = planIfApplicableAt(x, plan, lx.names);
  if (!atSize.has_value()) { // missingPrice's: a size with no values is given no bound
    return reportInternalError(lx.queries.terms().here(), "finding the diagonalization's bound",
                               math::internal_error(atSize.error().reason()).error(), lx.model, {&lx.names, 1});
  }
  // in closed form at any side (L read by its exponent), else the momenta's sum at a side that is a number
  if (const std::expected<XId, math::Error> L = x.at(x.size(plan.side), lx.names, math::Powers::open); L.has_value()) {
    if (const std::optional<XId> closed = closedAt(x, *atSize, *L)) {
      bounds.found.emplace(found, *closed);
      return mlir::success();
    }
  }
  MARBLE_CHECK(sideCount, countAt(lx, x.size(plan.side), "the diagonalization's side"));
  MARBLE_CHECK(side, indexOf(lx, *sideCount, "the diagonalization's side"));
  const auto all = energiesOf(x, lx.queries, *this, *atSize, *side);
  if (!all.has_value()) {
    return mlir::emitError(lx.queries.terms().here()) << all.error();
  }
  std::vector<XId> moduli{x.number(math::Rational(0))};
  for (const Energy &e : **all) {
    moduli.push_back(e.weight);
  }
  bounds.found.emplace(found, x.add(moduli));
  return mlir::success();
}

namespace {
thread_local std::uint64_t made = 0;
} // namespace

std::uint64_t energiesMade() { return made; }

DiagonalizationEnergies::Made energiesOf(math::ExactExprs &x, const normalize::Queries &queries,
                                         const FourierEnergyOperands &data, const FourierStencil &atSize,
                                         std::uint64_t side) {
  std::pair<std::uint64_t, std::vector<XId>> key{side, {}};
  key.second.reserve(atSize.terms.size());
  for (const DiagonalizationTerm &t : atSize.terms) {
    key.second.push_back(t.h);
  }
  if (const auto found = data.energies->atTarget.find(key); found != data.energies->atTarget.end()) {
    return found->second;
  }
  ++made;
  std::expected<std::vector<Energy>, std::string> all = energies(x, atSize, side);
  if (queries.checkCut()) { // the scope's budget ran out meanwhile: its decisions are not the answer
    return std::unexpected("a budget ran out while the energies were made");
  }
  DiagonalizationEnergies::Made out =
      all.has_value() ? DiagonalizationEnergies::Made(std::make_shared<const std::vector<Energy>>(*std::move(all)))
                      : DiagonalizationEnergies::Made(std::unexpected(std::move(all.error())));
  return data.energies->atTarget.emplace(std::move(key), std::move(out)).first->second;
}

std::expected<FourierStencil, MissingPrice> planIfApplicableAt(math::ExactExprs &x, const FourierStencil &plan,
                                                               const math::Names &names) {
  if (plan.weights.empty()) {
    return plan;
  }
  std::vector<XId> values;
  values.reserve(plan.weights.size());
  for (const DiagonalizationWeight &productWeight : plan.weights) {
    const std::optional<math::Rational> value = weightIfConstantAt(x, productWeight.weight, productWeight.slots, names);
    if (!value) {
      return std::unexpected(
          MissingPrice::unknown("could not establish that the weight has one value over its indices at this size"));
    }
    values.push_back(x.number(*value));
  }
  FourierStencil out = plan;
  for (DiagonalizationTerm &t : out.terms) {
    if (t.whichWeight) {
      t.h = x.mul(t.h, values[*t.whichWeight]);
    }
  }
  const bool nonzero =
      std::ranges::any_of(out.terms, [&](const DiagonalizationTerm &t) { return x.is_zero(t.h) != math::Truth::yes; });
  const math::Truth symmetric = nonzero ? stencilIsSymmetric(x, out.terms) : math::Truth::no;
  if (symmetric != math::Truth::yes) {
    return std::unexpected(*MissingPrice::forPremise(
        symmetric, !nonzero                       ? "the stencil is zero at this size"
                   : symmetric == math::Truth::no ? "the stencil has no matching mirror term at this size"
                                                  : "could not establish stencil symmetry at this size"));
  }
  return out;
}

std::expected<std::vector<Energy>, std::string> energies(math::ExactExprs &x, const FourierStencil &plan,
                                                         std::uint64_t side) {
  const auto bits = static_cast<unsigned>(std::countr_zero(side));
  const auto reversed = [&](std::uint64_t v) {
    std::uint64_t out = 0;
    for (unsigned k = 0; k < bits; ++k) {
      out |= ((v >> k) & std::uint64_t{1}) << (bits - 1 - k);
    }
    return out;
  };
  const auto l = static_cast<std::int64_t>(side);
  const XId zero = x.number(math::Rational(0));
  std::vector<Energy> out;
  out.reserve(side * side);
  for (std::uint64_t i = 0; i < side; ++i) {
    for (std::uint64_t j = 0; j < side; ++j) {
      const auto a = static_cast<std::int64_t>(reversed(i));
      const auto c = static_cast<std::int64_t>(reversed(j));
      std::vector<XId> terms;
      terms.reserve(plan.terms.size());
      for (const DiagonalizationTerm &t : plan.terms) {
        // the turn k/L, 2πk/L the angle: the offsets reduced first, so that nothing overflows (the side is below 2^31)
        const std::int64_t k = (((a * (((t.dx % l) + l) % l)) + (c * (((t.dy % l) + l) % l))) % l);
        const XId angle = x.mul(x.number(*math::Rational::fraction(math::Integer(2 * k), math::Integer(l))), x.pi());
        terms.push_back(x.mul(t.h, x.cos(angle)));
      }
      const XId e = x.add(terms);
      if (x.is_zero(e) == math::Truth::yes) { // an exact zero by its exact form; a ball alone never decides it
        out.push_back(Energy{.weight = zero, .positive = false});
        continue;
      }
      const math::Truth above = x.less(zero, e);
      const math::Truth below = above == math::Truth::no ? x.less(e, zero) : math::Truth::no;
      if (above == math::Truth::unknown || below == math::Truth::unknown) {
        return std::unexpected("cannot decide the sign of a momentum's energy ε(k) = " + x.text(e) +
                               ": no diagonalization is written");
      }
      if (above == math::Truth::yes) {
        out.push_back(Energy{.weight = e, .positive = true});
        continue;
      }
      for (XId &t : terms) {
        t = x.neg(t);
      }
      out.push_back(Energy{.weight = x.add(terms), .positive = false});
    }
  }
  return out;
}

} // namespace marble::construct
