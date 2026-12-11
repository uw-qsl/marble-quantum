#include "Construct/StepFormsBlocks.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::construct::steps {

using math::Integer;
using math::Rational;

namespace {

// The exchanges, in order, that move the content of unit s to unit target[s], for a permutation of 0 … n − 1: n minus
// its number of cycles of them, the fewest possible, found from the lowest unit up.
std::vector<std::pair<unsigned, unsigned>> exchanges(const std::vector<unsigned> &target) {
  const auto n = static_cast<unsigned>(target.size());
  std::vector<unsigned> content(n); // the content now at each unit, named by its unit at the start
  std::ranges::iota(content, 0U);
  std::vector<std::pair<unsigned, unsigned>> out;
  for (unsigned s = 0; s < n; ++s) {
    while (target[content[s]] != s) {
      const unsigned to = target[content[s]];
      out.emplace_back(s, to);
      std::swap(content[s], content[to]);
    }
  }
  return out;
}

} // namespace

bool acceptsPermute(const StepBuilder &builder, Term node) {
  const auto count = builder.operands(node).size();
  return count > 0 && count % 2 == 0;
}

// Each list is one stretch of one register. The unit is the largest piece that every list's width and place is a
// whole number of: found as a rational multiple of the first list's width, so that the widths may read a size.
mlir::LogicalResult emitPermute(StepBuilder &builder, Term node) {
  math::ExactExprs &x = builder.exact();
  const auto parts = builder.operands(node);
  const std::size_t lists = parts.size() / 2;
  std::vector<std::optional<Span>> spans; // the lists of `from`, then those of `to`; none for a list of no qubits
  for (const Term list : parts) {
    const auto wires = builder.wires(list);
    if (!wires)
      return builder.stop(node, "permute of unresolved qubits");
    if (wires->spans.size() > 1)
      return builder.stop(node, "permute of a list that is not one stretch of a register");
    spans.emplace_back();
    if (wires->spans.empty())
      continue;
    const auto none = x.rational(wires->spans.front().width);
    if (!none || !none->is_zero())
      spans.back() = wires->spans.front();
  }
  std::optional<Span> first;
  for (const auto &span : spans)
    if (!first && span)
      first = span;
  if (!first)
    return mlir::success(); // nothing to move
  // every place and width over the first width, as a rational
  std::vector<std::pair<Rational, Rational>> places; // start, width
  Integer denominators(1);
  for (const auto &stretch : spans) {
    if (!stretch) {
      places.emplace_back(Rational(0), Rational(0));
      continue;
    }
    const Span &span = *stretch;
    if (span.slot != first->slot)
      return builder.stop(node, "permute across registers");
    const auto start = x.rational(x.quotient(span.start, first->width));
    const auto width = x.rational(x.quotient(span.width, first->width));
    if (!start || !width)
      return builder.stop(node, "permute of lists that are not whole pieces of one size");
    places.emplace_back(*start, *width);
    denominators = math::lcm(denominators, math::lcm(start->denominator(), width->denominator()));
  }
  Integer common(0); // the gcd of the numerators over the common denominator
  const auto whole = [&](const Rational &value) {
    return value.numerator() * math::divexact(denominators, value.denominator());
  };
  for (const auto &[start, width] : places)
    common = math::gcd(math::gcd(common, whole(start)), whole(width));
  if (common.is_zero())
    return mlir::success();
  // The pieces are counted in units; their number is a plan size like any other.
  const std::uint64_t mostUnits =
      std::min<std::uint64_t>(x.context().budget().construction_plan_size, std::numeric_limits<unsigned>::max() / 2);
  const auto units = [&](const Rational &value) {
    return math::divexact(whole(value), common).as_natural_at_most(mostUnits);
  };
  std::size_t total = 0;
  std::vector<std::pair<unsigned, unsigned>> pieces; // first unit, units
  for (const auto &[start, width] : places) {
    const auto from = units(start);
    const auto count = units(width);
    if (!from || !count)
      return builder.stop(node, "permute of more pieces than construction_plan_size allows");
    pieces.emplace_back(static_cast<unsigned>(*from), static_cast<unsigned>(*count));
    total = std::max<std::size_t>(total, *from + *count);
  }
  std::vector<unsigned> target(total);
  std::ranges::iota(target, 0U);
  std::vector<bool> moved(total, false);
  std::vector<bool> taken(total, false);
  for (std::size_t list = 0; list < lists; ++list) {
    const auto &[from, count] = pieces[list];
    const auto &[to, landed] = pieces[lists + list];
    if (count != landed)
      return builder.stop(node, "permute of a list onto one of another width");
    for (unsigned k = 0; k < count; ++k) {
      if (moved[from + k] || taken[to + k])
        return builder.stop(node, "permute of lists that overlap");
      moved[from + k] = true;
      taken[to + k] = true;
      target[from + k] = to + k;
    }
  }
  for (std::size_t unit = 0; unit < total; ++unit)
    if (moved[unit] != taken[unit]) // the lists of `to` are the lists of `from` rearranged
      return builder.stop(node, "permute onto qubits that are not the lists' own");
  const Value unit = x.mul(x.number(*Rational::fraction(common, denominators)), first->width);
  const auto piece = [&](unsigned at) {
    return Wires{.spans = {Span{.slot = first->slot,
                                .start = x.mul(x.number(Rational(static_cast<std::int64_t>(at))), unit),
                                .width = unit}}};
  };
  for (const auto &[a, b] : exchanges(target))
    builder.emit(Step{.kind = &swap, .wires = {piece(a), piece(b)}, .source = builder.sourceOf(node)});
  return mlir::success();
}

} // namespace marble::construct::steps
