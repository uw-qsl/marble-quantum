#pragma once

// The lookup part of a map, e.g. y <- y + offsets[z] mod M. Both the lemma and writer read its
// activity and phase order; the equality chain is gone before the register adder starts.

#include <optional>
#include <span>
#include <vector>

#include "marble/math/ExactExpr.h"

namespace marble::construct::lookup_map {

enum class Phase : std::uint8_t { allocateAddend, lookup, addRegister, addPerValue };

struct Entry {
  math::XId value; // already reduced to the addition's modulus
  math::XId active;
  math::XId equalityTemporaries; // zero when this entry is inactive
};

struct ConstructionPlan {
  math::XId additionWidth;
  math::XId active; // a zero-width destination has neither operations nor scratch
  math::XId indexHasBits;
  math::XId lookupTemporaries;
  std::optional<math::XId> modulus; // absent for addition mod 2^additionWidth
  math::XId modularAddition;        // the modular gadget runs only off powers of two
  std::vector<Entry> entries;

  // The per-value alternative holds its equality chain around each constant adder. The lookup alternative
  // keeps the addend register, but all scratch belongs to one phase only, including under outer controls.
  [[nodiscard]] std::span<const Phase> phases(bool perValue) const;
};

// The plan on the domain of `expressions`' context, the request's: each of its indicators (active, indexHasBits,
// modularAddition, an entry's activity) that the domain decides is the number 1 or 0, and only the others are
// symbolic, so the lemma's formulas read what the compilation knows.
ConstructionPlan plan(math::ExactExprs &expressions, math::XId additionWidth, math::XId indexWidth,
                      std::optional<math::XId> modulus, std::span<const math::XId> values);

} // namespace marble::construct::lookup_map
