#pragma once

// Typed ids of the values a Context owns. An id is valid as long as its Context lives and is
// never reused within it. Ids compare only for equality: no order, output or decision depends on them,
// so they define no operator<.

#include <cstdint>

namespace marble::math {

template <class Tag> class Id {
public:
  constexpr Id() = default;
  constexpr explicit Id(std::uint32_t value) : value_(value) {}

  [[nodiscard]] constexpr std::uint32_t value() const { return value_; }
  friend constexpr bool operator==(Id a, Id b) = default;

private:
  std::uint32_t value_ = 0;
};

struct SymbolTag;
struct MonomialTag;
struct PolyTag;
struct FormulaTag;
using SymbolId = Id<SymbolTag>;
using MonomialId = Id<MonomialTag>;
using PolyId = Id<PolyTag>;
using ExprId = Id<FormulaTag>; // a formula tree (Formula.h)

} // namespace marble::math
