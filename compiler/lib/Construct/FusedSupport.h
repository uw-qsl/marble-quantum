#pragma once

// The general fused sum's support (FusedCore.h): the tuples of basis places a side's summands reach, the core's
// scales there, and the compression of a support's codes onto 0..m − 1 by multi-controlled X's.

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "Construct/FusedSides.h"

namespace marble::construct {

// X on `bit` of a register, controlled on every other bit holding `at`'s: the transposition of `at` and at ⊕ 2^bit.
struct Flip {
  std::uint64_t at = 0;
  unsigned bit = 0;
  friend bool operator==(const Flip &, const Flip &) = default;
};

// The flips taking codes[i] (distinct, increasing) to i on a `width`-bit register: its missing bits set first, then
// its extra ones cleared, so that every code it passes is above i and no placed code moves.
std::vector<Flip> compression(const std::vector<std::uint64_t> &codes, unsigned width);
void flip(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> reg, const Flip &f);

// A side's places: per component its bit offset (the last component lowest) and width.
struct Layout {
  std::vector<unsigned> offset;
  std::vector<unsigned> width;
  explicit Layout(const std::vector<math::Integer> &extents);
  [[nodiscard]] std::size_t place(std::uint64_t code, std::size_t c) const;
};

// Per summand, the codes of the tuples of places where its coefficients' product Π_c μ is nonzero, and that product;
// nullopt past `budget` entries in all.
using Entries = std::vector<std::pair<std::uint64_t, math::Rational>>;
std::optional<std::vector<Entries>> entriesOf(const Side &side, const std::vector<Basis> &bases, const Layout &layout,
                                              const MatchContext &cx);
// Π_c ‖g_{c, place}‖² at a tuple's code, its work charged to `ctx`'s meter; nullopt where the meter refuses it.
std::optional<math::Rational> squareAt(std::uint64_t code, const std::vector<Basis> &bases, const Layout &layout,
                                       const math::Context &ctx);

} // namespace marble::construct
