#pragma once

// The diagonal of a function of a small register: ⟦c·h(k(x))·[x = y]⟧, where k(x) gathers parameter-free components of
// x and families' indices, beside a few bits of x or a residue of x. With k on its own register, what remains is a
// diagonal on a small parameter-free shape.

#include <string>
#include <vector>

#include "Construct/ChildCircuit.h"

namespace marble::construct {

// A component of the small register read whole: a component of x (`family` empty) or of a family's index, over a
// parameter-free extent.
struct Whole {
  std::string family;
  std::size_t component = 0;
  friend bool operator==(const Whole &, const Whole &) = default;
};

// The register k reads: its whole components, the first highest, then its part, of x's component `part`: x's own bits
// there at `places` (the part's bit i at places[i]), the low m bits for a residue mod 2^m, or, with `modulus` past 0,
// (coefficient·x + offset) mod M computed into fresh qubits.
struct CoordinateRegister {
  ShapeType shape; // x's
  std::vector<Whole> wholes;
  std::optional<std::size_t> part;
  std::vector<math::XId> places;
  std::uint64_t lowBits = 0;
  math::Integer modulus{0};
  math::Integer coefficient{0};
  math::Integer offset{0};
  friend bool operator==(const CoordinateRegister &, const CoordinateRegister &) = default;
};

// comp's weight read through a small register: its closed factors; the diagonal ⟦h(p)·[p = q]⟧ on the register's
// parameter-free shape, h the weight with each read replaced by p's component; the part's extent N; the register; a
// word naming it in the realization. nullopt where the weight reads a variable otherwise, two parametric extents, a
// family's index over a parametric extent, or nothing parametric and no family's index (the table class's).
struct RegisterRead {
  std::vector<math::ExprId> constants;
  normalize::Term small;
  std::optional<math::PolyId> extent;
  CoordinateRegister reg;
  std::string detail;
};
mlir::FailureOr<std::optional<RegisterRead>> registerOf(MatchContext &cx, const normalize::Term &comp,
                                                        const normalize::Env &env);
// Reads the part, of the variable v over `extent`: x's bits at closed places, its low m bits under residues mod 2^m
// (with bits at numeric places below them), or one computed residue mod M not a power of 2. Each read in t and its
// image in pv (the small register's part) go into `replaced`, the register's shape into `out`. Returns the part's
// number of values (2^bits, or M for a computed one); nullopt where it is not read so.
mlir::FailureOr<std::optional<math::Integer>> partOf(MatchContext &cx, const normalize::Term &comp,
                                                     const normalize::Env &scope, math::ExprId t, const std::string &v,
                                                     math::PolyId extent, math::ExprId pv, RegisterRead &out,
                                                     std::vector<std::pair<math::ExprId, math::ExprId>> &replaced);

} // namespace marble::construct
