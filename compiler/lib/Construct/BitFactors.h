#pragma once

// A comprehension on one register read as a product over the register's bits (BitFactors.cpp; the product over bits,
// BitProductTerms.cpp, builds it): each factor of its entry closed, or a function of bit k of the row x and bit k of
// the column y alone, and the bits' 2 × 2 matrices (BitMatrix.h) its tensor factors.

#include <array>
#include <optional>
#include <vector>

#include "Construct/Construction.h"

namespace marble::construct {

// One bit's 2 × 2 matrix: q[2a + b] its entry at row bit a and column bit b, closed values.
using BitTable = std::array<math::XId, 4>;
// The four bit pairs (a, b), in BitTable's order.
inline constexpr std::array<std::pair<std::int64_t, std::int64_t>, 4> kBitPairs{{{0, 0}, {0, 1}, {1, 0}, {1, 1}}};

// The place k where e is bit k of the free variable v, in any of the language's spellings (BitAtoms.cpp): (v >> k) & 1,
// (v >> k) mod 2 or (v div 2^k) mod 2 for an integer k (v >> k is v div 2^k, and & 1 is mod 2; x div 2^(1/2) is none),
// k the literal 0 for v & 1 and v mod 2, and m for a literal divisor 2^m; nullopt where e is none. A place is an
// integer, not decided natural: its reader decides that.
mlir::FailureOr<std::optional<math::ExprId>> bitOf(MatchContext &cx, math::ExprId e, const std::string &v);
// The place a where e is v shifted down by a, the free variable v: v >> a, v div 2^a for an integer a, v div 2^m for a
// literal divisor, the literal 0 for v itself; nullopt where e is none (bitOf's and the Walsh window's operand).
mlir::FailureOr<std::optional<math::ExprId>> shiftOf(MatchContext &cx, math::ExprId e, const std::string &v);

// A binder over the bits, a prod or a sum over one axis, read through bit k of x and of y (BitAtoms.cpp): its body at
// the four pairs, closed formulas in BitTable's order, and its extent B; nullopt where the body reads x, y or k
// otherwise (each subformula that reads them must be bit k of one, as (x >> k) & 1, (x >> k) mod 2, (x div 2^k) mod 2
// or by formula equality, or read them only through its parts), or reads any other variable (a family's index).
struct BinderBits {
  std::array<math::ExprId, 4> bodies;
  math::PolyId bits;
};
mlir::FailureOr<std::optional<BinderBits>> binderBits(MatchContext &cx, const normalize::Term &comp,
                                                      const normalize::Env &env, math::ExprId binder);

// The entry c·Π_{k<B} p(x_k, y_k)·Π_{k<w} e(x_k, y_k) on a register of w bits, x_k = bit k of x: c the closed factors'
// product, p the product of the factors over a binder's B bits (a prod, or a sum in the exponent of a power, exp or
// phase), e that of the factors over every bit ([x = y], (−1)^parity of x, y, x & y or x xor y).
struct BitProduct {
  struct Positioned {
    math::Integer position;
    BitTable table;
  };
  std::vector<Positioned> positioned; // a factor referring to one specific bit position
  std::vector<math::ExprId> constants;
  BitTable binders;                 // p: all 1 where no factor is a binder's
  BitTable every;                   // e: all 1 where none is
  std::optional<math::PolyId> bits; // B, every binder's alike; nullopt where none is
  bool readsBits = false;           // a factor other than [x = y] reads the bits
};

// comp's entry so, on one register (its rows' and its columns' shapes one and the same); nullopt where it is not: a
// factor that reads x, y or the binder's k other than through bit k of x and of y (as the canonical forms read
// (x >> k) & 1, (x >> k) mod 2, (x div 2^k) mod 2), binders over different extents, a power of a base not decided
// nonzero (0^(a + b) is not 0^a·0^b), or a factor that reads a family's index.
mlir::FailureOr<std::optional<BitProduct>> bitProductOf(MatchContext &cx, const normalize::Term &comp,
                                                        const normalize::Env &env);

} // namespace marble::construct
