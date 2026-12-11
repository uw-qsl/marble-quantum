// The terms of a phase polynomial at one size: the controlled phases of ⟦phase(P(x), M)·[x = y]⟧
// (PhasePolynomial.h).

#pragma once

#include <cstdint>
#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Integer.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace marble::construct {

// A monomial of P: its exponent in each component, and its coefficient (an integer at the size).
struct PhaseMonomial {
  std::vector<std::uint32_t> exponents;
  math::Integer coefficient;
};

// The polynomial P of a phase(P(x), M) at one size, in the form its arguments carry: its monomials, or, on one
// component, a signed product of factors that each add an offset to x, ±(x + c_1)·…·(x + c_k), kept as written:
// (x + 1)·(x + 2)·(x + 3) is the offsets 1, 2, 3, never the four coefficients of its expansion.
struct PhasePolynomial {
  std::vector<PhaseMonomial> monomials;
  std::vector<math::Integer> factorOffsets; // where not empty, P is the product and `monomials` is empty
  bool productIsNegated = false;
};

// Called with a set of the register's bits, ascending, and its numerator n, 0 < n < |M|; false stops the visits.
using PhaseTermVisitor = llvm::function_ref<bool(llvm::ArrayRef<std::uint32_t>, const math::Integer &)>;

// With each component x_c = Σ_i 2^i·b_(c,i), P is a polynomial in the bits, multilinear since b² = b:
// P = n_∅ + Σ_S n_S·Π_(b ∈ S) b, so that phase(P(x), M) is one phase 2π·n_S/M on each set S (on its last bit, under
// its others). Visits every nonempty set S whose n_S is not 0 mod |M|, once, with n_S mod |M|. A bit is numbered in
// the register: the components in order, each from its lowest bit. The order of the visits: the components in order, a
// component's empty set first, then its sets by ascending bits, a set before the sets that extend it ({0}, {0, 1},
// {0, 1, 2}, {0, 2}, {1}, {1, 2}, {2} on three bits). False past the meter or where `visit` stops.
//
// The work is one of two exact ways, which make the same visits in the same order: the point values where they cost
// fewer modular operations and their charge, made before any of their work, fits in the work left; else the walk.
// - the walk of the sets (forEachPhaseTermBySetWalk), which costs (largest exponent)² a set and holds only its path:
//   the way for a degree below the register's width, where only the sets no larger than the degree have a term;
// - P's values at every point of the register (forEachPhaseTermFromPointValues), which costs P's evaluation a point (a
//   product of k factors k products, a power x^e about 2·log₂ e) and holds one number a point: the way for a
//   polynomial of many factors or large exponents on a small register, linear in the factors and logarithmic in an
//   exponent, where the walk is quadratic in both.
bool forEachPhaseTerm(llvm::ArrayRef<std::uint32_t> widths, const PhasePolynomial &polynomial,
                      const math::Integer &modulus, const math::Context &ctx, PhaseTermVisitor visit);

// The two ways, apart (for the tests of their agreement). The point values need a register of 62 live bits at most;
// false where it has more.
bool forEachPhaseTermBySetWalk(llvm::ArrayRef<std::uint32_t> widths, const PhasePolynomial &polynomial,
                               const math::Integer &modulus, const math::Context &ctx, PhaseTermVisitor visit);
bool forEachPhaseTermFromPointValues(llvm::ArrayRef<std::uint32_t> widths, const PhasePolynomial &polynomial,
                                     const math::Integer &modulus, const math::Context &ctx, PhaseTermVisitor visit);

} // namespace marble::construct
