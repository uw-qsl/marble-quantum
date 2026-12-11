#pragma once

// Vectors of numbers (a register's values at its codes, a basis's vectors): their inner product, their squared norm,
// their conjugate, whether every entry is real, and whether a vector is one phase times a real vector. Over exact
// values the inner product is the Hermitian one, conjugate-linear in its first vector, which norms and orthogonality
// over the complex numbers need: ⟨(1, i), (1, i)⟩ = 2, where Σ a_k·b_k is 0, and (1, i/2, 1) has the squared norm 9/4,
// not 1 − 1/4 + 1. Over the integers and the rationals the two products are one.
//
// Every operation charges its work to the context's meter where it does it: each entry it visits, and the arithmetic
// of the numbers it multiplies and adds by their sizes (Cost.h). Over exact values a refusal stays on the meter, as
// ExactExprs's building does (the next charge returns it); over the integers and the rationals it is returned, before
// the step it refuses.

#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::math {

// ⟨a, b⟩ = Σ_k conj(a_k)·b_k, a and b of one size. An entry of a decided real is its own conjugate, so that for a
// real a the sum is Σ a_k·b_k as built, node for node.
XId inner_product(ExactExprs &x, std::span<const XId> a, std::span<const XId> b);
// ‖a‖² = ⟨a, a⟩, built as Σ |a_k|·|a_k| so that it is at least 0 by its form; an entry decided real as a_k·a_k, so
// that a real vector's is Σ a_k·a_k as built, node for node.
XId squared_norm(ExactExprs &x, std::span<const XId> a);
// The entries' conjugates, an entry decided real itself.
std::vector<XId> conj(ExactExprs &x, std::span<const XId> a);
// Whether every entry is real: yes where each is decided real, no where one is decided not real, else unknown.
Truth is_real(ExactExprs &x, std::span<const XId> a);

// a = phase·direction: |phase| = 1 and every entry of direction real, each built as the real part of conj(phase)·a_k
// (a real form of that value). i·(1, 1/2, 1) is i times (1, 1/2, 1).
struct PhaseTimesReal {
  XId phase;
  std::vector<XId> direction;
};
// a as one phase times a real vector: the phase a_k/|a_k| of a's first entry not decided 0, where every
// conj(phase)·a_j is decided real and its parts are read; nullopt otherwise (no such phase, or one of those decisions
// or readings not made). (1 + i)·(1, −2) has the phase (1 + i)/√2 and the direction (√2, −2√2), a real vector the
// sign of its first entry that is not 0; (1, i/2, 1) has none.
std::optional<PhaseTimesReal> as_phase_times_real(ExactExprs &x, std::span<const XId> a);

// Σ_k a_k·b_k over the integers and over the rationals, a and b of one size, a zero entry of either skipped; the
// refusal of the meter in force where it refuses a step (`what` names the work).
std::expected<Integer, Error> inner_product(const Context &ctx, std::span<const Integer> a, std::span<const Integer> b,
                                            std::string_view what);
std::expected<Rational, Error> inner_product(const Context &ctx, std::span<const Rational> a,
                                             std::span<const Rational> b, std::string_view what);
// Σ_k a_k² over the rationals, charged and refused as inner_product.
std::expected<Rational, Error> squared_norm(const Context &ctx, std::span<const Rational> a, std::string_view what);

} // namespace marble::math
