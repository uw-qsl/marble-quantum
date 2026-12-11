#pragma once

// The atom table's entries for div and mod (AtomDivision.cpp) and lookups (AtomLookup.cpp), and what every entry asks
// with (AtomTable.cpp).
// Internal to math/lib.

#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <utility>

#include "AtomTable.h"

namespace marble::math::detail {

inline const PolyId kZero(0);

inline PolyId constant(Context &ctx, std::int64_t k) { return ctx.constant(Rational(k)); }

// p >= q, proved as the step that asks can: a request (ChildRequest, TraversalFrame.h) for the proof of p - q >= 0,
// whose error, where p - q cannot be built, is known at once.
inline auto at_least(const Asking &a, PolyId p, PolyId q) {
  std::optional<std::expected<bool, Error>> known;
  PolyId d;
  if (std::expected<PolyId, Error> difference = sub_within(a.ctx, p, q, &a.meter); !difference.has_value()) {
    known = std::unexpected(std::move(difference).error());
  } else {
    d = *difference;
  }
  return ChildRequest{.known = std::move(known), .make = [&a, d] { return a.prove(d); }, .take = std::identity{}};
}
// Every operand >= 0: the side condition of the bitwise and shift entries and of the weak ends.
Step<bool> naturals(const Asking &a, std::span<const PolyId> operands);

// div(a, m)'s ends, exact and scaled, for m >= 1; mod(a, m)'s, for m >= 1; and the weak ends of both, for a, m >= 0.
Step<Ends> div_ends(const Asking &a, const Symbol &t, End end);
Step<std::optional<PolyId>> mod_end(const Asking &a, const Symbol &t, End end);
Step<std::optional<PolyId>> weak_end(const Asking &a, const Symbol &t, End end);
// lookup[u](i...)'s end (AtomLookup.cpp).
Step<std::optional<PolyId>> lookup_end(const Asking &a, const Symbol &t, End end);

} // namespace marble::math::detail
