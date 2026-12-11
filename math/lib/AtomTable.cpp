// The atom table (AtomTable.h): each kind's ends, from its definition (Denotation.cpp has the values).
//   div(a, m), m >= 1:   (a - m + 1) / m <= t <= a / m, rounded to integers where the quotient is an integer-valued
//                        polynomial plus a constant; else m t between a - m + 1 and a (scaled)
//   mod(a, m), m >= 1:   0 <= t <= m - 1
//   div(a, m), mod(a, m), a, m >= 0:  0 <= t <= a (weak: a div 0 is 0 and a mod 0 is a)
//   parity(a):           0 <= t <= 1
//   lookup[u](i...):     between the least and the greatest of u's entries, all constants, and 0 too unless every
//                        index is decided inside u's shape (a lookup outside is 0)
//   pow(c, e), c >= 0:   t >= 0 (c^e for e >= 0, else 0, or 1 for c = 1); t >= 1 for c >= 1 and e >= 0, and
//                        t >= 1 + e for c >= 2 and e >= 0 (2^e >= 1 + e)
//   shl(a, k), shr(a, k), a >= 0:   t >= 0; and t <= a for a right shift by k >= 0 (a left one by k <= 0)
//   and(a, b), a, b >= 0:  0 <= t <= the smaller decided, else (a + b) / 2;   xor(a, b), a, b >= 0:  0 <= t <= a + b
//   isum[...](b), iprod[...](b), b >= 0:  t >= 0
//   inv(q), q >= 0:      t >= 0 (1/q for q != 0, 0 at q = 0); t <= 1 for q >= 1 (1/q is antitone on q >= 1, and q >= 1
//                        is the argument's range, decided as every side condition is)
//   a variable:          0 <= t, and t <= its axis' extent - 1 where the scope gives a free one's extent

#include "AtomTable.h"

#include <algorithm>

#include "AtomEntries.h"
#include "Evaluator.h"
#include "Predicates.h"
#include "Store.h"

namespace marble::math::detail {

Step<bool> naturals(const Asking &a, std::span<const PolyId> operands) {
  for (const PolyId operand : operands) {
    MARBLE_CO_TRY(nonneg, (co_await at_least(a, operand, kZero)));
    if (!nonneg) {
      co_return false;
    }
  }
  co_return true;
}

namespace {

Step<std::optional<PolyId>> pow_end(const Asking &a, const Symbol &t, End end) {
  if (end == End::high) {
    co_return std::nullopt;
  }
  const PolyId base = t.args[0];
  const PolyId exponent = t.args[1];
  MARBLE_CO_TRY(natural, (co_await at_least(a, base, kZero)));
  if (!natural) {
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(unit, (co_await at_least(a, base, constant(a.ctx, 1))));
  bool counted = false; // the exponent at least 0, so pow is c^e
  if (unit) {
    MARBLE_CO_ASSIGN_OR_RETURN(counted, (co_await at_least(a, exponent, kZero)));
  }
  if (!counted) {
    co_return kZero;
  }
  MARBLE_CO_TRY(growth, (co_await at_least(a, base, constant(a.ctx, 2))));
  co_return growth ? add_within(a.ctx, exponent, constant(a.ctx, 1), &a.meter) : constant(a.ctx, 1);
}

// inv(q) = 1/q with 1/0 = 0: at least 0 where q is, at most 1 where q is at least 1 (the end of the monotone atom 1/x
// at the least value the argument is proved to have).
Step<std::optional<PolyId>> inv_end(const Asking &a, const Symbol &t, End end) {
  const PolyId q = t.args[0];
  MARBLE_CO_TRY(natural, (co_await at_least(a, q, kZero)));
  if (!natural) {
    co_return std::nullopt;
  }
  if (end == End::low) {
    co_return kZero;
  }
  MARBLE_CO_TRY(unit, (co_await at_least(a, q, constant(a.ctx, 1))));
  co_return unit ? std::optional(constant(a.ctx, 1)) : std::nullopt;
}

Step<std::optional<PolyId>> shift_end(const Asking &a, const Symbol &t, End end) {
  MARBLE_CO_TRY(operand, (co_await at_least(a, t.args[0], kZero)));
  if (!operand) {
    co_return std::nullopt;
  }
  if (end == End::low) {
    co_return kZero;
  }
  MARBLE_CO_TRY(right,
                (co_await (t.op == OpaqueOp::shr ? at_least(a, t.args[1], kZero) : at_least(a, kZero, t.args[1]))));
  co_return right ? std::optional(t.args[0]) : std::nullopt;
}

// and(a, b) is at most each operand: the one decided the smaller, else their mean (min(a, b) <= (a + b) / 2). The mean
// bound says a + b - 2 and(a, b) >= 0, which holds because that difference is xor(a, b).
Step<std::optional<PolyId>> bitwise_end(const Asking &a, const Symbol &t, End end) {
  MARBLE_CO_TRY(holds, (co_await visit(&naturals, a, t.args)));
  if (!holds) {
    co_return std::nullopt;
  }
  if (end == End::low) {
    co_return kZero;
  }
  if (t.op == OpaqueOp::xor_) {
    co_return add_within(a.ctx, t.args[0], t.args[1], &a.meter);
  }
  for (const auto [smaller, other] : {std::pair(t.args[0], t.args[1]), std::pair(t.args[1], t.args[0])}) {
    MARBLE_CO_TRY(decided, (co_await at_least(a, other, smaller)));
    if (decided) {
      co_return smaller;
    }
  }
  MARBLE_CO_TRY(both, add_within(a.ctx, t.args[0], t.args[1], &a.meter));
  co_return scale(a.ctx, both, *Rational::fraction(Integer(1), Integer(2)), &a.meter);
}

// A variable is a natural (its type is a product of Ranges), and a free one is below its axis' extent where the scope
// gives it (a bound one's extent is its binder's).
std::expected<std::optional<PolyId>, Error> variable_end(const Asking &a, SymbolId s, const Symbol &t, End end) {
  if (end == End::low) {
    return kZero;
  }
  if (a.ctx.store().symbols[s.value()].free_bound != 0) {
    return std::nullopt;
  }
  const Scope::Variable *bound = a.scope.find(t.name);
  const std::optional<std::size_t> axis = bound != nullptr ? component(t, bound->extents.size()) : std::nullopt;
  if (!axis.has_value()) {
    return std::nullopt;
  }
  return sub_within(a.ctx, bound->extents[*axis], constant(a.ctx, 1), &a.meter);
}

// An entry with an end only.
std::expected<Ends, Error> only(std::expected<std::optional<PolyId>, Error> end) {
  return std::move(end).transform([](std::optional<PolyId> b) { return Ends{.exact = b}; });
}

} // namespace

bool bounded(const Context &ctx, SymbolId t) {
  const Symbol &data = ctx.data(t);
  if (data.kind != SymbolKind::opaque) {
    return data.kind == SymbolKind::var;
  }
  switch (data.op) {
  case OpaqueOp::div:
  case OpaqueOp::mod:
  case OpaqueOp::parity:
  case OpaqueOp::lookup:
  case OpaqueOp::pow:
  case OpaqueOp::shl:
  case OpaqueOp::shr:
  case OpaqueOp::and_:
  case OpaqueOp::xor_:
  case OpaqueOp::isum:
  case OpaqueOp::iprod:
  case OpaqueOp::inv:
    return true;
  case OpaqueOp::floor:
  case OpaqueOp::value:
  case OpaqueOp::im:
  case OpaqueOp::pi:
  case OpaqueOp::exp:
  case OpaqueOp::log:
  case OpaqueOp::sqrt:
  case OpaqueOp::conj:
  case OpaqueOp::eq:
  case OpaqueOp::lt:
  case OpaqueOp::slookup:
  case OpaqueOp::spow:
    return false; // no entry: a sum's or a scalar's facts would need entries of their own
  }
  return false; // a value that is not an enumerator
}

Step<Ends> ends(const Asking &asking, SymbolId t, End end, bool weak) {
  const Symbol &data = asking.ctx.data(t); // the arena never moves what it holds (Store.h)
  if (data.kind == SymbolKind::var) {
    co_return only(variable_end(asking, t, data, end));
  }
  const OpaqueOp op = data.op;
  if (op == OpaqueOp::div || op == OpaqueOp::mod) {
    Ends out;
    if (op == OpaqueOp::div) {
      MARBLE_CO_ASSIGN_OR_RETURN(out, (co_await visit(&div_ends, asking, data, end)));
    } else {
      MARBLE_CO_ASSIGN_OR_RETURN(out.exact, (co_await visit(&mod_end, asking, data, end)));
    }
    out.offers_weak = true;
    if (weak) {
      MARBLE_CO_ASSIGN_OR_RETURN(out.weak, (co_await visit(&weak_end, asking, data, end)));
    }
    co_return out;
  }
  if (op == OpaqueOp::parity) {
    co_return Ends{.exact = end == End::low ? kZero : constant(asking.ctx, 1)};
  }
  if (op == OpaqueOp::lookup) {
    co_return only(co_await visit(&lookup_end, asking, data, end));
  }
  if (op == OpaqueOp::pow) {
    co_return only(co_await visit(&pow_end, asking, data, end));
  }
  if (op == OpaqueOp::inv) {
    co_return only(co_await visit(&inv_end, asking, data, end));
  }
  if (op == OpaqueOp::shl || op == OpaqueOp::shr) {
    co_return only(co_await visit(&shift_end, asking, data, end));
  }
  if (op == OpaqueOp::and_ || op == OpaqueOp::xor_) {
    co_return only(co_await visit(&bitwise_end, asking, data, end));
  }
  if ((op != OpaqueOp::isum && op != OpaqueOp::iprod) || end == End::high) {
    co_return Ends{};
  }
  // isum and iprod of a body at least 0 (its bound variable a natural): at least 0, an empty one 0 or 1
  MARBLE_CO_TRY(body, (co_await at_least(asking, data.args.back(), kZero)));
  co_return Ends{.exact = body ? std::optional(kZero) : std::nullopt};
}

} // namespace marble::math::detail
