// Opaque operations, folded where they are polynomials: constant arguments by the denotation, a constant past any
// number mod a constant by its residue (Residues.h), div and mod by a constant where the quotient is exact, div where
// its dividend is within one period, shifts by an amount of decided sign, and's and xor's identities (a & a, a & 0,
// a xor a, a xor 0), and powers by the one rule for an index power; else a symbol, its arguments checked for their
// sorts (Symbols.cpp makes the names).

#include <algorithm>
#include <array>
#include <format>
#include <string>

#include "IntegerTerms.h"
#include "Monomials.h"
#include "Predicates.h"
#include "Residues.h"
#include "Store.h"
#include "marble/math/Decide.h"
#include "marble/math/Denotation.h"

namespace marble::math::detail {
namespace {

std::size_t arity(OpaqueOp op) {
  switch (op) {
  case OpaqueOp::value:
  case OpaqueOp::im:
  case OpaqueOp::pi:
    return 0;
  case OpaqueOp::parity:
  case OpaqueOp::floor:
  case OpaqueOp::exp:
  case OpaqueOp::log:
  case OpaqueOp::sqrt:
  case OpaqueOp::conj:
  case OpaqueOp::inv:
  case OpaqueOp::eq:
  case OpaqueOp::lt:
    return 1;
  case OpaqueOp::mod:
  case OpaqueOp::div:
  case OpaqueOp::xor_:
  case OpaqueOp::and_:
  case OpaqueOp::shr:
  case OpaqueOp::shl:
  case OpaqueOp::pow:
  case OpaqueOp::spow:
    return 2;
  case OpaqueOp::lookup:
  case OpaqueOp::slookup:
  case OpaqueOp::isum:
  case OpaqueOp::iprod:
    return 0; // variadic
  }
  return 0; // a value outside the enumerators
}
// a / m where it is an integer at every point, else nullopt: div(a, m) is then a / m and mod(a, m) is 0. It is one
// where m divides each coefficient's numerator in a's integer form (integer_terms: integer atoms, each prime's power
// with the valuation decided an integer moved into it), a being an index value (opaque_within requires it of every
// argument): a coefficient's denominator is then prime to m, so m divides a times their lcm, and a. The stored
// coefficients would not do, since a prime's power can be a fraction where its coefficient makes the term an integer:
// 2^((n - 1)(m - 1)) is 2 * 2^(mn - m - n), 1/2 * 2 at n = m = 1, so its div by 2 there is 0, not 1/2. Else where
// a / m is an integer by its form: 2^n / 2 on n >= 1. Its coefficients are fractions: 3 * 2^(n - 1) div 3 is 2^n / 2,
// not 2^n. The divisions are charged before they run: past the budget it refuses rather than leave div(a, m) a
// symbol, which would make the canonical form depend on the budget.
std::expected<std::optional<PolyId>, Error> exact_quotient(Context &ctx, PolyId a, const Integer &m,
                                                           detail::Meter &meter) {
  const std::span<const Term> terms = ctx.terms(a);
  SaturatingCount ops(0);
  for (const Term &term : terms) { // a test of divisibility and a division a term
    ops = ops + (detail::division_ops(detail::limbs(term.coefficient.numerator_bits()), detail::limbs(m.bits())) * 2);
  }
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(ops, "a division"));
  MARBLE_TRY(inverse, Rational::fraction(Integer(1), m)); // m != 0
  std::vector<Term> out;
  out.reserve(terms.size());
  for (const Term &term : terms) {
    out.push_back(Term{.coefficient = term.coefficient * inverse, .monomial = term.monomial});
  }
  MARBLE_TRY(integers, detail::integer_terms(ctx, terms, meter));
  if (!integers.has_value() || !std::ranges::all_of(*integers, [&](const detail::IntegerTerm &term) {
        return divides(m, term.coefficient.numerator());
      })) {
    MARBLE_TRY(integer, detail::integer_everywhere(ctx, out, meter));
    if (!integer) {
      return std::nullopt;
    }
  }
  std::expected<PolyId, Error> indexed = detail::index_form(ctx, out, meter); // each power's exponent decided >= 0
  if (!indexed.has_value() && indexed.error().code == ErrorCode::domain) {
    return std::nullopt; // not exact in a form the index reader takes: div stays the operation
  }
  return indexed;
}

// x shifted left by d, d = k for x << k and -k for x >> k: x 2^d where d >= 0 is decided, x div 2^-d where d <= 0
// is, so the shifts share products' and div's rules; nullopt where d's sign is not decided, since a negative amount
// shifts the other way.
// NOLINTNEXTLINE(misc-no-recursion): one level: the div it builds is no shift
std::expected<std::optional<PolyId>, Error> shifted(Context &ctx, OpaqueOp op, PolyId x, PolyId k, Meter &meter) {
  MARBLE_TRY(minus_k, scale(ctx, k, Rational(-1), &meter));
  const PolyId d = op == OpaqueOp::shl ? k : minus_k;
  const PolyId minus_d = op == OpaqueOp::shl ? minus_k : k;
  const PolyId two = ctx.constant(Rational(2));
  MARBLE_TRY(left, proved_nonneg(ctx, d, meter));
  if (left) {
    MARBLE_TRY(power, index_power_within(ctx, two, d, meter)); // 2^d, an integer
    return mul_within(ctx, x, power, meter);
  }
  MARBLE_TRY(right, proved_nonneg(ctx, minus_d, meter));
  if (right) {
    MARBLE_TRY(power, index_power_within(ctx, two, minus_d, meter));
    const std::array quotient = {x, power};
    return opaque_within(ctx, OpaqueOp::div, quotient, {}, meter);
  }
  return std::nullopt;
}

} // namespace

// NOLINTNEXTLINE(misc-no-recursion): three levels: a floor or a shift builds a div, which builds neither
std::expected<PolyId, Error> opaque_within(Context &ctx, OpaqueOp op, std::span<const PolyId> args,
                                           std::string_view table, Meter &meter, IndexPowers powers) {
  if (is_binder(op)) {
    return fail(ErrorCode::misuse, std::format("{} binds a variable: build it with bind()", name(op)));
  }
  MARBLE_RETURN_IF_ERROR(within_depth(ctx, args));
  const bool variadic = op == OpaqueOp::lookup || op == OpaqueOp::slookup;
  if (variadic ? args.empty() : args.size() != arity(op)) {
    return fail(ErrorCode::misuse, std::format("{} takes {} argument(s), not {}", name(op),
                                               variadic ? "one or more" : std::to_string(arity(op)), args.size()));
  }
  if (is_named(op) != !table.empty() || (!table.empty() && !is_identifier(table))) {
    return fail(
        ErrorCode::misuse,
        std::format("only a lookup, slookup or value names a table or a const, by an identifier ('{}')", table));
  }
  if (is_named(op)) {
    MARBLE_RETURN_IF_ERROR(use_name(ctx, table, op == OpaqueOp::lookup ? Sort::index : Sort::scalar,
                                    op == OpaqueOp::value ? 0 : args.size()));
  }
  for (std::size_t i = 0; i < args.size(); ++i) { // an argument read as index (argument_sort) that is scalar
    if (argument_sort(op, i) == Sort::index && ctx.sort(args[i]) != Sort::index) {
      return fail(ErrorCode::misuse, std::format("a type error: {}'s arguments are index values, not the scalar {}",
                                                 name(op), ctx.text(args[i])));
    }
  }
  if (op == OpaqueOp::floor) {
    return floor_within(ctx, args[0], meter);
  }
  if (is_scalar(op)) { // an atom of a scalar canonical form: its scalar arguments embedded, so it has one form
    std::vector<PolyId> embedded(args.begin(), args.end());
    const bool numbers = op == OpaqueOp::exp || op == OpaqueOp::log || op == OpaqueOp::sqrt || op == OpaqueOp::conj ||
                         op == OpaqueOp::inv || op == OpaqueOp::spow;
    if (numbers && !embedded.empty()) {
      MARBLE_ASSIGN_OR_RETURN(embedded.front(), scalar_within(ctx, embedded.front(), &meter));
    }
    // a bracket's difference and spow's exponent: an integer where they are one, so that each has one form whichever
    // sort it was read in
    const std::size_t integer = op == OpaqueOp::spow ? 1 : 0;
    if ((op == OpaqueOp::eq || op == OpaqueOp::lt || op == OpaqueOp::spow) && integer < embedded.size()) {
      MARBLE_TRY(whole, integer_form(ctx, embedded[integer], meter));
      if (whole.has_value()) {
        embedded[integer] = *whole;
      } else {
        MARBLE_ASSIGN_OR_RETURN(embedded[integer], scalar_within(ctx, embedded[integer], &meter));
      }
    }
    return opaque_symbol(ctx, op, std::move(embedded), std::string(table));
  }
  std::vector<Integer> constants; // an index constant is an integer
  for (const PolyId arg : args) {
    if (const std::optional<Rational> value = ctx.constant_value(arg); value.has_value()) {
      constants.push_back(value->numerator());
    }
  }
  if (op == OpaqueOp::pow && constants.size() == 2) { // the index power of two numbers, at an exponent of any size
    const Integer &base = constants[0];
    const Integer &e = constants[1];
    if (abs(base) <= Integer(1)) { // 0, 1 and -1: their value (0^0 is 1, 0^e for e != 0 is 0)
      return constant_power(ctx, Rational(base), args[1], Sort::index, meter);
    }
    if (e.sign() < 0) { // an Index power's convention, as s / 0 = 0 (Denotation.cpp)
      return ctx.constant(Rational(0));
    }
    if (past_any_number(Rational(base), e)) {
      return index_power_within(ctx, args[0], args[1], meter,
                                powers); // past any number: its primes' powers (constant_power)
    }
  }
  if (op != OpaqueOp::lookup && constants.size() == args.size()) {
    MARBLE_TRY(value, denote(op, constants, meter));
    return ctx.constant(Rational(value));
  }
  const bool shifts = op == OpaqueOp::shr || op == OpaqueOp::shl;
  if ((op == OpaqueOp::div || op == OpaqueOp::mod || shifts) && ctx.constant_value(args[0]) == Rational(0)) {
    return args[0]; // 0 div m, 0 mod m and 0 shifted are 0
  }
  if (op == OpaqueOp::and_ || op == OpaqueOp::xor_) { // a & a = a, a & 0 = 0; a xor a = 0, a xor 0 = a (Formula.h)
    const bool and_ = op == OpaqueOp::and_;
    if (args[0] == args[1]) {
      return and_ ? args[0] : ctx.constant(Rational(0));
    }
    for (std::size_t k = 0; k < 2; ++k) {
      if (ctx.constant_value(args[k]) == Rational(0)) {
        return and_ ? args[k] : args[1 - k];
      }
    }
  }
  if ((op == OpaqueOp::div || op == OpaqueOp::mod) && ctx.constant_value(args[1]).has_value()) {
    const Integer &m = constants.back();
    if (m.sign() == 0) { // a div 0 = 0, a mod 0 = a
      return op == OpaqueOp::div ? ctx.constant(Rational(0)) : args[0];
    }
    if (op == OpaqueOp::mod) {
      MARBLE_TRY(residue, constant_residue(ctx, args[0], m, meter));
      if (residue.has_value()) {
        return ctx.constant(Rational(*residue)); // a constant past any number, by its residue
      }
    }
    MARBLE_TRY(exact, exact_quotient(ctx, args[0], m, meter));
    if (exact.has_value()) {
      return op == OpaqueOp::div ? *exact : ctx.constant(Rational(0));
    }
  }
  if (op == OpaqueOp::div) {
    MARBLE_TRY(whole, floor_is_zero(ctx, args[0], args[0], args[1], meter));
    if (whole) {
      return ctx.constant(Rational(0));
    }
  }
  if (op == OpaqueOp::pow) {
    return index_power_within(ctx, args[0], args[1], meter, powers);
  }
  if (shifts) {
    MARBLE_TRY(folded, shifted(ctx, op, args[0], args[1], meter));
    if (folded.has_value()) {
      return *folded;
    }
  }
  return opaque_symbol(ctx, op, {args.begin(), args.end()}, std::string(table));
}

// floor(Re x): x where it is an integer, X div L where x = X / L is a fraction over a constant
// (over_constant), else the atom floor(x) of a number that is neither (a const, a root, a number power).
// NOLINTNEXTLINE(misc-no-recursion): one level: the div it builds is no floor
std::expected<PolyId, Error> floor_within(Context &ctx, PolyId x, Meter &meter) {
  MARBLE_TRY(over, over_constant(ctx, x, meter));
  if (over.has_value()) {
    if (over->denominator == Integer(1)) {
      return over->numerator;
    }
    const std::array quotient = {over->numerator, ctx.constant(Rational(over->denominator))};
    return opaque_within(ctx, OpaqueOp::div, quotient, {}, meter);
  }
  MARBLE_TRY(number, scalar_within(ctx, x, &meter));
  return opaque_symbol(ctx, OpaqueOp::floor, {number}, {});
}

// floor(a / m) is 0 for every a in [lo, hi] where 0 <= lo and hi <= m - 1 are decided. Sound: m >= hi + 1 >= lo + 1
// >= 1, so a / m is in [0, 1) and its floor is 0 at every point of the domain where the two inequalities hold, which
// is all of them, as they are decided on it. The ends are asked only when they and m are sizes (polynomials in the
// parameters and their powers, with integer coefficients) of a degree the decider takes: an atom's ends cost a
// decision of their own, and a degree past the budget's is refused, while this rule is an opportunity and never a new
// refusal.
std::expected<bool, Error> floor_is_zero(Context &ctx, PolyId lo, PolyId hi, PolyId m, Meter &meter) {
  for (const PolyId p : {lo, hi, m}) {
    if (!is_size(ctx, p) || ctx.degree(p) > meter.budget().decider_degree) {
      return false;
    }
  }
  MARBLE_TRY(natural, proved_nonneg(ctx, lo, meter));
  if (!natural) {
    return false;
  }
  MARBLE_TRY(gap, sub_within(ctx, m, hi, &meter));
  MARBLE_TRY(room, sub_within(ctx, gap, ctx.constant(Rational(1)), &meter));
  return proved_nonneg(ctx, room, meter);
}

} // namespace marble::math::detail
