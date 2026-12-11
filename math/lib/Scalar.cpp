// Canonical forms of the scalar atoms (Canonical.h): inverses, conjugates, exp, log and sqrt. Each applies exactly the
// identities that hold under the totality conventions (1/0 = 0, log(0) = 0), and no others, so a rewrite never changes
// a value. Powers are handled in CanonicalPowers.cpp.

#include <array>
#include <format>

#include "Canonicalizer.h"
#include "Monomials.h"
#include "marble/math/Faults.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math::detail {

// 1/p, with 1/0 = 0. A number's is a number; a monomial's is the product of its factors' (1/(st) = (1/s)(1/t) holds
// with 1/0 = 0), where a prime's power p^m gives p^-m, exp(a) gives exp(−a), im gives −im and inv(s) gives s; any other
// p is inv(q) for q = p over its content, with a positive leading coefficient.
std::expected<PolyId, Error> Canonicalizer::inverse(PolyId p) {
  if (const std::optional<Rational> c = ctx_.constant_value(p); c.has_value()) {
    return ctx_.constant(c->is_zero() ? Rational(0) : *divide(Rational(1), *c));
  }
  const std::span<const Term> terms = ctx_.terms(p);
  if (terms.size() == 1) {
    const Term &term = terms[0]; // safe to hold: the arena never moves what it holds (Store.h)
    PolyId out = ctx_.constant(*divide(Rational(1), term.coefficient));
    const std::vector<Factor> factors(ctx_.factors(term.monomial).begin(), ctx_.factors(term.monomial).end());
    for (const Factor &factor : factors) {
      const Symbol data = ctx_.data(factor.symbol); // a copy: what follows interns
      PolyId inverted;
      if (data.kind == SymbolKind::power && data.name.empty()) {
        MARBLE_TRY(negated, scale(ctx_, data.args.front(), Rational(-1), &meter_));
        MARBLE_ASSIGN_OR_RETURN(inverted, power_within(ctx_, data.prime, negated, meter_));
      } else if (data.kind == SymbolKind::opaque && data.op == OpaqueOp::exp) { // 1/exp(a) = exp(−a): exp is never 0
        MARBLE_TRY(negated, scale(ctx_, data.args.front(), Rational(-1), &meter_));
        MARBLE_ASSIGN_OR_RETURN(inverted, transcendental(OpaqueOp::exp, negated));
      } else if (data.kind == SymbolKind::opaque && data.op == OpaqueOp::im) { // 1/im = −im
        MARBLE_ASSIGN_OR_RETURN(inverted, scale(ctx_, ctx_.symbol(factor.symbol), Rational(-1), &meter_));
      } else if (data.kind == SymbolKind::opaque && data.op == OpaqueOp::inv) {
        inverted = data.args.front();
      } else {
        const std::array parts = {ctx_.symbol(factor.symbol)};
        MARBLE_ASSIGN_OR_RETURN(inverted, opaque(OpaqueOp::inv, parts));
      }
      MARBLE_TRY(raised, pow_within(ctx_, inverted, factor.exponent, meter_));
      MARBLE_ASSIGN_OR_RETURN(out, product(out, raised));
    }
    return out;
  }
  const Rational unit = *divide(Rational(terms.front().coefficient.sign()), ctx_.content(p));
  MARBLE_TRY(normal, scale(ctx_, p, unit, &meter_));
  const std::array parts = {normal};
  MARBLE_TRY(inverted, opaque(OpaqueOp::inv, parts));
  return scale(ctx_, inverted, unit, &meter_); // 1/p = unit * 1/(unit p)
}

// The complex conjugate, term by term (the coefficients are real): every index atom, bracket and pi is real; conj(im)
// is -im, conj(conj(s)) is s, and exp, inv and spow commute with conj. log and sqrt do not (on their branch cut,
// conj(log(-1)) = -im pi while log(conj(-1)) = im pi), nor are consts or table entries real: they are conj atoms.
std::expected<PolyId, Error> Canonicalizer::conjugate(PolyId root) {
  using Walk = TraversalFrame<PolyId, std::expected<PolyId, Error>>; // atoms' arguments nested at any depth
  return Walk::run(root, [&](PolyId p) -> Walk {
    std::vector<PolyId> parts;
    for (const Term &term : ctx_.terms(p)) {
      PolyId out = ctx_.constant(term.coefficient);
      const std::vector<Factor> factors(ctx_.factors(term.monomial).begin(), ctx_.factors(term.monomial).end());
      for (const Factor &factor : factors) {
        const Symbol data = ctx_.data(factor.symbol); // a copy: what follows interns
        PolyId conjugated = ctx_.symbol(factor.symbol);
        if (data.kind == SymbolKind::opaque && is_scalar(data.op)) {
          switch (data.op) {
          case OpaqueOp::im:
            MARBLE_CO_ASSIGN_OR_RETURN(conjugated, scale(ctx_, conjugated, Rational(-1), &meter_));
            break;
          case OpaqueOp::conj:
            conjugated = data.args.front();
            break;
          case OpaqueOp::exp: {
            MARBLE_CO_TRY(inner, (co_await data.args.front()));
            MARBLE_CO_ASSIGN_OR_RETURN(conjugated, transcendental(OpaqueOp::exp, inner));
            break;
          }
          case OpaqueOp::inv: {
            MARBLE_CO_TRY(inner, (co_await data.args.front()));
            MARBLE_CO_ASSIGN_OR_RETURN(conjugated, inverse(inner));
            break;
          }
          case OpaqueOp::spow: {
            MARBLE_CO_TRY(inner, (co_await data.args.front()));
            const std::array args = {inner, data.args[1]};
            MARBLE_CO_ASSIGN_OR_RETURN(conjugated, opaque(OpaqueOp::spow, args));
            break;
          }
          case OpaqueOp::eq:
          case OpaqueOp::lt:
          case OpaqueOp::pi:
            break; // real
          case OpaqueOp::value:
          case OpaqueOp::slookup:
          case OpaqueOp::log:
          case OpaqueOp::sqrt: {
            const std::array args = {conjugated};
            MARBLE_CO_ASSIGN_OR_RETURN(conjugated, opaque(OpaqueOp::conj, args));
            break;
          }
          case OpaqueOp::mod:
          case OpaqueOp::div:
          case OpaqueOp::xor_:
          case OpaqueOp::and_:
          case OpaqueOp::shr:
          case OpaqueOp::shl:
          case OpaqueOp::parity:
          case OpaqueOp::floor:
          case OpaqueOp::lookup:
          case OpaqueOp::isum:
          case OpaqueOp::iprod:
          case OpaqueOp::pow:
            co_return internal_error("conjugate: an index operation is not scalar");
          }
        } else if (data.kind == SymbolKind::opaque && is_binder(data.op)) { // a sum or product of conjugates
          Symbol rebuilt = data;
          MARBLE_CO_ASSIGN_OR_RETURN(rebuilt.args.back(), (co_await data.args.back()));
          if (rebuilt.args.back() != data.args.back()) {
            MARBLE_CO_ASSIGN_OR_RETURN(conjugated, opaque_symbol(ctx_, data.op, std::move(rebuilt.args), {}));
          }
        } // anything else is an index atom: an integer, real
        MARBLE_CO_TRY(raised, pow_within(ctx_, conjugated, factor.exponent, meter_));
        MARBLE_CO_ASSIGN_OR_RETURN(out, product(out, raised));
      }
      parts.push_back(out);
    }
    co_return sum_within(ctx_, parts, &meter_);
  });
}

// exp, log and sqrt, folding their exact values: exp(0) = 1, log(1) = 0, log(0) = 0, log(-1) = im pi (the principal
// branch), sqrt(0) = 0, sqrt(1) = 1, sqrt(-1) = im. By exp(s1 + s2) = exp s1 exp s2, exp of a sum is the product of one
// atom per term.
std::expected<PolyId, Error> Canonicalizer::transcendental(OpaqueOp op, PolyId arg) {
  if (op == OpaqueOp::exp && ctx_.terms(arg).size() > 1) { // atoms of distinct terms: one monomial, built once
    std::vector<Factor> exps;
    for (const Term &term : ctx_.terms(arg)) {
      const PolyId argument = intern_poly(ctx_, {term}, Sort::scalar);
      if (const auto &refusal = ctx_.meter_refusal()) {
        return std::unexpected(*refusal);
      }
      MARBLE_TRY(factor, transcendental_of_one_term(OpaqueOp::exp, argument));
      exps.push_back(ctx_.factors(ctx_.terms(factor).front().monomial).front()); // a nonzero term: one atom
    }
    MARBLE_RETURN_IF_ERROR(meter_.spend_ops(SaturatingCount(exps.size()) * kStepOps, "exp of a sum"));
    return monomial_poly(ctx_, std::move(exps), Sort::scalar);
  }
  return transcendental_of_one_term(op, arg);
}

std::expected<PolyId, Error> Canonicalizer::transcendental_of_one_term(OpaqueOp op, PolyId arg) {
  if (const std::optional<Rational> c = ctx_.constant_value(arg); c.has_value()) {
    if (op == OpaqueOp::exp && c->is_zero()) {
      return ctx_.constant(Rational(1), Sort::scalar);
    }
    if (op == OpaqueOp::log && (c->is_zero() || *c == Rational(1))) {
      return zero(Sort::scalar);
    }
    if (op == OpaqueOp::sqrt && (c->is_zero() || *c == Rational(1))) {
      return scalar_within(ctx_, arg, &meter_);
    }
    if (*c == Rational(-1) && op != OpaqueOp::exp) {
      MARBLE_TRY(i, opaque(OpaqueOp::im, {}));
      if (op == OpaqueOp::sqrt) {
        return i;
      }
      MARBLE_TRY(half_turn, opaque(OpaqueOp::pi, {}));
      return product(i, half_turn);
    }
  }
  const std::array parts = {arg};
  return opaque(op, parts);
}

std::expected<PolyId, Error> Canonicalizer::reduce(PolyId p) {
  const auto kind = [&](SymbolId s) {
    const Symbol &data = ctx_.data(s);
    return data.kind == SymbolKind::opaque ? std::optional<OpaqueOp>(data.op) : std::nullopt;
  };
  const auto sign_atom = [&](SymbolId s) { // pow(-1, m), whose square is 1
    return kind(s) == OpaqueOp::pow && ctx_.constant_value(ctx_.data(s).args.front()) == Rational(-1);
  };
  // A canonical exp atom's argument is one term c m (transcendental() splits a sum), so exp atoms merge only when
  // raised to a power, when two share m, or when one is not canonical: the canonical exp of a sum, a product of atoms,
  // is left as it is.
  const auto merges = [&](const Factor &factor, ankerl::unordered_dense::set<std::uint32_t> &seen) {
    const std::span<const Term> arg = ctx_.terms(ctx_.data(factor.symbol).args.front());
    return factor.exponent > 1 || arg.size() != 1 || !seen.insert(arg.front().monomial.value()).second;
  };
  const auto rewrites = [&](std::span<const Factor> factors) {
    ankerl::unordered_dense::set<std::uint32_t> exp_monomials;
    for (const Factor &factor : factors) {
      const std::optional<OpaqueOp> op = kind(factor.symbol);
      const bool idempotent =
          op == OpaqueOp::eq || op == OpaqueOp::lt || op == OpaqueOp::im || sign_atom(factor.symbol);
      if ((factor.exponent > 1 && idempotent) || (op == OpaqueOp::exp && merges(factor, exp_monomials))) {
        return true;
      }
    }
    return meadow_rewrites(factors);
  };
  if (std::ranges::none_of(ctx_.terms(p), [&](const Term &term) { return rewrites(ctx_.factors(term.monomial)); })) {
    return p;
  }
  std::vector<Term> terms;
  for (const Term &term : ctx_.terms(p)) {
    Rational coefficient = term.coefficient;
    std::vector<Factor> factors(ctx_.factors(term.monomial).begin(), ctx_.factors(term.monomial).end());
    meadow_reduce(factors);        // first: an exp atom's inverse cancels it before the exp atoms merge
    std::vector<PolyId> exponents; // the exp atoms' arguments, each times its power: one exp of their sum
    for (Factor &factor : factors) {
      const std::optional<OpaqueOp> op = kind(factor.symbol);
      if (op == OpaqueOp::eq || op == OpaqueOp::lt) {
        factor.exponent = 1; // [b]^k = [b]
      } else if (op == OpaqueOp::im) {
        coefficient = factor.exponent % 4 >= 2 ? -coefficient : coefficient; // im^2 = -1
        factor.exponent %= 2;
      } else if (sign_atom(factor.symbol)) {
        factor.exponent %= 2; // ((-1)^m)^2 = 1
      } else if (op == OpaqueOp::exp) {
        MARBLE_TRY(times, scale(ctx_, ctx_.data(factor.symbol).args.front(), Rational(factor.exponent), &meter_));
        exponents.push_back(times);
        factor.exponent = 0;
      }
    }
    std::erase_if(factors, [](const Factor &factor) { return factor.exponent == 0; });
    if (!exponents.empty()) { // exp(a) exp(b) = exp(a + b), split again by its terms: one atom a monomial
      MARBLE_TRY(argument, sum_within(ctx_, exponents, &meter_));
      MARBLE_TRY(merged, transcendental(OpaqueOp::exp, argument));
      const Term &exps = ctx_.terms(merged).front(); // a product of exp atoms, or the number 1: one term
      coefficient *= exps.coefficient;
      factors.insert(factors.end(), ctx_.factors(exps.monomial).begin(), ctx_.factors(exps.monomial).end());
      sort_canonically(ctx_, factors);
    }
    terms.push_back(Term{.coefficient = std::move(coefficient), .monomial = intern_monomial(ctx_, std::move(factors))});
  }
  return sum_terms(ctx_, std::move(terms), ctx_.sort(p), &meter_);
}

} // namespace marble::math::detail
