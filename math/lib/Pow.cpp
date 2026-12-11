// pow and substitute, both within a budget.

#include "marble/math/TraversalFrame.h"

#include <array>
#include <format>
#include <span>

#include "Monomials.h"
#include "Predicates.h"
#include "Store.h"

namespace marble::math {
namespace detail {
namespace {

// The value p^k of one term, coefficient^k times each factor's exponent * k. The power is bounded by the bits budget
// (pow refuses past it), and charged by the size it has.
std::expected<PolyId, Error> monomial_power(Context &ctx, const Term &term, std::uint32_t k, Sort sort, Meter &meter) {
  if (past_any_number(term.coefficient, Integer(static_cast<std::int64_t>(k))) &&
      (term.coefficient.is_integer() || sort == Sort::scalar)) {
    // its coefficient's power past any number: its parts' powers (constant_power), never refused for k's size, the
    // value of the base's sort (an index value's fraction to such a power is left to the bits budget below: it would
    // be an index value with a fraction past any number, no integer by its form)
    MARBLE_TRY(power, constant_power(ctx, term.coefficient,
                                     ctx.constant(Rational(static_cast<std::int64_t>(k)), Sort::index), sort, meter));
    RawTerm unit{.coefficient = Rational(1)};
    MARBLE_ASSIGN_OR_RETURN(unit.factors, scaled_factors(ctx, term.monomial, k));
    return mul_within(ctx, power, build(ctx, {std::move(unit)}, sort), meter);
  }
  RawTerm raw;
  MARBLE_ASSIGN_OR_RETURN(raw.coefficient, recorded_on(meter, pow(term.coefficient, k, meter.budget())));
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(power_ops(raw.coefficient), "a power"));
  MARBLE_ASSIGN_OR_RETURN(raw.factors, scaled_factors(ctx, term.monomial, k));
  return build(ctx, {std::move(raw)}, sort);
}

} // namespace

// base^k: a monomial's power directly, a sum's by expand_power (Powers.cpp).
std::expected<PolyId, Error> pow_within(Context &ctx, PolyId base, std::uint32_t k, Meter &meter) {
  if (k == 0) {
    return ctx.constant(Rational(1), ctx.sort(base));
  }
  if (k == 1 || is_zero(base)) {
    return base;
  }
  if (ctx.degree(base) * k > kMaxExponent) {
    return meter.over("math.exponent", "exponent", ctx.degree(base) * k, kMaxExponent,
                      std::format("a power of degree {} * {}, past 2^32 - 1", ctx.degree(base), k));
  }
  if (ctx.terms(base).size() == 1) {
    return monomial_power(ctx, ctx.terms(base).front(), k, ctx.sort(base), meter);
  }
  // A power of a sum is kept by its base and exponent, as a product is (mul_memo): the same power asked again, under
  // another scope or by another reader, is not expanded again.
  const std::uint64_t key = pair_key(base.value(), k);
  if (const auto found = ctx.store().pow_memo.find(key); found != ctx.store().pow_memo.end()) {
    return PolyId(found->second);
  }
  MARBLE_TRY(out, expand_power(ctx, base, k, meter));
  ctx.store().pow_memo.memoize(key, out.value());
  return out;
}

namespace {

class Substituter {
public:
  Substituter(Context *ctx, std::span<const std::pair<SymbolId, PolyId>> map, bool into_domain, Meter *meter)
      : ctx_(*ctx), map_(map), into_domain_(into_domain), meter_(*meter) {}

  // p's image, of p's sort. The terms' images are summed once (detail::sum_terms), not one at a time, in their joint
  // sort: a coefficient may be a fraction (n(n + 1)/2) and a power's image a Laurent power. An index value's image is
  // then taken back as one by as_index, the reader's judge: 2^(n - 1) on n >= 1 with n := m is 2^m / 2, no integer at
  // m = 0. Where the substitution maps the domain into itself, the image is an integer at every point by construction
  // and needs no test, unless a scalar operation stands in it; skipping the test there matters, since it cannot decide
  // every merged power (the identity n := n on n * 2^(m^2 + 2n^2 - 2n)).
  std::expected<PolyId, Error> poly(PolyId p) {
    return Traversal<std::expected<PolyId, Error>>::run([&] { return polyFrame(p); });
  }

  Traversal<std::expected<PolyId, Error>> polyFrame(PolyId p) {
    const Sort sort = ctx_.sort(p);
    std::vector<PolyId> images;
    for (const Term &term : ctx_.terms(p)) {
      PolyId product = ctx_.constant(term.coefficient, term.coefficient.is_integer() ? sort : Sort::scalar);
      std::vector<std::pair<Integer, Integer>> constants; // its primes' powers whose exponents' images are constants
      for (const Factor &factor : ctx_.factors(term.monomial)) {
        if (const Symbol &data = ctx_.data(factor.symbol); data.kind == SymbolKind::power && data.name.empty()) {
          MARBLE_CO_TRY(exponent, (co_await visit(&Substituter::polyFrame, this, data.args.front())));
          if (const std::optional<Rational> k = ctx_.constant_value(exponent); k.has_value() && k->is_integer()) {
            constants.emplace_back(data.prime, k->numerator() * Integer(static_cast<std::int64_t>(factor.exponent)));
            continue;
          }
        }
        MARBLE_CO_TRY(value, (co_await visit(&Substituter::symbolFrame, this, factor.symbol)));
        MARBLE_CO_TRY(power, pow_within(ctx_, value, factor.exponent, meter_));
        MARBLE_CO_ASSIGN_OR_RETURN(product, mul_within(ctx_, product, power, meter_));
      }
      if (!constants.empty()) { // together, so that their numbers' product fits (6^n at n := 2^23)
        MARBLE_CO_TRY(powers, prime_powers(ctx_, constants, Sort::scalar, meter_));
        MARBLE_CO_ASSIGN_OR_RETURN(product, mul_within(ctx_, product, powers, meter_));
      }
      images.push_back(product);
    }
    MARBLE_CO_TRY(image, detail::sum_within(ctx_, images, &meter_)); // within the nodes budget (intern_poly)
    if (sort == Sort::index && ctx_.sort(image) != Sort::index) {
      if (into_domain_ && !reads_scalar_operation(image)) {
        std::expected<PolyId, Error> indexed = index_form(ctx_, ctx_.terms(image), meter_);
        if (indexed.has_value() || indexed.error().code != ErrorCode::domain) {
          co_return indexed;
        }
        // a power whose exponent is not decided >= 0 in this form: the integrality check decides the value, or refuses
      }
      co_return as_index(ctx_, image, meter_);
    }
    co_return image;
  }

private:
  Traversal<std::expected<PolyId, Error>> symbolFrame(SymbolId s) {
    for (const auto &[from, to] : map_) {
      if (from == s) {
        co_return to;
      }
    }
    if (const auto found = memo_.find(s.value()); found != memo_.end()) {
      co_return PolyId(found->second);
    }
    MARBLE_CO_TRY(out, (co_await visit(&Substituter::rebuildFrame, this, s)));
    memo_.emplace(s.value(), out.value());
    co_return out;
  }

  Traversal<std::expected<PolyId, Error>> rebuildFrame(SymbolId s) {
    Symbol data = ctx_.data(s); // a copy, rebuilt below with the new arguments
    if (data.kind == SymbolKind::param || data.kind == SymbolKind::var) {
      co_return ctx_.symbol(s);
    }
    std::vector<PolyId> args;
    bool changed = false;
    for (const PolyId arg : data.args) {
      MARBLE_CO_TRY(next, (co_await visit(&Substituter::polyFrame, this, arg)));
      changed = changed || next != arg;
      args.push_back(next);
    }
    auto base = PolyId(0);
    if (data.kind == SymbolKind::power) {
      if (data.name.empty()) {
        base = ctx_.constant(Rational(data.prime));
      } else {
        const SymbolId param = param_symbol(ctx_, data.name);
        MARBLE_CO_TRY(value, (co_await visit(&Substituter::symbolFrame, this, param)));
        base = value;
        changed = changed || base != ctx_.symbol(param);
      }
    }
    if (!changed) {
      co_return ctx_.symbol(s); // keeps a power created on its domain, such as 2^(n - 1)
    }
    if (data.kind == SymbolKind::power) {
      co_return power_image(base, args.front());
    }
    if (is_binder(data.op)) {
      std::vector<PolyId> extents;
      MARBLE_CO_ASSIGN_OR_RETURN(extents, index_extents(ctx_, std::span(args).first(args.size() - 1), meter_));
      extents.push_back(args.back());
      data.args = std::move(extents);
      MARBLE_CO_RETURN_IF_ERROR(within_depth(ctx_, data.args));
      co_return ctx_.symbol(intern_symbol(ctx_, std::move(data)));
    }
    co_return opaque_within(ctx_, data.op, args, data.name, meter_);
  }

  // A power symbol is a Laurent power b^m, rebuilt with its new base and exponent as one where they make one (a
  // positive literal or a parameter, an exponent in parameters, and the base nonzero on the domain or the exponent
  // decided >= 0). Else pow(b, m), the index power, where m >= 0 is decided, and spow(b, m) otherwise: each is b^m
  // exactly, whereas pow below 0 is its convention, 0, and no value of b^m (d^-n with d := d + 1 must not become 0).
  std::expected<PolyId, Error> power_image(PolyId base, PolyId exponent) {
    MARBLE_TRY(laurent, laurent_within(ctx_, base, exponent, meter_));
    if (laurent.has_value()) {
      return *laurent;
    }
    if (ctx_.sort(base) == Sort::index) {
      MARBLE_TRY(natural, proved_nonneg(ctx_, exponent, meter_));
      if (natural) {
        const std::array args = {base, exponent};
        return opaque_within(ctx_, OpaqueOp::pow, args, {}, meter_);
      }
    }
    const std::array args = {base, exponent};
    return opaque_within(ctx_, OpaqueOp::spow, args, {}, meter_);
  }

  [[nodiscard]] bool reads_scalar_operation(PolyId p) const {
    return std::ranges::any_of(ctx_.terms(p), [&](const Term &term) {
      return std::ranges::any_of(ctx_.factors(term.monomial), [&](const Factor &factor) {
        const Symbol &data = ctx_.data(factor.symbol);
        return data.kind != SymbolKind::power && symbol_sort(ctx_, data) == Sort::scalar;
      });
    });
  }

  Context &ctx_;
  std::span<const std::pair<SymbolId, PolyId>> map_;
  bool into_domain_; // every image a parameter's, an index value decided at least the parameter's minimum
  Meter &meter_;
  ankerl::unordered_dense::map<std::uint32_t, std::uint32_t> memo_;
};

} // namespace
} // namespace detail

std::expected<PolyId, Error> Context::pow(PolyId base, std::uint32_t k) {
  return detail::metered(*this, [&]() -> std::expected<PolyId, Error> {
    return detail::pow_within(*this, base, k, detail::meter_of(*this));
  });
}

std::expected<PolyId, Error> Context::substitute(PolyId p, std::span<const std::pair<SymbolId, PolyId>> map) {
  return detail::metered(*this, [&]() -> std::expected<PolyId, Error> {
    detail::Meter &meter = detail::meter_of(*this);
    bool into_domain = true; // the substitution maps the domain's box into itself
    for (const auto &[from, to] : map) {
      if (data(from).kind != SymbolKind::param && data(from).kind != SymbolKind::var) {
        return fail(ErrorCode::misuse, std::format("substitute replaces parameters and variables, not {}", text(from)));
      }
      if (data(from).kind == SymbolKind::var) { // a natural, which canonical forms take as given
        MARBLE_TRY(natural, detail::proved_nonneg(*this, to, meter));
        if (!natural) {
          return refuse_undecided(
              "math.undecided-image",
              std::format("{} is a natural number; its image {} is not decided at least 0", text(from), text(to)));
        }
      }
      if (into_domain && (data(from).kind != SymbolKind::param || sort(to) != Sort::index)) {
        into_domain = false;
      } else if (into_domain) {
        MARBLE_TRY(above, detail::sub_within(*this, to, constant(Rational(domain().minimum(data(from).name))), &meter));
        MARBLE_ASSIGN_OR_RETURN(into_domain, detail::proved_nonneg(*this, above, meter));
      }
    }
    detail::Substituter substituter(this, map, into_domain, &meter);
    return substituter.poly(p);
  });
}

} // namespace marble::math
