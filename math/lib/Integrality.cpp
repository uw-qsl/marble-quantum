// Index values from text: the one place a value is decided to be an integer, for the reader and for the floors' exact
// bounds. A value read where an index is expected but that came out scalar through a division, as n(n + 1)/2, is an
// index when it is an integer at every integer value of its atoms. That holds exactly when its
// coefficients in the binomial basis C(x1, j1) ... C(xk, jk) are integers, since x^e is the sum over j of
// S(e, j) j! C(x, j) (S the Stirling numbers of the second kind). A prime's power is an atom with its coefficient's
// valuation in that prime and its exponent's constant together (integer_terms, IntegerTerms.cpp): 2^(n - 1) is the
// atom 2^n with 1/2, an integer where n - 1 >= 0 is decided.

#include "marble/math/TraversalFrame.h"

#include <algorithm>
#include <format>
#include <span>
#include <string>

#include "Evaluator.h"
#include "IntegerTerms.h"
#include "LocalForm.h"
#include "Monomials.h"
#include "Predicates.h"
#include "Store.h"

namespace marble::math::detail {
namespace {

// The most points the integrality search tries: a value refused as not an integer names one, and finding none leaves
// it undecided. Part of the reader's definition, not a budget (as the decider's witness search is); a judgment that
// covers the box of a few parameters' small values, where a denominator shows.
constexpr std::uint64_t kMaxIntegralityPoints = std::uint64_t{1} << 12U;

// The parameters and variables p reads, at any depth.
void inputs(const Context &ctx, PolyId polynomial, std::vector<SymbolId> &out,
            ankerl::unordered_dense::set<std::uint32_t> &seen) {
  using Walk = TraversalFrame<PolyId, std::monostate>;
  (void)Walk::run(polynomial, [&](PolyId p) -> Walk {
    for (const Term &term : ctx.terms(p)) {
      for (const Factor &factor : ctx.factors(term.monomial)) {
        if (!seen.insert(factor.symbol.value()).second) {
          continue;
        }
        const Symbol &data = ctx.data(factor.symbol);
        if (data.kind == SymbolKind::param ||
            (data.kind == SymbolKind::var && ctx.store().symbols[factor.symbol.value()].free_bound == 0)) {
          out.push_back(factor.symbol);
        }
        if (data.kind == SymbolKind::power && !data.name.empty()) { // a parameter's power: its base, a value, too
          const std::optional<SymbolId> base = find_symbol(ctx, Symbol{.kind = SymbolKind::param, .name = data.name});
          if (base.has_value() && seen.insert(base->value()).second) {
            out.push_back(*base);
          }
        }
        for (const PolyId arg : data.args) {
          co_await arg;
        }
      }
    }
    co_return std::monostate{};
  });
}

// A point of the domain where p is not an integer, among each input's least values (a parameter's minimum on, a
// variable's 0 on), at most kMaxIntegralityPoints of them.
std::expected<std::optional<Assignment>, Error> fraction_at(const Context &ctx, PolyId p, Meter &meter) {
  std::vector<SymbolId> in;
  ankerl::unordered_dense::set<std::uint32_t> seen;
  inputs(ctx, p, in, seen);
  const std::uint64_t width = std::max<std::uint64_t>(2, ctx.degree(p) + 1);
  SaturatingCount every(1); // the points of the grid, width^inputs
  for (std::size_t i = 0; i < in.size(); ++i) {
    every = every * width;
  }
  // the lesser of the grid's points and the most tried (a saturated grid is more than the most)
  const std::uint64_t points = every.atMost(kMaxIntegralityPoints).value_or(kMaxIntegralityPoints);
  std::vector<std::uint64_t> offset(in.size(), 0);
  for (std::uint64_t n = 0; n < points; ++n) {
    Assignment at;
    for (std::size_t i = 0; i < in.size(); ++i) {
      const Symbol &data = ctx.data(in[i]);
      const Integer least = data.kind == SymbolKind::param ? ctx.domain().minimum(data.name) : Integer(0);
      at.set(in[i], least + Integer(static_cast<std::int64_t>(offset[i])));
    }
    // a point's value past a budget (2^(2^101)) is no answer about p, so a Probe keeps it from ending the compilation
    Probe probe(meter);
    Evaluator evaluator(&ctx, &at, {}, &probe.meter());
    const std::expected<Rational, Error> value = evaluator.poly(p);
    MARBLE_RETURN_IF_ERROR(probe.charge(meter, "the integrality search"));
    if (!value.has_value() && value.error().code == ErrorCode::budget_exceeded) {
      return std::nullopt; // no point named: undecided
    }
    if (!value.has_value() && implementation_fault(value.error().code)) {
      return std::unexpected(value.error()); // never skipped as a point
    }
    if (value.has_value() && !value->is_integer()) {
      return at;
    }
    for (std::size_t i = 0; i < offset.size() && ++offset[i] == width; ++i) {
      offset[i] = 0;
    }
  }
  return std::nullopt;
}

std::string point_text(const Context &ctx, const Assignment &at) {
  std::string out;
  for (const Assignment::Entry &entry : at.entries()) {
    out += std::format("{}{} = {}", out.empty() ? "" : ", ", ctx.text(entry.symbol), entry.value.text());
  }
  return out;
}

// as_index and unembedded ask each other of binders' bodies, which nest as deeply as values do: steps on one explicit
// stack (TraversalFrame.h), never a native call per level.
using Indexing = Traversal<std::expected<PolyId, Error>>;
Indexing asIndexStep(Context &ctx, PolyId value, Meter &meter);

// p with each scalar binder whose body is an index value made the index binder: the inverse of to_scalar's embedding,
// so that an index value embedded by a division, isum[n](mod($1, 3)) * 3 / 3, reads back as index.
// A body that is not one keeps its binder, which the type check then refuses.
Indexing unembeddedStep(Context &ctx, PolyId p, Meter &meter) {
  bool changed = false;
  std::vector<RawTerm> raw;
  for (const Term &term : ctx.terms(p)) {
    RawTerm out{.coefficient = term.coefficient};
    for (const Factor &factor : ctx.factors(term.monomial)) {
      SymbolId symbol = factor.symbol;
      if (const Symbol &data = ctx.data(symbol);
          data.kind == SymbolKind::opaque && is_binder(data.op) && ctx.sort(data.args.back()) == Sort::scalar) {
        std::expected<PolyId, Error> body = co_await visit(&asIndexStep, ctx, data.args.back(), meter);
        if (!body.has_value() && body.error().code == ErrorCode::budget_exceeded) {
          co_return std::unexpected(std::move(body).error());
        }
        if (body.has_value()) {
          Symbol index = data;
          index.args.back() = *body;
          symbol = intern_symbol(ctx, std::move(index));
          changed = true;
        }
      }
      out.factors.push_back(Factor{.symbol = symbol, .exponent = factor.exponent});
    }
    raw.push_back(std::move(out));
  }
  if (!changed) {
    co_return p;
  }
  co_return build_within(ctx, std::move(raw), Sort::scalar, &meter);
}

// integer_form of a value already unembedded.
std::expected<std::optional<PolyId>, Error> integer_form_of(Context &ctx, PolyId p, Meter &meter) {
  for (const Term &term : ctx.terms(p)) {
    for (const Factor &factor : ctx.factors(term.monomial)) {
      const Symbol &data = ctx.data(factor.symbol);
      if (data.kind != SymbolKind::power && symbol_sort(ctx, data) == Sort::scalar) {
        return std::nullopt;
      }
    }
  }
  MARBLE_TRY(integral, integer_everywhere(ctx, ctx.terms(p), meter));
  if (!integral) {
    return std::nullopt;
  }
  std::expected<PolyId, Error> indexed = index_form(ctx, ctx.terms(p), meter);
  if (!indexed.has_value() && indexed.error().code == ErrorCode::domain) {
    return std::nullopt; // a power's exponent not decided >= 0
  }
  return indexed;
}

} // namespace

std::expected<std::optional<PolyId>, Error> integer_form(Context &ctx, PolyId value, Meter &meter) {
  if (ctx.sort(value) == Sort::index) {
    return value;
  }
  MARBLE_TRY(p, Indexing::run(visit(&unembeddedStep, ctx, value, meter)));
  return integer_form_of(ctx, p, meter);
}

std::expected<std::optional<OverConstant>, Error> over_constant(Context &ctx, PolyId x, Meter &meter) {
  MARBLE_TRY(whole, integer_form(ctx, x, meter));
  if (whole.has_value()) {
    return OverConstant{.numerator = *whole, .denominator = Integer(1)};
  }
  Integer denominator(1);
  for (const Term &term : ctx.terms(x)) {
    denominator = lcm(denominator, term.coefficient.denominator());
  }
  if (denominator == Integer(1)) {
    return std::nullopt;
  }
  MARBLE_TRY(scaled, scale(ctx, x, Rational(denominator), &meter));
  MARBLE_TRY(numerator, integer_form(ctx, scaled, meter));
  if (!numerator.has_value()) {
    return std::nullopt;
  }
  return OverConstant{.numerator = *numerator, .denominator = std::move(denominator)};
}

namespace {

Indexing asIndexStep(Context &ctx, PolyId value, Meter &meter) {
  if (ctx.sort(value) == Sort::index) {
    co_return value;
  }
  MARBLE_CO_TRY(p, (co_await visit(&unembeddedStep, ctx, value, meter))); // once, for both readings
  MARBLE_CO_TRY(integer, integer_form_of(ctx, p, meter));
  if (integer.has_value()) {
    co_return *integer;
  }
  // A scalar atom is a type error, said before any power is decided (integer_terms meets it too, as not an integer).
  for (const Term &term : ctx.terms(p)) {
    for (const Factor &factor : ctx.factors(term.monomial)) {
      const Symbol &data = ctx.data(factor.symbol);
      if (data.kind != SymbolKind::power && symbol_sort(ctx, data) == Sort::scalar) { // a power: integer where decided
        co_return fail(ErrorCode::misuse,
                       std::format("a type error: {} is a scalar value, not an index one", ctx.text(p)));
      }
    }
  }
  // not an integer by integer_form: a point where p is not, or undecided
  MARBLE_CO_TRY(at, fraction_at(ctx, p, meter));
  if (at.has_value()) {
    const std::string point = point_text(ctx, *at);
    co_return fail(ErrorCode::misuse, point.empty() ? std::format("{} is not an integer", ctx.text(p))
                                                    : std::format("{} is not an integer at {}", ctx.text(p), point));
  }
  co_return refuse_undecided(
      "math.undecided-integer",
      std::format("cannot decide that {} is an integer on the domain {{{}}}", ctx.text(p), ctx.domain().text()));
}

} // namespace

std::expected<PolyId, Error> as_index(Context &ctx, PolyId value, Meter &meter) {
  if (ctx.sort(value) == Sort::index) {
    return value; // no walk for a value that is one
  }
  return Indexing::run(visit(&asIndexStep, ctx, value, meter));
}

std::expected<bool, Error> integer_everywhere(Context &ctx, std::span<const Term> terms, Meter &meter) {
  MARBLE_TRY(integers, integer_terms(ctx, terms, meter));
  if (!integers.has_value()) {
    return false;
  }
  if (std::ranges::all_of(*integers, [](const IntegerTerm &term) { return term.coefficient.is_integer(); })) {
    return true;
  }
  return integer_valued(*integers, meter);
}

std::expected<std::vector<PolyId>, Error> index_extents(Context &ctx, std::span<const PolyId> extents, Meter &meter) {
  std::vector<PolyId> out;
  out.reserve(extents.size());
  for (const PolyId extent : extents) {
    MARBLE_TRY(index, as_index(ctx, extent, meter));
    out.push_back(index);
  }
  return out;
}

} // namespace marble::math::detail
