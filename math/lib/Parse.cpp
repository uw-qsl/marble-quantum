// Reading the polynomial text form: any expression of the syntax, built through the Context's operations, so reading
// returns the canonical value. Grammar, loosest first:
//   expr    := term (('+' | '-') term)*
//   term    := unary (('*' | '/') unary)*            '/' only by a nonzero number
//   unary   := '-' unary | power
//   power   := primary ('^' unary)?                  right-associative
//   primary := number | name | $var | op(args) | lookup[table](args) | isum[extents](expr) | iprod[...](...)
//            | '(' expr ')'
// Each part is read in the sort its place expects: the whole text in the caller's, an index operation's arguments and
// a binder's extents as index, a scalar operation's as scalar. Where index is expected, '^' is the index power, and a
// value that comes out scalar through a division must be an integer (as_index).

#include <limits>

#include "Monomials.h"
#include "PolyReader.h"
#if MARBLE_MEASURE_SELFTEST
#include "marble/math/Measure.h"
#endif

namespace marble::math {
namespace detail {

std::expected<PolyId, Error> PolyReader::all() {
  MARBLE_TRY(out, answerOf(read_as(expected_, &PolyReader::expr)));
  if (peek().kind != TokenKind::end) {
    return error("unexpected '{}' after a complete expression", peek().text);
  }
  return out;
}

PolyReader::Step<PolyId> PolyReader::expr() {
  MARBLE_CO_TRY(first, (co_await visit(&PolyReader::term, this)));
  if (!at_punct('+') && !at_punct('-')) {
    co_return first;
  }
  std::vector<PolyId> parts = {first}; // each summand
  std::vector<bool> added = {true};    // and whether it is added
  while (at_punct('+') || at_punct('-')) {
    added.push_back(peek().text[0] == '+');
    ++pos_;
    MARBLE_CO_TRY(rhs, (co_await visit(&PolyReader::term, this)));
    parts.push_back(rhs);
  }
  MARBLE_CO_TRY(sort, joined(ctx_, parts, &meter_));
  std::vector<Term> terms;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    for (const Term &t : ctx_.terms(parts[i])) {
      terms.push_back(added[i] ? t : Term{.coefficient = -t.coefficient, .monomial = t.monomial});
    }
  }
  co_return sum_terms(ctx_, std::move(terms), sort, &meter_);
}

PolyReader::Step<PolyId> PolyReader::term() {
  MARBLE_CO_TRY(first, (co_await visit(&PolyReader::unary, this)));
  std::vector<PolyId> run = {first};  // the factors since the last division
  std::vector<std::uint32_t> offsets; // their `*`s
  while (at_punct('*') || at_punct('/')) {
    const bool times = peek().text[0] == '*';
    const std::uint32_t offset = peek().offset;
    ++pos_;
    MARBLE_CO_TRY(rhs, (co_await visit(&PolyReader::unary, this)));
    if (times) {
      run.push_back(rhs);
      offsets.push_back(offset);
      continue;
    }
    MARBLE_CO_TRY(out, product(run, offsets));
    const std::optional<Rational> divisor = ctx_.constant_value(rhs);
    if (!divisor.has_value() || divisor->is_zero()) {
      co_return error_at(offset, ErrorCode::parse, "a polynomial is divided only by a nonzero number, not {}",
                         ctx_.text(rhs));
    }
    MARBLE_CO_TRY(quotient, checked(scale(ctx_, out, *divide(Rational(1), *divisor), &meter_), offset));
    run = {quotient};
    offsets.clear();
  }
  co_return product(run, offsets);
}

// The product of `run`. Of monomials, built at once (monomials_product); else a factor at a time.
std::expected<PolyId, Error> PolyReader::product(std::vector<PolyId> run, std::span<const std::uint32_t> offsets) {
  if (run.size() == 1 || !std::ranges::all_of(run, [&](PolyId p) { return ctx_.terms(p).size() == 1; })) {
    PolyId out = run.front();
    for (std::size_t i = 1; i < run.size(); ++i) {
      MARBLE_ASSIGN_OR_RETURN(out, checked(mul_within(ctx_, out, run[i], meter_), offsets[i - 1]));
    }
    return out;
  }
  return checked(monomials_product(ctx_, std::move(run), meter_), offsets.front());
}

PolyReader::Step<PolyId> PolyReader::unary() {
  if (std::cmp_greater(++depth_, kMaxLevels)) {
    co_return refuse_deeper_nesting();
  }
  std::expected<PolyId, Error> out;
  if (at_punct('-')) { // scaled by -1 under the meter, as a division is
    const std::uint32_t minus = peek().offset;
    ++pos_;
    out = (co_await visit(&PolyReader::unary, this)).and_then([&](PolyId p) {
      return checked(scale(ctx_, p, Rational(-1), &meter_), minus);
    });
  } else {
    out = co_await visit(&PolyReader::power, this);
  }
  --depth_;
  co_return out;
}

std::unexpected<Error> PolyReader::refuse_deeper_nesting() const {
  return over_resource("math.levels", "levels", depth_, kMaxLevels,
                       std::format("the expression nests deeper than {} levels", kMaxLevels), peek().offset);
}

PolyReader::Step<PolyId> PolyReader::power() {
  const std::uint32_t base_offset = peek().offset;
  MARBLE_CO_TRY(base, (co_await visit(&PolyReader::primary, this)));
  if (!at_punct('^')) {
    co_return base;
  }
  const std::uint32_t caret = peek().offset;
  ++pos_;
  // An exponent is an index value: 7/7 - q is the index 1 - q, so that its power is one symbol however written.
  MARBLE_CO_TRY(exponent, (co_await read_as(Sort::index, &PolyReader::unary)));
  co_return power_of(base, base_offset, exponent, caret);
}

std::expected<PolyId, Error> PolyReader::power_of(PolyId base, std::uint32_t base_offset, PolyId exponent,
                                                  std::uint32_t caret) {
  if (expected_ == Sort::index) { // the index power, built as the operation pow is: its base an integer too
    MARBLE_TRY(integer, checked(as_index(ctx_, base, meter_), base_offset));
    const std::array args = {integer, exponent};
    return checked(opaque_within(ctx_, OpaqueOp::pow, args, {}, meter_), caret);
  }
  const std::optional<PowerBase> power_base = power_base_of(ctx_, base);
  const SymbolId *param = power_base.has_value() ? std::get_if<SymbolId>(&*power_base) : nullptr;
  // Laurent powers: a prime's, and a parameter's nonzero on the domain (minimum at least 1).
  const bool laurent =
      power_base.has_value() && (param == nullptr || ctx_.domain().minimum(ctx_.data(*param).name) >= Integer(1));
  // a literal's power past any number is its primes' powers (constant_power; a positive literal's by power_within, a
  // Laurent power below 0: 2^(2^100)), never refused for its exponent's size
  const std::optional<Rational> constant = ctx_.constant_value(exponent);
  const std::optional<Rational> b = ctx_.constant_value(base);
  const bool past =
      b.has_value() && constant.has_value() && constant->is_integer() && past_any_number(*b, constant->numerator());
  if (const std::optional<Rational> &k = constant; k.has_value() && !(laurent && k->sign() < 0) && !(past && laurent)) {
    if (!k->is_integer() || k->sign() < 0) {
      return fail(ErrorCode::domain, std::format("the exponent {} is not a natural number", k->text()), caret);
    }
    if (b.has_value() && folds_as_constant(*b, k->numerator())) {
      // 0, 1 and -1 at a natural exponent of any size their value; a negative or a fractional literal's power past any
      // number scalar, as a positive one's
      return checked(constant_power(ctx_, *b, exponent, past ? Sort::scalar : ctx_.sort(base), meter_), caret);
    }
    const std::optional<std::uint64_t> natural =
        k->numerator().as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
    if (!natural.has_value() || *natural > kMaxExponent) {
      return meter_.over("math.exponent", "exponent", natural, kMaxExponent,
                         std::format("the exponent {} is too large", k->text()), caret);
    }
    return checked(pow_within(ctx_, base, static_cast<std::uint32_t>(*natural), meter_), caret);
  }
  if (power_base.has_value()) { // a prime's power, Laurent for every integer exponent, or a parameter's (power_within)
    return checked(power_within(ctx_, *power_base, exponent, meter_), caret);
  }
  return fail(ErrorCode::parse,
              std::format("a power with a symbolic exponent has a positive integer or a parameter as its base, "
                          "not {}; write pow(base, exponent)",
                          ctx_.text(base)),
              base_offset);
}

} // namespace detail

std::expected<PolyId, Error> Context::parse(std::string_view text, std::optional<Sort> sort) {
  return detail::metered(*this, [&]() -> std::expected<PolyId, Error> {
    if (sort == Sort::tuple) {
      return fail(ErrorCode::misuse, "a polynomial's sort is index or scalar, not tuple");
    }
    std::expected<std::vector<detail::Token>, Error> tokens = detail::tokenize(text);
    if (!tokens.has_value()) {
      return std::unexpected(std::move(tokens).error());
    }
#if MARBLE_MEASURE_SELFTEST
    if (unmetered_loop_in_parse_runs()) { // the measure build's self-test (Measure.h): every pair of tokens, no step
      std::uint64_t equalPairs = 0;
      for (const detail::Token &first : *tokens) {
        for (const detail::Token &second : *tokens) {
          equalPairs += first.text == second.text ? 1 : 0;
        }
      }
      (void)equalPairs;
    }
#endif
    std::uint64_t digits = 0; // a literal's digits are converted, at a cost of their own
    for (const detail::Token &token : *tokens) {
      digits += token.kind == detail::TokenKind::number ? token.text.size() : 0;
    }
    MARBLE_RETURN_IF_ERROR(detail::meter_of(*this).spend_ops(SaturatingCount(tokens->size()) * detail::kTextTokenOps +
                                                                 SaturatingCount(digits) * detail::kDigitOps,
                                                             "reading a text"));
    // A broken invariant met while reading is this read's error; one an earlier operation recorded is not.
    const std::uint64_t recorded = store_->internal_errors;
    detail::PolyReader parser(this, *std::move(tokens),
                              sort.value_or(Sort::scalar)); // as written, read by the scalar rules
    MARBLE_TRY(out, parser.all());
    if (store_->internal_errors != recorded) {
      return std::unexpected(*store_->latest_internal_error);
    }
    return sort == Sort::scalar ? detail::scalar_within(*this, out, &detail::meter_of(*this)) : out;
  });
}

} // namespace marble::math
