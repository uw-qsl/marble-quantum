// The σ₁ certificate's circulants (Certifier.h): a class's matrix read as a sum of cyclic shifts through its nodes,
// and the lower bounds of its symbol at the characters t = 0 and t = π.

#include <format>
#include <functional>

#include "Certify/Certifier.h"
#include "Certify/Decided.h"
#include "Certify/Ring.h"
#include "Certify/Thresholds.h"
#include "Saturate/Stencil.h"

namespace marble::certify {

using math::XId;

std::optional<Symbol> Certifier::symbolOf(saturate::ClassId c) {
  return symbols_.get(selector_.canonical(c), [&] { return symbolReader_.of(c); });
}

std::optional<std::pair<bool, XId>> Certifier::signedForm(XId t) {
  if (x_.positive_form(t)) {
    return std::pair(true, t);
  }
  const math::ExactExprs::Node &n = x_.node(t);
  if (n.op == math::XOp::number) {
    return n.number.sign() < 0 ? std::optional(std::pair(false, x_.number(-n.number))) : std::nullopt;
  }
  if (n.op == math::XOp::size) { // an index polynomial −p with p at least 0 by its form: its magnitude p
    math::Context &ctx = x_.context();
    const std::optional<math::PolyId> negated = ring_.sub(ctx.constant(math::Rational(0)), math::PolyId(n.leaf));
    if (!negated) {
      return std::nullopt;
    }
    const XId magnitude = x_.size(*negated);
    return x_.positive_form(magnitude) ? std::optional(std::pair(false, magnitude)) : std::nullopt;
  }
  if (n.op != math::XOp::mul) {
    return std::nullopt;
  }
  math::Rational numbers(1);
  std::vector<XId> rest;
  for (const XId a : n.args) {
    const math::ExactExprs::Node &f = x_.node(a);
    if (f.op == math::XOp::number) {
      numbers *= f.number;
    } else if (x_.positive_form(a)) {
      rest.push_back(a);
    } else {
      return std::nullopt;
    }
  }
  if (numbers.sign() >= 0) {
    return std::nullopt; // positive_form would have said so; or 0
  }
  rest.push_back(x_.number(-numbers));
  return std::pair(false, x_.mul(rest));
}

void Certifier::circulant(const Symbol &symbol, Facts &out) {
  const math::Context &ctx = selector_.queries().context();
  // each modulus even from where (divisibleFrom), the character at π a frequency of every component there
  Thresholds from;
  bool even = true;
  for (const math::PolyId m : symbol.moduli) {
    std::optional<Thresholds> where = divisibleFrom(ctx, m, 1);
    even = even && where.has_value();
    if (where) {
      from = laterOf(std::move(from), *where);
    }
  }
  for (const bool pi : {false, true}) {
    if (pi && !even) {
      continue;
    }
    std::vector<XId> terms;
    for (const auto &[d, c] : symbol.terms) {
      bool odd = false;
      for (const math::Integer &dj : d) {
        odd = odd != (pi && math::bit(dj, 0));
      }
      terms.push_back(odd ? x_.neg(c) : c);
    }
    // |a(t)|: where every term has one sign by its form, the sum of their magnitudes (a positive form, whose growth
    // the classes read: 4^n + 2·4^n + 4^n), else the modulus of the sum
    std::vector<XId> magnitudes;
    std::optional<bool> sign; // true: every term positive; false: every one negative
    bool same = true;
    for (const XId t : terms) {
      const std::optional<std::pair<bool, XId>> signed_ = signedForm(t);
      same = same && signed_ && (!sign || *sign == signed_->first);
      if (!same) {
        break;
      }
      sign = signed_->first;
      magnitudes.push_back(signed_->second);
    }
    const XId magnitude = same && sign ? x_.add(magnitudes) : x_.abs(x_.add(terms));
    out.lo.push_back(Bound{.value = magnitude,
                           .rule = pi ? "the circulant's symbol at the character t = π on every component"
                                      : "the circulant's symbol at t = 0 (the uniform vector)",
                           .from = pi ? from : Thresholds{}});
  }
  // The trace bound at k = 1, Parseval's: the mean of |a|² over every frequency is Σ_d |c_d|² where
  // the offsets are distinct modulo each modulus (each m_j above its offsets' span), and σ₁ is |a|'s largest: σ₁ ≥
  // √(Σ_d |c_d|²) from there. It bounds a symbol whose characters at 0 and π give 0, such as a first derivative's.
  Thresholds distinct;
  for (std::size_t j = 0; j < symbol.moduli.size(); ++j) {
    std::optional<math::Integer> low;
    std::optional<math::Integer> high;
    for (const auto &[d, c] : symbol.terms) {
      low = !low || d[j] < *low ? d[j] : *low;
      high = !high || *high < d[j] ? d[j] : *high;
    }
    // m_j ≥ span + 1, as m_j − (span + 1) ≥ 0
    const std::optional<math::PolyId> slack =
        low ? ring_.sub(symbol.moduli[j], x_.context().constant(math::Rational(*high - *low + math::Integer(1))))
            : std::nullopt;
    const std::optional<Thresholds> where = slack ? leastFrom(x_.context(), failures_, {*slack}, {}) : std::nullopt;
    if (!where) {
      return; // no threshold for this component
    }
    distinct = laterOf(std::move(distinct), *where);
  }
  std::vector<XId> squares;
  squares.reserve(symbol.terms.size());
  for (const auto &[d, c] : symbol.terms) {
    squares.push_back(x_.mul(x_.abs(c), x_.abs(c)));
  }
  if (!squares.empty()) {
    out.lo.push_back(
        Bound{.value = x_.sqrt(x_.add(squares)),
              .rule = "the circulant's mean square over its frequencies (Parseval: the trace bound, k = 1)",
              .from = std::move(distinct)});
  }
}

} // namespace marble::certify
