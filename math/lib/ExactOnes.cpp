// A closed integer's ones as runs (ExactExpr.h, ones and two_power): Σ c·2^e read from its form and normalized by
// carries and borrows over its terms, so that a power past the bits budget is read by its exponent, never built, and no
// gap between two terms is spanned bit by bit: w and popcount of 2^N − 1 at N = 2^100 (ExactForms.cpp).

#include <limits>
#include <map>
#include <utility>

#include "Metered.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Sorting.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {

namespace {

// A term c·2^e of a value's binary reading: c a nonzero integer, e an integer of any size.
struct Shifted {
  Integer exponent;
  Integer coefficient;
};
using Shifts = std::vector<Shifted>;

// The ones of v > 0 (a number of few bits) at 2^e and up, as runs appended to `out`, merged with the last where they
// touch.
void appendOnes(const Integer &v, const Integer &e, std::vector<ExactExprs::Run> &out) {
  const std::uint64_t bits = v.bits();
  for (std::uint64_t i = 0; i < bits;) {
    if (!bit(v, i)) {
      ++i;
      continue;
    }
    std::uint64_t j = i;
    while (j < bits && bit(v, j)) {
      ++j;
    }
    const Integer low = e + Integer(static_cast<std::int64_t>(i));
    const Integer high = e + Integer(static_cast<std::int64_t>(j));
    if (!out.empty() && out.back().high == low) {
      out.back().high = high;
    } else {
      out.push_back({.low = low, .high = high});
    }
    i = j;
  }
}

// Σ c_i·2^(e_i) as the runs of its ones, the lowest first, by carries and borrows from the lowest term up: a borrow
// across a gap of d is 2^d − |v|, a run of d − bits(|v|) ones above a small number, so that no gap is ever spanned bit
// by bit (2^(2^32) − 1 is the one run [0, 2^32)). nullopt where the sum is negative.
std::optional<std::vector<ExactExprs::Run>> onesOf(Shifts terms) {
  marble::sort(terms, [](const Shifted &a, const Shifted &b) { return a.exponent < b.exponent; });
  std::vector<ExactExprs::Run> out;
  Integer carry(0); // in units of the current term's power
  for (std::size_t i = 0; i < terms.size(); ++i) {
    const Integer v = terms[i].coefficient + carry;
    const Integer &e = terms[i].exponent;
    if (i + 1 == terms.size()) {
      if (v.sign() < 0) {
        return std::nullopt;
      }
      if (v.sign() > 0) {
        appendOnes(v, e, out);
      }
      break;
    }
    const Integer d = terms[i + 1].exponent - e; // at least 0
    const std::uint64_t need = math::abs(v).bits();
    const std::optional<std::uint64_t> gap =
        d.as_natural_at_most(std::numeric_limits<std::uint64_t>::max()); // none: past 64 bits, so past v's
    if (!gap || need <= *gap) {
      if (v.sign() >= 0) { // v fits below the next term
        if (v.sign() > 0) {
          appendOnes(v, e, out);
        }
        carry = Integer(0);
      } else { // a borrow of one unit of the next term: 2^d − |v| = (2^k − |v|) + run [k, d), k = bits(|v|)
        const Integer k(static_cast<std::int64_t>(need));
        const Integer low = power2(need) - math::abs(v);
        if (low.sign() > 0) {
          appendOnes(low, e, out);
        }
        if (k < d) {
          const Integer from = e + k;
          if (!out.empty() && out.back().high == from) {
            out.back().high = e + d;
          } else {
            out.push_back({.low = from, .high = e + d});
          }
        }
        carry = Integer(-1);
      }
    } else { // d below v's bits, so a small shift: v's low d bits here, the rest carried
      const auto shift = static_cast<std::uint64_t>(*gap);
      const Integer low = modulo_power2(v, shift);
      if (low.sign() > 0) {
        appendOnes(low, e, out);
      }
      carry = divexact(v - low, power2(shift));
    }
  }
  return out;
}

} // namespace

std::optional<std::vector<ExactExprs::Run>> ExactExprs::ones(XId m) {
  if (!closed(m)) {
    return std::nullopt;
  }
  std::map<std::uint32_t, std::optional<Shifts>> memo;
  // m as Σ c·2^e from its form: integers, powers of a power of 2 to integer exponents (8^N is 2^(3N)), products and
  // sums; each term charged, so that a product of sums that runs away is the meter's
  using Walk = TraversalFrame<XId, std::optional<Shifts>>;
  std::optional<Shifts> terms = Walk::run(m, [&](XId at) -> Walk {
    if (const auto found = memo.find(at.value); found != memo.end()) {
      co_return found->second;
    }
    charge(SaturatingCount(1));
    if (detail::meter_of(ctx_).refusal().has_value()) {
      co_return std::nullopt;
    }
    const Node &n = nodes_[at.value];
    std::optional<Shifts> out;
    if (n.op == XOp::number) {
      if (n.number.is_integer()) {
        out = n.number.is_zero() ? Shifts{} : Shifts{{.exponent = Integer(0), .coefficient = n.number.numerator()}};
      }
    } else if (n.op == XOp::pow) {
      const std::optional<Rational> base = rational(n.args[0]);
      const std::optional<Rational> k = rational(n.args[1]);
      if (base && k && base->is_integer() && k->is_integer() && k->sign() >= 0 && base->sign() > 0 &&
          math::popcount(base->numerator()) == 1) { // (2^s)^k = 2^(s·k)
        out = Shifts{
            {.exponent = Integer(static_cast<std::int64_t>(math::trailing_zeros(base->numerator()))) * k->numerator(),
             .coefficient = Integer(1)}};
      }
    } else if (n.op == XOp::add) {
      out = Shifts{};
      for (const XId a : n.args) {
        const std::optional<Shifts> t = (co_await a);
        if (!t) {
          out.reset();
          break;
        }
        out->insert(out->end(), t->begin(), t->end());
      }
    } else if (n.op == XOp::mul) {
      out = Shifts{{.exponent = Integer(0), .coefficient = Integer(1)}};
      for (std::size_t i = 0; i < n.args.size() && out; ++i) {
        const std::optional<Shifts> f = (co_await n.args[i]);
        if (!f) {
          out.reset();
          break;
        }
        Shifts product;
        product.reserve(out->size() * f->size());
        for (const Shifted &a : *out) {
          for (const Shifted &b : *f) {
            charge(SaturatingCount(1));
            product.push_back({.exponent = a.exponent + b.exponent, .coefficient = a.coefficient * b.coefficient});
          }
        }
        out = std::move(product);
      }
    }
    memo.emplace(at.value, out);
    co_return out;
  });
  if (!terms || detail::meter_of(ctx_).refusal().has_value()) {
    return std::nullopt;
  }
  return onesOf(*std::move(terms));
}

std::optional<std::optional<Integer>> ExactExprs::two_power(XId m) {
  if (const std::optional<Rational> r = rational(m)) { // a number: its own bits
    return r->is_integer() && r->sign() > 0 && math::popcount(r->numerator()) == 1
               ? std::optional(Integer(static_cast<std::int64_t>(math::trailing_zeros(r->numerator()))))
               : std::nullopt;
  }
  const std::optional<std::vector<Run>> runs = ones(m);
  if (!runs) {
    return std::nullopt;
  }
  return runs->size() == 1 && runs->front().high - runs->front().low == Integer(1) ? std::optional(runs->front().low)
                                                                                   : std::nullopt;
}

} // namespace marble::math
