// Number-theoretic readings of a closed value (ExactExpr.h), taken from its form rather than its digits. two_adic
// gives v and u mod 2^w for the value 2^v·u, u odd, by modular arithmetic, so a power past the bits budget, such as
// 2^(2^25), is read through its exponent and never built. residue gives the value modulo an integer the same way, and
// ceil_log2 reads ⌈log₂⌉ off a ball; mod and the register functions (ExactForms.cpp) read values through these. Runs
// of ones are read in ExactOnes.cpp.

#include "marble/math/TraversalFrame.h"

#include <flint/arb.h>
#include <flint/fmpz.h>

#include <limits>
#include <map>

#include "ExactDecider.h"
#include "Metered.h"
#include "Residues.h"
#include "marble/math/Denotation.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

using TwoAdic = ExactExprs::TwoAdic;

// 1/u mod 2^w for an odd u.
Integer inverse(const Integer &u, std::uint64_t w) {
  Integer out;
  const Integer m = power2(w);
  fmpz_invmod(out.raw(), modulo_power2(u, w).raw(), m.raw());
  return out;
}

// The reading of a nonzero rational p/q: v = tz(p) − tz(q), u = p′/q′ mod 2^w for the odd parts p′ and q′.
TwoAdic ofNumber(const Rational &r, std::uint64_t w) {
  const std::uint64_t tp = trailing_zeros(r.numerator());
  const std::uint64_t tq = trailing_zeros(r.denominator());
  return TwoAdic{.valuation = Integer(static_cast<std::int64_t>(tp)) - Integer(static_cast<std::int64_t>(tq)),
                 .unit = modulo_power2(
                     divexact(r.numerator(), power2(tp)) * inverse(divexact(r.denominator(), power2(tq)), w), w)};
}

struct TwoAdicRequest {
  XId value;
  std::uint64_t width;
  // Present when combining the operands already read at this width. Widening requests an operand again.
  const std::vector<TwoAdic> *terms = nullptr;
};
using TwoAdicFrame = TraversalFrame<TwoAdicRequest, std::optional<TwoAdic>>;

// The reading of Σ 2^(v_i)·u_i = 2^m·U, m the least v_i, U = Σ 2^(v_i − m)·u_i. Terms whose valuations tie may
// cancel, so U is read to ever more bits (`term(i, W)` reads term i at W bits) until its valuation and w bits past it
// are known; nullopt past `most` bits.
TwoAdicFrame ofSum(std::span<const XId> args, const std::vector<TwoAdic> &terms, std::uint64_t w, std::uint64_t most) {
  Integer least = terms.front().valuation;
  for (const TwoAdic &t : terms) {
    least = std::min(least, t.valuation);
  }
  if (w > most) {
    co_return std::nullopt;
  }
  for (std::uint64_t wide = w;; wide = wide > most / 2 ? most : 2 * wide) { // doubling, the last step `most` itself
    Integer sum(0);
    for (std::size_t i = 0; i < terms.size(); ++i) {
      const std::optional<std::uint64_t> shift =
          (terms[i].valuation - least).as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
      if (!shift || *shift >= wide) {
        continue; // 0 mod 2^wide
      }
      const std::optional<TwoAdic> t =
          wide == w ? std::optional(terms[i]) : (co_await TwoAdicRequest{.value = args[i], .width = wide});
      if (!t) {
        co_return std::nullopt;
      }
      sum = modulo_power2(sum + t->unit * power2(static_cast<std::uint64_t>(*shift)), wide);
    }
    if (!sum.is_zero()) {
      const std::uint64_t tz = trailing_zeros(sum);
      if (wide - tz >= w) {
        co_return TwoAdic{.valuation = least + Integer(static_cast<std::int64_t>(tz)),
                          .unit = modulo_power2(divexact(sum, power2(tz)), w)};
      }
    }
    if (wide == most) {
      co_return std::nullopt;
    }
  }
}

} // namespace

std::optional<ExactExprs::TwoAdic> ExactExprs::two_adic(XId c, std::uint64_t w) {
  if (!closed(c)) {
    return std::nullopt;
  }
  std::map<std::pair<std::uint32_t, std::uint64_t>, std::optional<TwoAdic>> memo;
  const std::uint64_t most = ctx_.budget().number_bits;
  // memoized, so each node is read once at each precision W ≥ 1
  const auto read = [&](XId at, std::uint64_t width) -> TwoAdicFrame {
    if (const auto found = memo.find({at.value, width}); found != memo.end()) {
      co_return found->second;
    }
    charge(SaturatingCount(1 + (width / 64)));
    if (detail::meter_of(ctx_).refusal().has_value()) { // past the work limit: no reading
      co_return std::nullopt;
    }
    const Node &n = nodes_[at.value];
    std::optional<TwoAdic> out;
    if (n.op == XOp::number) {
      if (!n.number.is_zero()) {
        out = ofNumber(n.number, width);
      }
    } else if (n.op == XOp::mul || n.op == XOp::quotient) {
      out = TwoAdic{.valuation = Integer(0), .unit = Integer(1)};
      for (std::size_t i = 0; i < n.args.size() && out; ++i) {
        const std::optional<TwoAdic> f = (co_await TwoAdicRequest{.value = n.args[i], .width = width});
        const bool divides = n.op == XOp::quotient && i == 1;
        out = f ? std::optional(
                      TwoAdic{.valuation = divides ? out->valuation - f->valuation : out->valuation + f->valuation,
                              .unit = modulo_power2(out->unit * (divides ? inverse(f->unit, width) : f->unit), width)})
                : std::nullopt;
      }
    } else if (n.op == XOp::pow) {
      const std::optional<Rational> k = rational(n.args[1]);
      const std::optional<TwoAdic> b =
          k && k->is_integer() ? (co_await TwoAdicRequest{.value = n.args[0], .width = width}) : std::nullopt;
      if (b) { // (2^v·u)^k = 2^(k·v)·u^k, u^k by modular exponentiation
        const Integer exponent = k->numerator();
        const std::expected<Integer, Error> unit =
            detail::power_residue(exponent.sign() < 0 ? inverse(b->unit, width) : b->unit, math::abs(exponent),
                                  power2(width), detail::meter_of(ctx_));
        if (unit.has_value()) {
          out = TwoAdic{.valuation = exponent * b->valuation, .unit = *unit};
        }
      }
    } else if (n.op == XOp::add) {
      std::vector<TwoAdic> terms;
      for (const XId t : n.args) {
        if (std::optional<TwoAdic> term = (co_await TwoAdicRequest{.value = t, .width = width})) {
          terms.push_back(*std::move(term));
        }
      }
      if (terms.size() == n.args.size()) {
        out = co_await TwoAdicRequest{.value = at, .width = width, .terms = &terms};
      }
    }
    memo.emplace(std::pair(at.value, width), out);
    co_return out;
  };
  return TwoAdicFrame::run({.value = c, .width = std::max<std::uint64_t>(w, 1)}, [&](TwoAdicRequest request) {
    return request.terms ? ofSum(nodes_[request.value.value].args, *request.terms, request.width, most)
                         : read(request.value, request.width);
  });
}

std::optional<Integer> ExactExprs::residue(XId c, const Integer &m) {
  if (!closed(c) || m.sign() <= 0) {
    return std::nullopt;
  }
  std::map<std::uint32_t, std::optional<Integer>> memo;
  // each node once: sums and products from their operands' residues, powers by modular exponentiation
  using Walk = TraversalFrame<XId, std::optional<Integer>>;
  return Walk::run(c, [&](XId at) -> Walk {
    if (const auto found = memo.find(at.value); found != memo.end()) {
      co_return found->second;
    }
    charge(SaturatingCount(1 + (m.bits() / 64)));
    if (detail::meter_of(ctx_).refusal().has_value()) {
      co_return std::nullopt;
    }
    const Node &n = nodes_[at.value];
    std::optional<Integer> out;
    if (n.op == XOp::number) {
      if (n.number.is_integer()) {
        out = denotation::mod(n.number.numerator(), m);
      }
    } else if (n.op == XOp::add || n.op == XOp::mul) {
      out = Integer(n.op == XOp::add ? 0 : 1);
      for (const XId a : n.args) {
        const std::optional<Integer> r = (co_await a);
        if (!r) {
          out.reset();
          break;
        }
        out = denotation::mod(n.op == XOp::add ? *out + *r : *out * *r, m);
      }
    } else if (n.op == XOp::pow) {
      const std::optional<Rational> k = rational(n.args[1]);
      const std::optional<Integer> b = k && k->is_integer() && k->sign() >= 0 ? (co_await n.args[0]) : std::nullopt;
      if (b) {
        const std::expected<Integer, Error> r = detail::power_residue(*b, k->numerator(), m, detail::meter_of(ctx_));
        if (r.has_value()) {
          out = *r;
        }
      }
    }
    memo.emplace(at.value, out);
    co_return out;
  });
}

std::optional<Integer> ExactExprs::ceil_log2(XId m) {
  if (!closed(m) || decider().real_by_form(m) != Truth::yes) {
    return std::nullopt;
  }
  for (const std::int64_t bits : kEnclosureBits) {
    const arb_struct *v = acb_realref(decider().enclose(m, bits).get());
    if (arb_is_finite(v) == 0 || arb_is_positive(v) == 0) {
      continue;
    }
    arb_t lg;
    arb_init(lg);
    arb_log_base_ui(lg, v, 2, bits);
    const std::optional<IntegerEnds> ceilings =
        integer_ends(lg, bits, ctx_.budget().number_bits, ARF_RND_CEIL, ARF_RND_CEIL);
    arb_clear(lg);
    // both ends of log₂ m with one ceiling: every point between has it, ⌈log₂ m⌉ included
    if (ceilings.has_value() && ceilings->lower == ceilings->upper) {
      return ceilings->upper;
    }
  }
  return std::nullopt;
}

} // namespace marble::math
