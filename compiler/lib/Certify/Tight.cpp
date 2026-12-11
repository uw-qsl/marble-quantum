// The certificate of *tight* for a rational function of one parameter (Tight.h).

#include "Certify/Tight.h"

#include <algorithm>
#include <array>
#include <string_view>
#include <utility>

#include "Certify/Decided.h"
#include "Certify/RationalFunction.h"
#include "Certify/Ring.h"
#include "Certify/Scale.h"
#include "Certify/SharedAnswers.h"
#include "marble/math/Rational.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::certify {

using math::Integer;
using math::PolyId;
using math::Rational;
using math::XId;

namespace {

// The constant of a term's powers of 2: the sum of their exponents' constants, each times the factor's exponent.
Integer offsetOf(const math::Context &ctx, const math::Term &term) {
  Integer out(0);
  for (const math::Factor &f : ctx.factors(term.monomial)) {
    if (const std::optional<PowerOfTwo> two = powerOfTwo(ctx, ctx.data(f.symbol)); two && two->offset.is_integer()) {
      out += two->offset.numerator() * Integer(static_cast<std::int64_t>(f.exponent));
    }
  }
  return out;
}

// The least exponent of the parameter `param` over p's terms: p is param to it times a polynomial of lower degree.
std::uint32_t leastPower(const math::Context &ctx, PolyId p, std::string_view param) {
  std::optional<std::uint32_t> least;
  for (const math::Term &t : ctx.terms(p)) {
    std::uint32_t power = 0;
    for (const math::Factor &f : ctx.factors(t.monomial)) {
      const math::Symbol &s = ctx.data(f.symbol);
      power += s.kind == math::SymbolKind::param && s.name == param ? f.exponent : 0;
    }
    least = std::min(least.value_or(power), power);
  }
  return least.value_or(0);
}

// p over param^power, which divides each of its terms: their exponents of param lowered by power.
std::optional<PolyId> overPower(math::Context &ctx, const Ring &ring, PolyId p, std::string_view param,
                                std::uint32_t power) {
  if (power == 0) {
    return p;
  }
  std::optional<PolyId> out = ctx.constant(Rational(0));
  for (const math::Term &t : ctx.terms(p)) {
    std::optional<PolyId> term = ctx.constant(t.coefficient);
    for (const math::Factor &f : ctx.factors(t.monomial)) {
      const math::Symbol &s = ctx.data(f.symbol);
      const std::uint32_t exponent =
          s.kind == math::SymbolKind::param && s.name == param ? f.exponent - power : f.exponent;
      const std::optional<PolyId> factor =
          exponent == 0 ? std::optional(ctx.constant(Rational(1))) : ring.compactPower(ctx.symbol(f.symbol), exponent);
      term = term && factor ? ring.mul(*term, *factor) : std::nullopt;
    }
    out = out && term ? ring.add(*out, *term) : std::nullopt;
  }
  return out;
}

struct PolynomialParameters {
  llvm::SmallVector<std::string_view, 2> names;
  llvm::SmallVector<std::string_view, 2> varying;
};

void rememberParameter(llvm::SmallVectorImpl<std::string_view> &names, std::string_view name) {
  if (names.size() < 2 && !llvm::is_contained(names, name)) {
    names.push_back(name);
  }
}

// In a nonzero ordinary polynomial product, the largest and smallest powers of each variable
// are sums of the corresponding powers in the factors. A sum of nonnegative coefficients
// keeps each summand's powers. A variable therefore stays present after multiplying by any
// other nonzero polynomial, and stays after removing a monomial if its powers differ.
std::optional<PolynomialParameters> polynomialParameters(const math::ExactExprs &exact, XId root) {
  using math::XOp;
  const auto &ctx = exact.context();
  PolynomialParameters out;
  using Visit = std::pair<XId, bool>;
  llvm::SmallVector<Visit> pending{{root, false}};
  llvm::DenseSet<std::uint64_t> seen;
  while (!pending.empty()) {
    const auto [value, inSum] = pending.pop_back_val();
    const auto key = (std::uint64_t{value.value} << 1U) | std::uint64_t{inSum};
    if (!seen.insert(key).second) {
      continue;
    }
    const auto &entry = exact.node(value);
    if (entry.op == XOp::number) {
      if (entry.number.is_zero() || (inSum && entry.number.sign() < 0)) {
        return std::nullopt;
      }
      continue;
    }
    if (entry.op == XOp::mul || entry.op == XOp::add) {
      if (!ctx.spend_ops(math::SaturatingCount(1 + entry.args.size()) * kLookupOps, "reading polynomial factors")) {
        return std::nullopt;
      }
      for (const auto operand : entry.args) {
        pending.emplace_back(operand, inSum || entry.op == XOp::add);
      }
      continue;
    }
    if (entry.op == XOp::pow) {
      const auto exponent = exact.rational(entry.args[1]);
      if (!exponent || !exponent->is_integer() || exponent->sign() <= 0) {
        return std::nullopt;
      }
      pending.emplace_back(entry.args[0], inSum);
      continue;
    }
    if (entry.op != XOp::size) {
      return std::nullopt;
    }
    const auto terms = ctx.terms(PolyId(entry.leaf));
    if (terms.empty()) {
      return std::nullopt;
    }
    struct Powers {
      std::string_view name;
      std::uint32_t exponent;
      std::size_t terms;
      bool different = false;
    };
    llvm::SmallDenseMap<std::uint32_t, Powers, 4> powers;
    for (const auto &term : terms) {
      if (inSum && term.coefficient.sign() < 0) {
        return std::nullopt;
      }
      const auto monomial = ctx.factors(term.monomial);
      if (!ctx.spend_ops(math::SaturatingCount(1 + monomial.size()) * kLookupOps, "reading polynomial factors")) {
        return std::nullopt;
      }
      for (const auto &power : monomial) {
        const auto &symbol = ctx.data(power.symbol);
        if (symbol.kind != math::SymbolKind::param) {
          return std::nullopt;
        }
        rememberParameter(out.names, symbol.name);
        const auto at =
            powers
                .try_emplace(power.symbol.value(), Powers{.name = symbol.name, .exponent = power.exponent, .terms = 0})
                .first;
        ++at->second.terms;
        at->second.different |= at->second.exponent != power.exponent;
      }
    }
    for (const auto &[symbol, found] : powers) {
      if (found.different || found.terms != terms.size()) {
        rememberParameter(out.varying, found.name);
      }
    }
  }
  return out;
}

bool readsSeveralParameters(const math::ExactExprs &exact, XId top, XId bottom, bool removesMonomial) {
  using math::XOp;
  const auto composite = [&](XId value) {
    const auto op = exact.node(value).op;
    return op == XOp::add || op == XOp::mul || op == XOp::pow;
  };
  if (!composite(top) && !composite(bottom)) {
    return false;
  }
  const auto first = polynomialParameters(exact, top);
  const auto second = polynomialParameters(exact, bottom);
  const auto hasTwo = [](const auto &value, bool varying) {
    return value && (varying ? value->varying : value->names).size() == 2;
  };
  // A pair of ordinary polynomials requires no sign assertions during reading. The reader
  // only removes a monomial if an earlier sign assertion has identified its parameter.
  if (first && second) {
    return hasTwo(first, false) || hasTwo(second, false) ||
           (!first->names.empty() && !second->names.empty() && first->names.front() != second->names.front());
  }
  return hasTwo(first, removesMonomial) || hasTwo(second, removesMonomial);
}

// A fault met putting the consts in (a host function's: none occurs in α or a bound) noted to be reported with
// the certificate; a refusal leaves the question unanswered.
void noteFault(Failures &failures, const std::expected<XId, math::Error> &first,
               const std::expected<XId, math::Error> &second) {
  for (const std::expected<XId, math::Error> *e : {&first, &second}) {
    if (!e->has_value() && math::implementation_fault(e->error().code)) {
      failures.note(e->error());
    }
  }
}

} // namespace

std::optional<TightCertificate> tightByLimit(math::ExactExprs &x, Failures &failures, XId alpha, XId lo,
                                             const math::Names &names, FractionReader::Products *products) {
  const std::expected<XId, math::Error> a = x.with_consts(alpha, names);
  const std::expected<XId, math::Error> l = x.with_consts(lo, names);
  if (!a || !l) {
    noteFault(failures, a, l);
    return std::nullopt;
  }
  FractionReader read(x, failures, products);
  // Strip a common positive, fixed scale before reading the polynomial coefficients.
  const Scaled upper = scaled(x, *a);
  const Scaled lower = scaled(x, *l);
  const bool shareScale = upper.rest == lower.rest && x.positive_form(upper.rest);
  const XId topValue = shareScale ? upper.scale : *a;
  const XId bottomValue = shareScale ? lower.scale : *l;
  const auto signRequired = read.signRequired(topValue, bottomValue);
  if (!signRequired || readsSeveralParameters(x, topValue, bottomValue, *signRequired)) {
    return std::nullopt;
  }
  const std::optional<Fraction> fl = read.read(bottomValue);
  const std::optional<Fraction> fa = fl ? read.read(topValue) : std::nullopt;
  if (!fa || !fl) {
    return std::nullopt;
  }
  math::Context &ctx = x.context();
  const Ring ring(ctx, failures);
  // α/lo = P/Q with P = α.num·lo.den and Q = α.den·lo.num, all denominators and lo positive
  std::optional<PolyId> p = ring.mul(fa->num, fl->den);
  std::optional<PolyId> q = ring.mul(fa->den, fl->num);
  if (!p || !q) {
    return std::nullopt;
  }
  // a power of the parameter both share leaves the ratio, and its sign where the parameter is positive: N^k in α's and
  // lo's denominators, of k scales by 1/N, made P and Q of degree k for every sign the search below asks
  const bool positiveParameter = !read.param().empty() && ctx.domain().minimum(read.param()) >= Integer(1);
  if (positiveParameter) {
    const std::uint32_t shared = std::min(leastPower(ctx, *p, read.param()), leastPower(ctx, *q, read.param()));
    p = overPower(ctx, ring, *p, read.param(), shared);
    q = overPower(ctx, ring, *q, read.param(), shared);
    if (!p || !q) {
      return std::nullopt;
    }
  }
  read.positive().insert(read.positive().end(), {fa->den, fl->den, fl->num});
  // equal polynomials: α/lo = 1 at every size where the signs hold (C = 1); compared as values, each embedded in the
  // scalars, since a reading's sort is how it was built (α's 1/2·2^n is scalar, lo's 2^n index: one value)
  const bool equal = ctx.to_scalar(*p) == ctx.to_scalar(*q);
  const std::optional<math::Term> top = read.dominant(*p);
  const std::optional<math::Term> bottom = read.dominant(*q);
  if (!top || !bottom || read.param().empty()) {
    return std::nullopt;
  }
  const std::optional<Weight> wp = read.weight(*top);
  const std::optional<Weight> wq = read.weight(*bottom);
  if (!wp || !wq || !(*wp == *wq)) {
    return std::nullopt; // α/lo grows (or α is below lo): not a limit
  }
  const std::expected<Rational, math::Error> ratio = math::divide(top->coefficient, bottom->coefficient);
  if (!ratio || ratio->sign() <= 0) {
    return std::nullopt;
  }
  // The limit is the ratio times 2^Δ, Δ the difference of the dominant terms' powers' constants (a prime's power keeps
  // its constant: 2^(n - 1) over 2^n is 1/2). Where 16 · limit < 1, C is 1/16 with no 2^Δ built; else a Δ < 0 is at
  // most the ratio's bits, and a Δ > 0 builds 2^Δ up to kMostNumberBits (past it, no certificate).
  const Integer delta = offsetOf(ctx, *top) - offsetOf(ctx, *bottom);
  const Rational sixteenth = *Rational::fraction(Integer(1), Integer(16));
  Rational limit = *ratio;
  if (!delta.is_zero()) {
    const std::array<std::pair<Rational, Integer>, 2> below = {
        {{*ratio * Rational(16), delta}, {Rational(-1), Integer(0)}}};
    if (delta.sign() < 0 && math::sign_of_powers_of_two(below) < 0) {
      limit = Rational(0); // floor(16 · limit) is 0
    } else {
      const std::optional<std::uint64_t> size = math::abs(delta).as_natural_at_most(math::kMostNumberBits);
      if (!size) {
        return std::nullopt; // a limit past any number (kMostNumberBits, fixed: no budget decides it)
      }
      const Rational power(math::power2(*size));
      limit = delta.sign() > 0 ? limit * power : *math::divide(limit, power);
    }
  }
  // C: 1 where α/lo is 1; else the limit rounded up to a multiple of 1/16, one step beyond where it is one
  const Rational c = equal ? Rational(1) : Rational(math::floor(limit * Rational(16)) + Integer(1)) * sixteenth;
  const std::optional<PolyId> cq = ring.scale(*q, c);
  const std::optional<PolyId> slack = cq ? ring.sub(*cq, *p) : std::nullopt;
  if (!slack) {
    return std::nullopt;
  }
  std::vector<PolyId> nonneg = read.nonnegative();
  nonneg.push_back(*slack);
  std::vector<PolyId> positive = read.positive();
  // each sign asked of the polynomial over its own power of the parameter, positive there (leastFrom takes each over
  // its content)
  for (std::vector<PolyId> *list : {&nonneg, &positive}) {
    for (PolyId &each : *list) {
      if (positiveParameter) {
        each = overPower(ctx, ring, each, read.param(), leastPower(ctx, each, read.param())).value_or(each);
      }
    }
  }
  const std::optional<Thresholds> from = leastFrom(ctx, failures, nonneg, positive);
  return from ? std::optional(TightCertificate{.constant = c, .from = *from}) : std::nullopt;
}

bool ratioUnbounded(math::ExactExprs &x, Failures &failures, XId alpha, XId hi, const math::Names &names,
                    FractionReader::Products *products) {
  const std::expected<XId, math::Error> a = x.with_consts(alpha, names);
  const std::expected<XId, math::Error> h = x.with_consts(hi, names);
  if (!a || !h) {
    noteFault(failures, a, h);
    return false;
  }
  const Scaled top = scaled(x, *a);
  const Scaled bottom = scaled(x, *h);
  const std::optional<Rational> positive = x.rational(bottom.rest);
  if (!positive || positive->sign() <= 0) {
    return false; // hi's constant factor is not a positive number
  }
  FractionReader read(x, failures, products);
  if (!read.signRequired(top.scale, bottom.scale) || readsSeveralParameters(x, top.scale, bottom.scale, false)) {
    return false;
  }
  const std::optional<Fraction> fh = read.read(bottom.scale);
  const std::optional<Fraction> fa = fh ? read.read(top.scale) : std::nullopt;
  if (!fa || !fh) {
    return false;
  }
  // α.scale/hi.scale = (a.num·h.den)/(a.den·h.num): the dominant terms' weights decide
  math::Context &ctx = x.context();
  const Ring ring(ctx, failures);
  const std::optional<PolyId> p = ring.mul(fa->num, fh->den);
  const std::optional<PolyId> q = ring.mul(fa->den, fh->num);
  if (!p || !q) {
    return false;
  }
  const std::optional<math::Term> tp = read.dominant(*p);
  const std::optional<math::Term> tq = read.dominant(*q);
  const std::optional<Weight> wp = tp ? read.weight(*tp) : std::nullopt;
  const std::optional<Weight> wq = tq ? read.weight(*tq) : std::nullopt;
  return wp && wq && *wq < *wp && tp->coefficient.sign() > 0 && tq->coefficient.sign() > 0;
}

} // namespace marble::certify
