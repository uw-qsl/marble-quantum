// Exact expressions that are quotients of polynomials in one parameter (RationalFunction.h).

#include "Certify/RationalFunction.h"

#include <limits>
#include <string_view>

#include "Certify/Decided.h"
#include "Certify/Ring.h"
#include "Certify/SharedAnswers.h"
#include "marble/math/PolynomialPower.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::certify {

using math::PolyId;
using math::Rational;
using math::XId;
using math::XOp;

namespace {

// A node read the first time, beside its look-up: the polynomials a leaf interns (Context::constant, which no meter
// charges), two look-ups (kLookupOps).
constexpr std::uint64_t kReadOps = 2 * kLookupOps;
constexpr std::string_view kReading = "reading a value as a quotient of polynomials";

} // namespace

std::optional<PolyId> Ring::compactPower(PolyId base, std::uint32_t exponent) const {
  return failures_.keep(math::expand_power_if_compact(ctx_, base, exponent)).value_or(std::nullopt);
}

std::optional<bool> FractionReader::signRequired(XId top, XId bottom) const {
  llvm::SmallVector<XId> pending{bottom, top};
  llvm::DenseSet<std::uint32_t> seen;
  bool needsSign = false;
  while (!pending.empty()) {
    const XId value = pending.pop_back_val();
    if (!seen.insert(value.value).second) {
      continue;
    }
    const auto &node = x_.node(value);
    if (node.op != XOp::size && node.op != XOp::number && node.op != XOp::add && node.op != XOp::mul &&
        node.op != XOp::quotient && node.op != XOp::pow && node.op != XOp::abs) {
      return std::nullopt;
    }
    if (!ctx_.spend_ops(math::SaturatingCount(kLookupOps) * (1 + node.args.size()), kReading)) {
      return std::nullopt;
    }
    if (node.op == XOp::pow) {
      const auto exponent = x_.rational(node.args[1]);
      if (!exponent || !exponent->is_integer()) {
        return std::nullopt;
      }
      needsSign = needsSign || exponent->sign() < 0;
    }
    needsSign = needsSign || node.op == XOp::quotient || node.op == XOp::abs;
    pending.append(node.args.begin(), node.args.end());
  }
  return needsSign;
}

std::optional<Fraction> FractionReader::read(XId e) {
  return Traversal<std::optional<Fraction>>::run(marble::visit(&FractionReader::readStep, this, e));
}

Traversal<std::optional<Fraction>> FractionReader::readStep(XId e) {
  if (!ctx_.spend_ops(math::SaturatingCount(kLookupOps), kReading)) { // the node looked up
    co_return std::nullopt;
  }
  if (const auto found = read_.find(e.value); found != read_.end()) {
    co_return found->second;
  }
  const bool product = products_ != nullptr && x_.node(e).op == XOp::mul;
  if (product) {
    if (const auto found = products_->find(e.value); found != products_->end()) {
      co_return found->second;
    }
  }
  if (!ctx_.spend_ops(math::SaturatingCount(kReadOps), kReading)) {
    co_return std::nullopt;
  }
  const std::optional<Fraction> out = co_await marble::visit(&FractionReader::readNodeStep, this, e);
  if (!ctx_.meter_refused()) { // a reading a refusal cut short is none, kept by nobody
    if (product && out && !out->needsProof) {
      products_->try_emplace(e.value, *out);
    } else {
      read_.emplace(e.value, out);
    }
  }
  co_return out;
}

bool FractionReader::charge(PolyId a, PolyId b) const {
  return ctx_
      .spend_ops(math::SaturatingCount(ctx_.terms(a).size()) * kLookupOps +
                     math::SaturatingCount(ctx_.terms(b).size()) * kLookupOps,
                 kReading)
      .has_value();
}

Traversal<std::optional<Fraction>> FractionReader::readNodeStep(XId e) {
  const math::ExactExprs::Node n = x_.node(e);
  if (n.op == XOp::number) {
    co_return Fraction{.num = ctx_.constant(n.number), .den = ctx_.constant(Rational(1))};
  }
  if (n.op == XOp::size) {
    co_return Fraction{.num = PolyId(n.leaf), .den = ctx_.constant(Rational(1))};
  }
  if (n.op == XOp::mul) {
    llvm::SmallVector<Fraction> factors;
    factors.reserve(n.args.size());
    for (const XId operand : n.args) {
      const auto factor = co_await marble::visit(&FractionReader::readStep, this, operand);
      if (!factor) {
        co_return std::nullopt;
      }
      factors.push_back(*factor);
    }
    // Pair adjacent products so a long run of small factors does not keep growing the same prefix polynomial.
    while (factors.size() > 1) {
      std::size_t made = 0;
      for (std::size_t i = 0; i + 1 < factors.size(); i += 2) {
        const auto product = multiplied(factors[i], factors[i + 1]);
        if (!product) {
          co_return std::nullopt;
        }
        factors[made++] = *product;
      }
      if (factors.size() % 2 != 0) {
        factors[made++] = factors.back();
      }
      factors.resize(made);
    }
    co_return factors.front();
  }
  if (n.op == XOp::add) {
    std::optional<Fraction> acc = (co_await marble::visit(&FractionReader::readStep, this, n.args.front()));
    for (std::size_t i = 1; acc && i < n.args.size(); ++i) {
      const std::optional<Fraction> next = (co_await marble::visit(&FractionReader::readStep, this, n.args[i]));
      acc = next ? added(*acc, *next) : std::nullopt;
    }
    co_return acc;
  }
  if (n.op == XOp::quotient) {
    const std::optional<Fraction> top = (co_await marble::visit(&FractionReader::readStep, this, n.args[0]));
    const std::optional<Fraction> bottom = (co_await marble::visit(&FractionReader::readStep, this, n.args[1]));
    co_return top &&bottom ? divided(*top, *bottom) : std::nullopt;
  }
  if (n.op == XOp::pow) {
    const std::optional<Rational> k = x_.rational(n.args[1]);
    const std::optional<Fraction> base = (co_await marble::visit(&FractionReader::readStep, this, n.args[0]));
    // the exponent's magnitude, an exponent of Context::pow
    const std::optional<std::uint64_t> magnitude =
        k && k->is_integer() ? math::abs(k->numerator()).as_natural_at_most(std::numeric_limits<std::uint32_t>::max())
                             : std::nullopt;
    if (!magnitude || !base) {
      co_return std::nullopt;
    }
    // A symbolic power remains exact even when its polynomial would cost too much to build here.
    const Fraction one{.num = ctx_.constant(Rational(1)), .den = ctx_.constant(Rational(1))};
    const auto power = raised(*base, static_cast<std::uint32_t>(*magnitude));
    co_return power && k->sign() < 0 ? divided(one, *power) : power;
  }
  if (n.op == XOp::abs) { // s·a with s the sign a has from the dominant term on, required ≥ 0
    const std::optional<Fraction> a = (co_await marble::visit(&FractionReader::readStep, this, n.args.front()));
    const std::optional<int> s = a ? eventualSign(a->num) : std::nullopt;
    if (!s) {
      co_return std::nullopt;
    }
    const std::optional<PolyId> signed_ = ring_.scale(a->num, Rational(*s));
    if (!signed_) {
      co_return std::nullopt;
    }
    nonnegative_.push_back(*signed_);
    co_return Fraction{.num = *signed_, .den = a->den, .needsProof = true};
  }
  co_return std::nullopt;
}

// The sign of p's dominant monomial.
std::optional<int> FractionReader::eventualSign(PolyId p) const {
  const std::optional<math::Term> t = dominant(p);
  return t ? std::optional(t->coefficient.sign()) : std::nullopt;
}

// p's monomial of greatest weight, where it is the only one of that weight and all are of one parameter.
std::optional<math::Term> FractionReader::dominant(PolyId p) const {
  if (!ctx_.spend_ops(math::SaturatingCount(ctx_.terms(p).size()) * kLookupOps, kReading)) {
    return std::nullopt;
  }
  std::optional<math::Term> best;
  std::optional<Weight> top;
  bool unique = true;
  for (const math::Term &t : ctx_.terms(p)) {
    const std::optional<Weight> w = weight(t);
    if (!w) {
      return std::nullopt;
    }
    if (!top || *top < *w) {
      top = w;
      best = t;
      unique = true;
    } else if (*top == *w) {
      unique = false;
    }
  }
  return unique ? best : std::nullopt;
}

std::optional<Weight> FractionReader::weight(const math::Term &t) const {
  Weight out;
  for (const math::Factor &f : ctx_.factors(t.monomial)) {
    const math::Symbol &s = ctx_.data(f.symbol);
    if (s.kind == math::SymbolKind::param) {
      if (!param_.empty() && param_ != s.name) {
        return std::nullopt;
      }
      param_ = s.name;
      out.degree += f.exponent;
    } else if (const std::optional<PowerOfTwo> two =
                   powerOfTwo(ctx_, s)) { // 2^(a·p + b): weight a per unit of exponent
      if (!two->param.empty()) {
        if (!param_.empty() && param_ != two->param) {
          return std::nullopt;
        }
        param_ = two->param;
        out.power += two->slope * Rational(static_cast<std::int64_t>(f.exponent));
      }
    } else {
      return std::nullopt;
    }
  }
  return out;
}

std::optional<Fraction> FractionReader::multiplied(const Fraction &a, const Fraction &b) {
  if (!charge(a.num, b.num) || !charge(a.den, b.den)) {
    return std::nullopt;
  }
  const std::optional<PolyId> n = ring_.mul(a.num, b.num);
  const std::optional<PolyId> d = ring_.mul(a.den, b.den);
  return n && d ? std::optional(Fraction{.num = *n, .den = *d, .needsProof = a.needsProof || b.needsProof})
                : std::nullopt;
}
std::optional<Fraction> FractionReader::raised(const Fraction &base, std::uint32_t exponent) {
  const auto num = ring_.compactPower(base.num, exponent);
  if (!num) {
    return std::nullopt;
  }
  const auto den = ring_.compactPower(base.den, exponent);
  return den ? std::optional(Fraction{.num = *num, .den = *den, .needsProof = base.needsProof}) : std::nullopt;
}
std::optional<Fraction> FractionReader::added(const Fraction &a, const Fraction &b) {
  if (!charge(a.num, b.den) || !charge(b.num, a.den) || !charge(a.den, b.den)) {
    return std::nullopt;
  }
  const std::optional<PolyId> l = ring_.mul(a.num, b.den);
  const std::optional<PolyId> r = ring_.mul(b.num, a.den);
  const std::optional<PolyId> n = l && r ? ring_.add(*l, *r) : std::nullopt;
  const std::optional<PolyId> d = ring_.mul(a.den, b.den);
  return n && d ? std::optional(Fraction{.num = *n, .den = *d, .needsProof = a.needsProof || b.needsProof})
                : std::nullopt;
}
std::optional<Fraction> FractionReader::divided(const Fraction &a, const Fraction &b) {
  const std::optional<int> s = eventualSign(b.num);
  if (!s || *s == 0) {
    return std::nullopt;
  }
  const std::optional<PolyId> bn = ring_.scale(b.num, Rational(*s));
  const std::optional<PolyId> an = ring_.scale(a.num, Rational(*s));
  if (!bn || !an) {
    return std::nullopt;
  }
  positive_.push_back(*bn);
  return multiplied(Fraction{.num = *an, .den = a.den}, Fraction{.num = b.den, .den = *bn, .needsProof = true});
}

std::optional<PolyId> polynomialOf(math::ExactExprs &x, Failures &failures, XId e, const math::Names &names) {
  const std::expected<XId, math::Error> fixed = x.with_consts(e, names);
  if (!fixed) {
    if (math::implementation_fault(fixed.error().code)) { // a fault noted to be reported; a refusal: no polynomial
      failures.note(fixed.error());
    }
    return std::nullopt;
  }
  FractionReader reader(x, failures);
  const std::optional<Fraction> f = reader.read(*fixed);
  math::Context &ctx = x.context();
  const Ring ring(ctx, failures);
  const std::optional<Rational> d = f ? ctx.constant_value(f->den) : std::nullopt;
  if (!d || d->is_zero() || !reader.nonnegative().empty() || !reader.positive().empty()) {
    return std::nullopt; // a divisor or an absolute value: the reading's signs are not this caller's
  }
  return ring.scale(f->num, *math::divide(Rational(1), *d));
}

} // namespace marble::certify
