// Prices a map's track: each step's side conditions are decided, and W is the least width at which no step wraps by
// accident, so + and − are exact mod 2^W and a value outside the row lands where the row's flag catches it.

#include "Construct/MapPricer.h"
#include "Construct/Registers.h"
#include "marble/Transforms/Faults.h"

namespace marble::construct {

using math::ExprId;
using math::PolyId;
using math::XId;

mlir::FailureOr<bool> injective(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                const std::vector<Step> &steps) {
  Pricer p(cx, comp, env);
  math::Context &ctx = cx.queries.context();
  for (const Step &s : steps) {
    if ((s.kind != StepKind::modular && s.kind != StepKind::multiply) || (s.kind == StepKind::multiply && !s.modulus)) {
      continue; // y·u in the ring is one-to-one on the integers, as + and ⊕ are
    }
    if (!s.modulus) {
      return mlir::failure();
    }
    // (a + k) mod M is one-to-one on 0 ≤ a < M for every integer k, and so is (a·u) mod 2^m for an odd u, so only the
    // operand's range is a condition; k itself may be any integer.
    std::optional<PolyId> m = p.canonical(*s.modulus);
    std::optional<PolyId> operand = p.canonical(s.operand);
    std::optional<bool> from0 = cx.queries.atLeastZero(comp, env, s.operand);
    if (!m || !operand || !from0) {
      return mlir::failure();
    }
    std::optional<PolyId> last = cx.queries.answered(ctx.sub(*m, ctx.constant(math::Rational(1))));
    if (!last) {
      return mlir::failure();
    }
    std::optional<bool> below = p.atLeast(*last, *operand);
    if (!below) {
      return mlir::failure();
    }
    if (!*from0 || !*below) {
      return false;
    }
  }
  return true;
}

mlir::FailureOr<bool> placed(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, ExprId expr,
                             PolyId extent) {
  Pricer p(cx, comp, env);
  std::optional<PolyId> b = p.canonical(expr);
  std::optional<PolyId> last =
      cx.queries.answered(cx.queries.context().sub(extent, cx.queries.context().constant(math::Rational(1))));
  if (!b || !last) {
    return mlir::failure();
  }
  std::optional<bool> from0 = p.natural(*b);
  std::optional<bool> below = p.atLeast(*last, *b);
  if (!from0 || !below) {
    return mlir::failure();
  }
  return *from0 && *below;
}

namespace {

// k mod 2^m of a constant modular step by a power of 2, as residue()'s exact expression; nullopt for any other step,
// or where k is not proved within two moduli of 0.
mlir::FailureOr<std::optional<XId>> residueOf(Pricer &p, const Step &s) {
  using Out = std::optional<XId>;
  if (s.kind != StepKind::modular || s.reg.has_value() || !s.modulus) {
    return Out();
  }
  std::optional<PolyId> k = p.canonical(s.k);
  std::optional<PolyId> m = p.canonical(*s.modulus);
  if (!k || !m) {
    return mlir::failure();
  }
  if (!powerOf2(p.cx().exact, p.cx().queries.context(), *m)) {
    return Out();
  }
  return residue(p, *k, *m);
}

// k mod 2^m read off k's bits, for an integer k: the sum of 2^b·[b < m] over its one bits, and −j as 2^m·[r > 0] − r
// with r = j mod 2^m. It holds at every size, even where 2^m is far past any machine number, with popcount(k) terms.
XId bitsModulo(math::ExactExprs &x, const math::Integer &k, XId m, XId modulus) {
  const math::Integer j = k.sign() < 0 ? -k : k;
  std::vector<XId> ones{x.number(math::Rational(0))};
  for (std::uint64_t b = 0; b < j.bits(); ++b) {
    if (math::bit(j, b)) {
      const XId below = x.positive(x.sub(m, x.number(math::Rational(static_cast<std::int64_t>(b)))));
      ones.push_back(
          x.mul(x.pow(x.number(math::Rational(2)), x.number(math::Rational(static_cast<std::int64_t>(b)))), below));
    }
  }
  const XId r = x.add(ones);
  return k.sign() < 0 ? x.sub(x.mul(modulus, x.positive(r)), r) : r;
}

// k mod M for a modular step (y + k) mod M whose constant is not proved in [0, M) and has no residue within two moduli
// (a k beyond them, or of undecided sign, such as the mirror's −k). The result lies in [0, M) for every k, and it is
// what lowering adds. Where M is a power of 2 and k a number it is read off k's bits (bitsModulo); otherwise it is the
// remainder k mod M, whose growth class is bounded by M, unlike the canonical k − M·(k div M), which needs k's own
// bits. nullopt where k is in [0, M) already or the step adds a register.
mlir::FailureOr<std::optional<XId>> wrapped(Pricer &p, const Step &s) {
  using Out = std::optional<XId>;
  if (s.kind != StepKind::modular || s.reg.has_value() || !s.modulus) {
    return Out();
  }
  math::Context &ctx = p.cx().queries.context();
  math::ExactExprs &x = p.cx().exact;
  std::optional<PolyId> k = p.canonical(s.k);
  std::optional<PolyId> m = p.canonical(*s.modulus);
  if (!k || !m) {
    return mlir::failure();
  }
  std::optional<PolyId> last = p.cx().queries.answered(ctx.sub(*m, ctx.constant(math::Rational(1))));
  if (!last) {
    return mlir::failure();
  }
  std::optional<bool> from0 = p.natural(*k);
  std::optional<bool> below = p.atLeast(*last, *k);
  if (!from0 || !below) {
    return mlir::failure();
  }
  if (*from0 && *below) {
    return Out();
  }
  const std::optional<math::Rational> value = ctx.constant_value(*k);
  if (const std::optional<XId> exponent = powerOf2(x, ctx, *m); exponent && value && value->is_integer()) {
    return std::optional(bitsModulo(x, value->numerator(), *exponent, x.size(*m)));
  }
  return std::optional(x.mod(x.size(*k), x.size(*m)));
}

} // namespace

mlir::FailureOr<std::optional<PricedTrack>> pricedTrack(MatchContext &cx, const normalize::Term &comp,
                                                        const normalize::Env &env, const std::vector<Step> &steps,
                                                        ExprId variable, PolyId rowExtent, PolyId columnExtent,
                                                        XId floor) {
  const auto none = [] { return std::optional<PricedTrack>(); };
  Pricer p(cx, comp, env);
  math::ExactExprs &x = cx.exact;
  math::Context &ctx = cx.queries.context();
  const XId one = x.number(math::Rational(1));
  const XId mRow = x.size(rowExtent);
  std::vector<XId> widths{x.width(mRow), x.width(x.size(columnExtent)), floor};
  std::vector<PricedStep> out;
  std::vector<std::vector<Addend>> addends;  // per step, a register's entries until W is known
  std::vector<std::optional<XId>> exponents; // per step, m of a register step's modulus 2^m
  std::vector<PolyId> xorConstants;          // the exclusive-ors' constants (a flip of bits inside a power of 2)
  bool onlyFlips = !steps.empty();           // every step an exclusive-or by a constant
  for (const Step &s : steps) {
    std::optional<PolyId> k = p.canonical(s.k);
    if (!k) {
      return mlir::failure();
    }
    std::optional<bool> positive = p.natural(*k);
    std::optional<PolyId> minus = cx.queries.answered(ctx.neg(*k));
    if (!minus) {
      return mlir::failure();
    }
    std::optional<bool> negative = p.natural(*minus);
    if (!positive || !negative) {
      return mlir::failure();
    }
    if (s.kind == StepKind::multiply) { // one-to-one where the multiplier is an odd number
      const std::optional<math::Rational> u = ctx.constant_value(*k);
      if (!u || !u->is_integer() || !math::bit(u->numerator(), 0)) {
        return none();
      }
    }
    onlyFlips = onlyFlips && s.kind == StepKind::exclusive && !s.reg.has_value();
    xorConstants.push_back(*k);
    PricedStep priced{.kind = s.kind, .k = x.size(*k), .modulus = x.number(math::Rational(0)), .reg = std::nullopt};
    // (y + k) mod 2^m takes k mod 2^m, for a k within two moduli of 0 (the adder drops what passes 2^m)
    std::optional<std::optional<XId>> residual = residueOf(p, s);
    if (!residual) {
      return mlir::failure();
    }
    std::optional<std::optional<XId>> reduced =
        residual->has_value() ? mlir::FailureOr<std::optional<XId>>(std::optional<XId>()) : wrapped(p, s);
    if (!reduced) {
      return mlir::failure();
    }
    if (residual->has_value()) {
      priced.k = **residual;
    } else if (reduced->has_value()) {
      priced.k = **reduced;
    } else if (s.kind == StepKind::add || s.kind == StepKind::subtract) { // a constant of either sign, decided
      if (!*positive && !*negative) {
        return none();
      }
      if (!*positive) {
        priced.kind = s.kind == StepKind::add ? StepKind::subtract : StepKind::add;
        priced.k = x.size(*minus);
      }
    } else if (!*positive) {
      return none(); // ⊕, k − y, mod and shifts take a natural k
    }
    if (s.kind != StepKind::multiply) { // a multiplier is no value the register holds: the gadget reads u mod 2^m
      widths.push_back(p.bits(x.add(priced.k, one)));
    }
    // an operand read exactly: xor's, a shift's and a product's at least 0, below 2^W; a modular step's in [0, M)
    if (s.kind == StepKind::exclusive || s.kind == StepKind::shift || s.kind == StepKind::modular ||
        s.kind == StepKind::multiply) {
      std::optional<bool> from0 = cx.queries.atLeastZero(comp, env, s.operand);
      std::optional<std::optional<std::pair<XId, XId>>> r = p.range(s.operand);
      if (!from0 || !r) {
        return mlir::failure();
      }
      if (!*from0 || !r->has_value()) {
        return none();
      }
      widths.push_back(p.bits(x.add((*r)->second, one)));
    }
    if (s.kind == StepKind::shift || (s.kind == StepKind::multiply && !s.modulus)) { // its result too: the k qubits
      // a shift leaves at the top hold 0 only where the result fits, and W ≥ k for the positions it moves (j << 40
      // over a range of 4 needs W ≥ 40); a product in the ring is y·u without wrap only below 2^W
      widths.push_back(s.kind == StepKind::shift ? priced.k : one);
      std::optional<std::optional<std::pair<XId, XId>>> r = p.range(s.result);
      if (!r) {
        return mlir::failure();
      }
      if (!r->has_value()) {
        return none();
      }
      widths.push_back(p.bits(x.add((*r)->second, one)));
    }
    if (s.kind == StepKind::modular || (s.kind == StepKind::multiply && s.modulus)) {
      if (!s.modulus) {
        return mlir::failure();
      }
      std::optional<PolyId> m = p.canonical(*s.modulus);
      if (m && s.kind == StepKind::multiply && !powerOf2(x, ctx, *m)) {
        return none(); // (y·u) mod M is one-to-one on [0, M) for an odd u where M is 2^m
      }
      std::optional<PolyId> operand = p.canonical(s.operand);
      if (!m || !operand) {
        return mlir::failure();
      }
      std::optional<PolyId> last = cx.queries.answered(ctx.sub(*m, ctx.constant(math::Rational(1))));
      if (!last) {
        return mlir::failure();
      }
      std::optional<bool> below = p.atLeast(*last, *operand); // operand ≤ M − 1
      std::optional<bool> kBelow = p.atLeast(*last, *k);      // k ≤ M − 1, or reduced
      if (!below || !kBelow) {
        return mlir::failure();
      }
      if (!*below || (s.kind == StepKind::modular && !*kBelow && !residual->has_value() && !reduced->has_value())) {
        return none();
      }
      priced.modulus = x.size(*m);
      widths.push_back(x.width(priced.modulus));
    }
    addends.emplace_back();
    exponents.emplace_back();
    if (s.reg) {
      std::optional<std::optional<PricedRegister>> reg = pricedRegister(p, s, widths);
      if (!reg) {
        return mlir::failure();
      }
      if (!reg->has_value()) {
        return none();
      }
      priced.reg = std::move((*reg)->operand);
      addends.back() = std::move((*reg)->addends);
      exponents.back() = (*reg)->exponent;
    }
    out.push_back(std::move(priced));
  }
  const ExprId image = steps.empty() ? variable : steps.back().result;
  std::optional<std::optional<std::pair<XId, XId>>> r = p.range(image);
  std::optional<PolyId> b = p.canonical(image);
  if (!r || !b) {
    return mlir::failure();
  }
  if (!r->has_value()) {
    return none();
  }
  const auto [lo, hi] = **r;
  widths.push_back(p.bits(x.add(hi, one)));
  widths.push_back(p.bits(x.sub(mRow, lo)));
  const XId w = x.max(widths);
  // the row's flag, unless range analysis places B(y) in [0, m_row); a flag only where m_row < 2^W
  std::optional<bool> from0 = p.natural(*b);
  std::optional<PolyId> last = cx.queries.answered(ctx.sub(rowExtent, ctx.constant(math::Rational(1))));
  std::optional<bool> below = !last ? mlir::FailureOr<bool>(mlir::failure()) : p.atLeast(*last, *b);
  if (!from0 || !below) {
    return mlir::failure();
  }
  // y ⊕ k with y and k in [0, 2^w) lies in [0, 2^w), so flips by constants inside a row extent that is a power of 2
  // and equal to the column's stay inside it, even where range analysis cannot bound ⊕.
  bool inside = *from0 && *below;
  if (!inside && onlyFlips && rowExtent == columnExtent && powerOf2(x, ctx, rowExtent) && last) {
    inside = true;
    for (const PolyId flip : xorConstants) {
      const std::optional<bool> fits = p.atLeast(*last, flip);
      if (!fits) {
        return mlir::failure();
      }
      inside = inside && *fits;
    }
  }
  const XId flag =
      inside ? x.number(math::Rational(0)) : x.positive(x.sub(x.pow(x.number(math::Rational(2)), w), mRow));
  // Each constant as its gadget takes it, mod 2^W: −k as +(2^W − k), and k − y as +(k + 1) after X on every bit. Each
  // register entry as its adder takes it, mod 2^bits: −v as 2^bits − v, except that a v that is 0 at the size stays 0
  // rather than becoming 2^bits, so the lookup and the adder skip it instead of counting a gate for it.
  const XId full = x.pow(x.number(math::Rational(2)), w);
  for (std::size_t i = 0; i < out.size(); ++i) {
    PricedStep &s = out[i];
    if (s.kind == StepKind::subtract && !compilerFault(CompilerFault::map_subtract_sign)) {
      s.k = x.mul(x.sub(full, s.k), x.positive(s.k));
    } else if (s.kind == StepKind::multiply && !steps[i].modulus) { // y·u in the ring: mod 2^W
      s.modulus = full;
    } else if (s.kind == StepKind::reflect) {
      const XId next = x.add(s.k, one);
      s.k = x.mul(next, x.sub(one, x.positive(x.add(x.sub(next, full), one))));
    }
    if (s.reg) {
      s.reg->bits = exponents[i].value_or(w);
      const XId period = x.pow(x.number(math::Rational(2)), s.reg->bits);
      std::vector<XId> values;
      for (const Addend &a : addends[i]) {
        values.push_back(a.negative ? x.mul(x.sub(period, a.magnitude), x.positive(a.magnitude)) : a.magnitude);
      }
      if (s.reg->operand.read) {
        s.reg->lookup = lookup_map::plan(x, s.reg->bits, s.reg->width,
                                         s.reg->modular ? std::optional(s.modulus) : std::nullopt, values);
      }
    }
  }
  return std::optional(PricedTrack{.width = w, .steps = std::move(out), .rowFlag = flag});
}

} // namespace marble::construct
