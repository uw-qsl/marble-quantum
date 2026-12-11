#include "Construct/Arithmetic.h"
#include "marble/math/CheckForCompilationStop.h"

#include <array>
#include <span>

#include "Construct/Registers.h"

namespace marble::construct {
namespace {

using math::XId;

// Counts of one gadget, before `times`.
struct Counts {
  XId ands;
  XId xs;
  XId cnots;
};

// The gadget's groups, each gate under `held` controls of the combinators around it.
void add(math::ExactExprs &x, const Counts &c, XId times, select::Inventory &inventory, unsigned held = 0) {
  inventory.groups.push_back(
      select::GateGroup{.kind = select::GateKind::andGate, .inForce = held, .count = x.mul(times, c.ands)});
  inventory.groups.push_back(
      select::GateGroup{.kind = select::GateKind::x, .inForce = held, .count = x.mul(times, c.xs)});
  inventory.groups.push_back(
      select::GateGroup{.kind = select::GateKind::x, .controls = 1, .inForce = held, .count = x.mul(times, c.cnots)});
}

// The 1 bits of k strictly between tz(k) and w − 1, for k in (0, 2^w): popcount(k) less bit tz(k) and bit w − 1.
XId middleOnes(math::ExactExprs &x, XId w, XId k) {
  const XId one = x.number(math::Rational(1));
  const XId top = x.positive(x.add(x.sub(k, x.pow(x.number(math::Rational(2)), x.sub(w, one))), one));
  return x.max(x.number(math::Rational(0)), x.sub(x.sub(x.popcount(k), one), top));
}

// The controlled adder's CNOTs that depend on its constant k in (0, 2^w) (circuit::addConstantUnder's constantCnots):
// one from the control per 1 bit, and each middle one's majority, five computed and five uncomputed.
XId constantCnots(math::ExactExprs &x, XId w, XId k) {
  return x.add(x.popcount(k), x.mul(x.number(math::Rational(10)), middleOnes(x, w, k)));
}

// Count each bit of d = u − 1 by the number of shifted addends that retain it. The least set bit starts
// the carry ladder. Every higher bit also writes a middle majority except in its last addend, where it is on top.
std::optional<math::Integer> multiplierCount(const math::Integer &width, const math::Integer &d, std::uint64_t slot,
                                             const math::Context &ctx) {
  using math::Integer;
  const Integer one(1);
  const std::uint64_t low = math::trailing_zeros(d);
  const Integer live = width - Integer::from_natural(low);
  if (d.is_zero() || live.sign() <= 0) {
    return Integer(0);
  }
  Integer peak = live - one;
  if (slot == 2) {
    return peak;
  }
  Integer ands = math::divexact(live * peak, Integer(2));
  if (slot == 0) {
    return ands;
  }

  // A negative d has an all-one suffix in two's complement. Scan its finite complement and sum that suffix
  // arithmetically, even when width is too large to represent as a machine integer.
  const bool signExtended = d.sign() < 0;
  const Integer finite = signExtended ? -d - one : d;
  const std::uint64_t pastBits = width.as_natural_at_most(finite.bits()).value_or(finite.bits());
  Integer higherBits(0);
  Integer positions(0);
  for (std::uint64_t bit = low + 1; bit < pastBits; ++bit) {
    if (!math::check_for_compilation_stop(ctx)) {
      return std::nullopt;
    }
    if (math::bit(finite, bit) != signExtended) {
      higherBits += one;
      positions += Integer::from_natural(bit);
    }
  }
  Integer ones = higherBits * width - positions;
  Integer middle = ones - higherBits;
  if (signExtended) {
    const Integer start = Integer::from_natural(std::max(pastBits, low + 1));
    if (width > start) {
      const Integer suffix = width - start;
      middle += math::divexact(suffix * (suffix - one), Integer(2));
      ones += math::divexact(suffix * (suffix + one), Integer(2));
    }
  }
  return ands + live + ones + Integer(10) * middle;
}

// The host function keeps the same three symbolic slots. Its work reads the unit's written bits and
// does arithmetic on the width's limbs. No count builds 2^width or enumerates the shifted addends.
math::ExactExprs::Function multiplied() {
  return [](std::span<const math::Integer> args, const math::Context &ctx) -> std::optional<math::Integer> {
    if (args.size() != 3 || args[0].sign() < 0) {
      return std::nullopt;
    }
    const std::optional<std::uint64_t> slot = args[2].as_natural_at_most(2);
    const auto charge = math::SaturatingCount(args[1].bits()) + (math::SaturatingCount(1) + args[0].bits() / 64) * 16;
    if (!slot || !ctx.spend_ops(charge, "a multiplier's gates").has_value()) {
      return std::nullopt;
    }
    return multiplierCount(args[0], args[1] - math::Integer(1), *slot, ctx);
  };
}

} // namespace

std::expected<XId, math::Error> multiplierLemma(math::ExactExprs &x, XId w, XId u, XId times,
                                                select::Inventory &inventory) {
  const std::uint32_t f = x.function("multiplier-gates", multiplied());
  const auto slot = [&](std::int64_t k) {
    const std::array<XId, 3> args{w, u, x.number(math::Rational(k))};
    return x.call(f, args);
  };
  MARBLE_TRY(ands, slot(0));
  const XId xs = x.number(math::Rational(0));
  MARBLE_TRY(cnots, slot(1));
  add(x, Counts{.ands = ands, .xs = xs, .cnots = cnots}, times, inventory);
  MARBLE_TRY(carries, slot(2));
  return x.mul(times, carries);
}

XId adderLemma(math::ExactExprs &x, XId w, XId k, XId times, select::Inventory &inventory) {
  const XId zero = x.number(math::Rational(0));
  const XId some = x.mul(times, x.positive(k));
  const XId s = x.tz(k);
  const XId ands = x.max(zero, x.sub(x.sub(w, x.number(math::Rational(2))), s));
  add(x,
      Counts{.ands = ands,
             .xs = x.add(x.popcount(k), x.mul(x.number(math::Rational(2)), middleOnes(x, w, k))),
             .cnots = x.max(zero, x.sub(x.sub(w, x.number(math::Rational(1))), s))},
      some, inventory);
  return x.mul(some, ands);
}

XId adderUnderLemma(math::ExactExprs &x, XId w, XId k, unsigned own, XId times, select::Inventory &inventory) {
  using select::GateGroup;
  using select::GateKind;
  const XId zero = x.number(math::Rational(0));
  const XId one = x.number(math::Rational(1));
  const XId two = x.number(math::Rational(2));
  const XId some = x.mul(times, x.positive(k));
  const XId above = x.sub(x.sub(w, one), x.tz(k)); // the bits above tz(k), each written from its carry
  const XId carries = x.max(zero, x.sub(above, one));
  // circuit::addConstantUnder's forms, by its carries: two or more, folded under any control; one, folded under two
  // controls or more; none (a bit flip), the adder's X under every control
  const XId any = x.mul(some, x.positive(above));
  const XId many = x.mul(some, x.positive(carries));
  const XId single = x.sub(any, many);
  const XId flip = x.sub(some, any);
  // the controlled adder's CNOTs that depend on its constant: k's, or those of 2^w − k and the 2(w − tz(k)) X around
  // them where they are fewer (the indicator `complement`)
  const XId cnots = constantCnots(x, w, k);
  const XId negated = constantCnots(x, w, x.sub(x.pow(two, w), k));
  const XId around = x.mul(two, x.add(above, one));
  const XId complement = x.positive(x.sub(x.sub(cnots, negated), around));
  const XId folded = x.add(cnots, x.mul(complement, x.sub(negated, cnots)));
  const auto group = [&](GateGroup g, XId count) {
    g.count = count;
    inventory.groups.push_back(g);
  };
  // the gates by form, folded from `from` controls: the fold and the first carry's AND on it (Fold::around: c − 1 ANDs
  // and one, their temporaries held while this add runs; the adder's carry there is that bit itself), k's bits by X and
  // each OR's two negations, or from the fold and each majority's ten CNOTs, and the complements around them
  const auto forms = [&](XId when, unsigned from) {
    const GateGroup::Form fold{.from = from, .folded = true};
    const GateGroup::Form plain{.from = from, .folded = false};
    group(GateGroup{.kind = GateKind::andGate, .inForce = own, .fold = select::Fold::around, .whereControlled = fold},
          when);
    group(GateGroup{.kind = GateKind::x, .inForce = own, .whereControlled = plain},
          x.mul(when, x.add(x.popcount(k), x.mul(two, middleOnes(x, w, k)))));
    group(GateGroup{.kind = GateKind::x, .controls = 1, .inForce = own, .whereControlled = fold}, x.mul(when, folded));
    group(GateGroup{.kind = GateKind::x, .inForce = own, .whereControlled = fold},
          x.mul(std::vector<XId>{when, complement, around}));
  };
  group(GateGroup{.kind = GateKind::andGate, .cancels = true}, x.mul(some, carries));
  group(GateGroup{.kind = GateKind::x, .controls = 1, .cancels = true}, x.mul(many, above)); // in both forms
  forms(many, 1);
  forms(single, 2);
  // the one carry's CNOT: under the controls, or under none where they are folded
  group(GateGroup{.kind = GateKind::x, .controls = 1, .inForce = own, .whereControlled = GateGroup::Form{.from = 2}},
        single);
  group(GateGroup{.kind = GateKind::x,
                  .controls = 1,
                  .inForce = own,
                  .whereControlled = GateGroup::Form{.from = 2, .folded = true}},
        single);
  group(GateGroup{.kind = GateKind::x, .inForce = own}, flip); // the flip under every control
  return x.mul(some, carries);
}

Temporaries modularAdderLemma(math::ExactExprs &x, XId w, XId k, XId modulus, XId padded, XId times,
                              select::Inventory &inventory) {
  const XId one = x.number(math::Rational(1));
  const XId some = x.mul(times, x.positive(k));
  const XId odd = x.mul(some, x.positive(x.sub(x.popcount(modulus), one))); // M not a power of 2
  const XId even = x.sub(some, odd);
  // the power of 2: the adder of k on w bits
  const XId plain = adderLemma(x, w, k, even, inventory);
  // f = [x ≥ M − k]; x += k; x −= M where f; f ⊕= [x ≥ k]; X on f
  const std::vector<XId> parts{
      comparatorLemma(x, w, x.sub(modulus, k), odd, inventory), adderLemma(x, w, k, odd, inventory),
      controlledAdderLemma(x, w, x.sub(x.pow(x.number(math::Rational(2)), w), modulus), odd, inventory),
      comparatorLemma(x, w, k, odd, inventory)};
  inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::x, .count = odd});
  const XId kept = x.mul(odd, padded); // the flag, persistent where padding reaches it
  inventory.ancillas = x.add(inventory.ancillas, kept);
  return Temporaries{.laddered = x.max(plain, x.max(parts)), .beside = x.sub(odd, kept)};
}

Temporaries cyclicAdderLemma(math::ExactExprs &x, XId w, XId k, XId modulus, XId padded, unsigned own, XId times,
                             select::Inventory &inventory) {
  const XId zero = x.number(math::Rational(0));
  const XId odd = x.mul(times, x.positive(x.sub(x.popcount(modulus), x.number(math::Rational(1))))); // M not 2^m
  select::Inventory modular{.width = zero, .ancillas = zero, .temporaries = zero};
  const Temporaries held = modularAdderLemma(x, w, k, modulus, padded, odd, modular);
  const select::Inventory under = select::controlled(modular, own);
  inventory.groups.insert(inventory.groups.end(), under.groups.begin(), under.groups.end());
  inventory.ancillas = x.add(inventory.ancillas, modular.ancillas);
  const XId carries = adderUnderLemma(x, w, k, own, x.sub(times, odd), inventory);
  return Temporaries{.laddered = held.laddered, .beside = x.add(held.beside, carries)};
}

XId controlledAdderLemma(math::ExactExprs &x, XId w, XId k, XId times, select::Inventory &inventory) {
  const XId zero = x.number(math::Rational(0));
  const XId some = x.mul(times, x.positive(k));
  const XId ands = x.max(zero, x.sub(x.sub(w, x.number(math::Rational(1))), x.tz(k)));
  add(x, Counts{.ands = ands, .xs = zero, .cnots = x.add(ands, constantCnots(x, w, k))}, some, inventory);
  return x.mul(some, ands);
}

XId registerAdderLemma(math::ExactExprs &x, XId w, XId times, select::Inventory &inventory, unsigned held) {
  const XId zero = x.number(math::Rational(0));
  const XId ands = x.max(zero, x.sub(w, x.number(math::Rational(1))));
  const XId middle = x.max(zero, x.sub(w, x.number(math::Rational(2))));
  add(x,
      Counts{.ands = ands,
             .xs = zero,
             .cnots = x.add(std::vector<XId>{x.mul(x.number(math::Rational(10)), middle), w, ands})},
      times, inventory, held);
  return x.mul(times, ands);
}

XId registerComparatorLemma(math::ExactExprs &x, XId w, XId times, select::Inventory &inventory, unsigned held,
                            RegisterComparatorWidth width) {
  const XId zero = x.number(math::Rational(0));
  const XId one = x.number(math::Rational(1));
  const XId two = x.number(math::Rational(2));
  const XId carryCnots = x.mul(x.number(math::Rational(10)), x.max(zero, x.sub(w, one)));
  const bool testWidth = width == RegisterComparatorWidth::skipZeroWidth;
  const XId present = testWidth ? x.positive(w) : one;
  const XId cnots = x.add(carryCnots, present);
  const XId flips = testWidth ? x.mul(two, present) : two;
  add(x, Counts{.ands = w, .xs = flips, .cnots = cnots}, times, inventory, held);
  return x.mul(times, w);
}

Temporaries registerModularAdderLemma(math::ExactExprs &x, XId w, XId modulus, bool inverse, XId padded, XId times,
                                      select::Inventory &inventory) {
  const XId one = x.number(math::Rational(1));
  const XId two = x.number(math::Rational(2));
  const XId odd = x.mul(times, x.positive(x.sub(x.popcount(modulus), one))); // M not a power of 2
  const XId even = x.sub(times, odd);
  const auto xs = [&](XId count) {
    inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::x, .count = count});
  };
  // the power of 2: the plain register adder on w bits (the subtraction through the complements)
  const XId plain = registerAdderLemma(x, w, even, inventory);
  if (inverse) {
    xs(x.mul(std::vector<XId>{two, w, even}));
  }
  // the sum on w + 1 bits, the flag [sum ≥ M], M taken off where it is set, the flag uncomputed by [x < v] (an X); the
  // inverse runs them backwards with the complements around the adder
  const XId wide = x.add(w, one);
  xs(odd); // the flag's X
  if (inverse) {
    xs(x.mul(std::vector<XId>{two, wide, odd}));
  }
  const XId taken = inverse ? modulus : x.sub(x.pow(two, wide), modulus);
  const std::vector<XId> parts{
      registerAdderLemma(x, wide, odd, inventory), comparatorLemma(x, wide, modulus, odd, inventory),
      controlledAdderLemma(x, wide, taken, odd, inventory), registerComparatorLemma(x, w, odd, inventory)};
  // the sum's top bit, v's zero and the flag beside; the flag a persistent qubit where padding reaches it
  const XId kept = x.mul(odd, padded);
  inventory.ancillas = x.add(inventory.ancillas, kept);
  return Temporaries{.laddered = x.max(plain, x.max(parts)),
                     .beside = x.sub(x.mul(x.number(math::Rational(3)), odd), kept)};
}

} // namespace marble::construct
