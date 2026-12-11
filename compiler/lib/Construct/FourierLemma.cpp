// The exact Fourier transform's lemma (Fourier.h): the gates and qubits of the circuit StepFormsTransformsBases.cpp and
// FourierOdd.cpp write, equal to the circuit's at every size, a = 2^s·u: the character block on the 2^a part
// (min(s, a) of its bits all-ones), the odd part's twist 2^s·u mod K in the tally's constants. What depends on N and K
// only through w(K), tz and popcount is counted in the parameters; the additions of the Chinese remainder maps, the
// estimator and the accumulator (2^j mod K, K·2^j, the units' products), whose gates depend on each constant's
// trailing zeros and ones, are counted by FourierTally.cpp at the size, an ExactExprs function of K and a = tz(N) (N's
// bits are never read, so an N past the bits budget is counted by them): open for a parameter, a number at a target.
// Every term but the QFT's is multiplied by t = [K > 1], K the odd part of N.
//
// The qubits: a stretch of the circuit (a phase of the inventory) whose temporaries live together peaks, under e more
// controls in force, at F + T·(1 + h + e) + (h + e): F the temporaries beside the carries that hold no ladder (a
// product register, a flag: Inventory::beside), T the carries, h the controls in force around the stretch's adders, and
// the one ladder more a CNOT holds under them. A phase says it as a representative AND and a representative gate, so
// that a combinator's controls raise it as they raise any gate's.

#include <map>
#include <memory>
#include <tuple>
#include <utility>

#include "Construct/Arithmetic.h"
#include "Construct/Characters.h"
#include "Construct/Fourier.h"
#include "Construct/FourierTally.h"
#include "Construct/Registers.h"
#include "Construct/Uniform.h"

namespace marble::construct {
namespace {

using math::Integer;
using math::Rational;
using math::XId;
using select::GateKind;

// The host function (K, a, u, slot): the tally's slot at N = 2^a·K with the odd part's twist u. Each size's tally is
// computed once and kept by the function (one per ExactExprs: the first registration of a name stands), its work
// charged as it is done; a later call is a slot's lookup. A tally the meter stopped is not kept, nor one whose own
// check failed (its error returned).
math::ExactExprs::Function tallied() {
  const auto kept = std::make_shared<std::map<std::tuple<Integer, Integer, Integer>, FourierTally>>();
  return [kept](std::span<const Integer> args,
                const math::Context &ctx) -> std::expected<std::optional<Integer>, math::Error> {
    if (args.size() != 4) {
      return std::nullopt;
    }
    const std::optional<std::uint64_t> slot = args[3].as_natural_at_most(kFourierSlots - 1);
    const std::uint64_t limbs = 1 + (args[0].bits() + args[1].bits() + args[2].bits()) / 64;
    if (!slot ||
        !ctx.spend_ops(math::SaturatingCount(kFourierEvaluationOps) * limbs, "a Fourier tally's slot").has_value()) {
      return std::nullopt;
    }
    const std::tuple key(args[0], args[1], args[2]);
    auto at = kept->find(key);
    if (at == kept->end()) {
      std::expected<std::optional<FourierTally>, math::Error> made = fourierConstants(args[0], args[1], args[2], ctx);
      if (!made) {
        return std::unexpected(std::move(made).error());
      }
      if (!*made) {
        return std::nullopt;
      }
      at = kept->emplace(key, std::move(**made)).first;
    }
    return at->second.slots[static_cast<std::size_t>(*slot)];
  };
}

class Lemma {
public:
  Lemma(math::ExactExprs &x, XId modulus, std::uint64_t s, const Integer &unit)
      : x_(x), a_(x.tz(modulus)), k_(x.quotient(modulus, x.pow(x.number(Rational(2)), a_))),
        s_(x.number(Rational(static_cast<std::int64_t>(s)))),
        twist_(x.mod(x.number(Rational(math::power2(s) * unit)), k_)),
        oracle_(x.function("fourier-constants", tallied())),
        inventory_{.width = x.width(modulus), .ancillas = num(0), .temporaries = num(0)} {}

  std::expected<select::Inventory, math::Error> build() {
    const XId a = a_;
    const XId k = k_;                                                                 // the odd part
    const XId n = x_.width(k);                                                        // 0 where K = 1
    const XId t = x_.positive(n);                                                     // [K > 1]
    characterLemma(x_, a, x_.neg(x_.max(x_.neg(s_), x_.neg(a))), num(1), inventory_); // s′ = min(s, a)

    // the padding: [x_hi ≥ K], and the padded value moved to G where it is set (n swaps under the flag)
    stretch(t, comparatorLemma(x_, n, k, t, inventory_), num(0), 0, GateKind::x);
    gate(GateKind::swap, 1, x_.mul(t, n));
    stretch(t, num(0), num(0), 0, GateKind::swap);
    // the Chinese remainder maps and the estimator's and accumulator's additions, at their constants
    MARBLE_RETURN_IF_ERROR(constants());
    // the odd transform: U_K eleven times (B once, R in six attempts, B in four checks), ω^(xy) phases in 17 places (n²
    // controlled phases, three R each), six attempts' H on E, Ry and QFT, the final swaps
    for (const select::GateGroup &g : uniformGroups(x_, k, x_.mul(num(11), t))) {
      inventory_.groups.push_back(g);
    }
    gate(GateKind::phase, 1, x_.mul(std::vector<XId>{num(17), t, n, n}));
    gate(GateKind::swap, 0, x_.mul(t, n));
    gate(GateKind::h, 0, x_.mul(std::vector<XId>{num(6), t, n}));
    gate(GateKind::ry, 0, x_.mul(num(6), t));
    qftLemma(x_, n, x_.mul(num(6), t), inventory_);
    // twelve accumulations' X on the top bit of ACC
    gate(GateKind::x, 0, x_.mul(num(12), t));
    // six decodes' two additions mod K of registers, and the one that erases X from A′: seven subtractions, six sums
    registerModularAdderLemma(x_, n, k, false, num(0), x_.mul(num(6), t), inventory_);
    registerModularAdderLemma(x_, n, k, true, num(0), x_.mul(num(7), t), inventory_);
    select::Inventory once{.width = num(0), .ancillas = num(0), .temporaries = num(0)};
    const Temporaries sum = registerModularAdderLemma(x_, n, k, false, num(0), t, once);
    const Temporaries difference = registerModularAdderLemma(x_, n, k, true, num(0), t, once);
    stretch(t, x_.max(sum.laddered, difference.laddered), x_.max(sum.beside, difference.beside), 0, GateKind::x);
    // two checks (a Z on n conditions' AND, n − 1 ANDs) and two reflections about 0 (3n conditions, an X pair on the
    // target)
    phaseFlips(n, t);
    // widths: B, R, E, X (4n), F, ACC (2n), G (n) and the padding flag, all postselected
    inventory_.ancillas = x_.add(inventory_.ancillas, x_.mul(t, x_.add(x_.mul(num(7), n), num(2))));
    // the stretches' stand-ins beside the gates: the flat inventory bounds each stretch (Inventory.h, phased)
    return select::phased(x_, std::move(phases_), std::move(inventory_.groups), inventory_.width, inventory_.ancillas);
  }

private:
  [[nodiscard]] XId num(std::int64_t v) const { return x_.number(Rational(v)); }
  // The tally's slot `s`, or the error of a tally that found a fault.
  [[nodiscard]] std::expected<XId, math::Error> slot(FourierSlot s) const {
    return x_.call(oracle_, std::vector<XId>{k_, a_, twist_, num(static_cast<std::int64_t>(s))});
  }
  void gate(GateKind kind, unsigned controls, XId count, unsigned held = 0) {
    inventory_.groups.push_back(select::GateGroup{.kind = kind, .controls = controls, .inForce = held, .count = count});
  }

  // The tally's gates: held 0 and 1 (the control a modular adder's multiplier or estimator puts around them).
  std::expected<void, math::Error> constants() {
    for (const unsigned held : {0U, 1U}) {
      const std::int64_t at = held == 0 ? 0 : 3;
      MARBLE_TRY(ands, slot(static_cast<FourierSlot>(at)));
      gate(GateKind::andGate, 0, ands, held);
      MARBLE_TRY(xs, slot(static_cast<FourierSlot>(at + 1)));
      gate(GateKind::x, 0, xs, held);
      MARBLE_TRY(cnots, slot(static_cast<FourierSlot>(at + 2)));
      gate(GateKind::x, 1, cnots, held);
    }
    MARBLE_TRY(swaps, slot(FourierSlot::swaps));
    gate(GateKind::swap, 0, swaps);
    const XId n = x_.width(k_);
    // the product register and a modular adder's flag; the flag; a power of 2's product register; the flag twice
    MARBLE_RETURN_IF_ERROR(carries(FourierSlot::multiplyIn, x_.add(n, num(1)), 1));
    MARBLE_RETURN_IF_ERROR(carries(FourierSlot::addIn, num(1), 1));
    MARBLE_RETURN_IF_ERROR(carries(FourierSlot::multiplyOut, a_, 0));
    MARBLE_RETURN_IF_ERROR(carries(FourierSlot::addOut, num(1), 1));
    MARBLE_RETURN_IF_ERROR(carries(FourierSlot::estimate, num(1), 1));
    return carries(FourierSlot::accumulate, num(0), 0);
  }

  // Two checks about the odd transform's states and two reflections: a ladder of ANDs on all but the last condition's
  // negated literals, a Z; the reflections' target X before and after.
  void phaseFlips(XId n, XId t) {
    const XId check = x_.max(num(0), x_.sub(n, num(1)));
    const XId reflect = x_.max(num(0), x_.sub(x_.mul(num(3), n), num(1)));
    gate(GateKind::andGate, 0, x_.mul(num(2), x_.mul(t, x_.add(check, reflect))));
    gate(GateKind::z, 1, x_.mul(num(4), t));
    gate(GateKind::x, 0, x_.mul(num(4), t));
    stretch(x_.positive(x_.mul(t, check)), x_.mul(t, check), num(0), 0, GateKind::x);
    stretch(x_.positive(x_.mul(t, reflect)), x_.mul(t, reflect), num(0), 0, GateKind::x);
  }

  // A stretch the tally holds: its slot is 1 + the most carries, or 0 where it has no gadget.
  std::expected<void, math::Error> carries(FourierSlot s, XId beside, unsigned held) {
    MARBLE_TRY(value, slot(s));
    const XId present = x_.positive(value);
    stretch(present, x_.max(num(0), x_.sub(value, present)), x_.mul(present, beside), held, GateKind::x);
    return {};
  }

  // One stretch of the circuit as a phase: `present` an indicator, `carries` the temporary ANDs live at most at once
  // (with a ladder each, held controls deep), `beside` the temporaries with none; `held` the controls in force around
  // its adders, `gate` the kind of gate that holds a ladder at the peak: a CNOT under them (x: one control of its own),
  // or a controlled swap's AND (swap).
  void stretch(XId present, XId carries, XId beside, unsigned held, GateKind gate) {
    select::Inventory phase{.width = num(0), .ancillas = num(0), .temporaries = carries};
    phase.beside = beside;
    // an AND where it has carries, and the gate's ladder beside them, its controls its own (one) and those in force
    phase.groups.push_back(select::GateGroup{
        .kind = GateKind::andGate, .inForce = held, .count = x_.positive(carries), .holdsOnly = true});
    phase.groups.push_back(
        select::GateGroup{.kind = gate, .controls = 1, .inForce = held, .count = present, .holdsOnly = true});
    phases_.push_back(std::move(phase));
  }

  math::ExactExprs &x_;
  XId a_;     // tz(N)
  XId k_;     // N's odd part, N / 2^a
  XId s_;     // a = 2^s·u
  XId twist_; // the odd part's, 2^s·u mod K
  std::uint32_t oracle_;
  select::Inventory inventory_;
  std::vector<select::Inventory> phases_;
};

} // namespace

std::expected<select::Inventory, math::Error> fourierInventory(math::ExactExprs &x, XId modulus, std::uint64_t s,
                                                               const Integer &unit) {
  return Lemma(x, modulus, s, unit).build();
}

} // namespace marble::construct
