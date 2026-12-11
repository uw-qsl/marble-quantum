// The characters' pieces (Characters.h): a comprehension's one factor reading both sides, the QFT with a unit, its
// lemma, and the character block on 2^m: ⟦phase(2^s·u·x·y, 2^m)⟧ = (2^s·|+⟩⟨+| on the top s bits) ⊗ (√(2^(m−s))·
// QFT with u on the low m − s), ω^(2^s·u·x·y) = ω_(2^(m−s))^(u·x·y) reading only the low bits. Its circuit: the top s
// bits through H, swapped onto a register postselected (⟨+|), H on the fresh |0⟩ left (|+⟩); the QFT on the low bits.
// Its lemma: 2s H and s swaps beside the QFT's, s qubits postselected.

#include "Construct/Characters.h"
#include "marble/Support/Check.h"

#include "marble/math/Denotation.h"

namespace marble::construct {

using circuit::Qubit;
using math::Rational;
using math::XId;

mlir::FailureOr<std::optional<Wave>> waveOf(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env) {
  MARBLE_CHECK(factors, cx.queries.factors(comp, env, comp.formula));
  Wave out{.constants = {}, .wave = math::ExprId(0)};
  bool found = false;
  for (const math::ExprId f : *factors) {
    std::optional<std::vector<math::Axis>> reads = cx.queries.reads(comp, env, f);
    if (!reads) {
      return mlir::failure();
    }
    if (reads->empty()) {
      out.constants.push_back(f);
    } else if (!found) {
      out.wave = f;
      found = true;
    } else {
      return std::optional<Wave>();
    }
  }
  return found ? std::optional(out) : std::optional<Wave>();
}

void qft(circuit::CircuitBuilder &b, math::ExactExprs &x, llvm::ArrayRef<Qubit> q, const math::Integer &unit) {
  const auto m = static_cast<std::int64_t>(q.size());
  for (std::int64_t j = m - 1; j >= 0; --j) {
    b.h(q[j]);
    for (std::int64_t k = j - 1; k >= 0; --k) {
      // π·unit / 2^d, d = j − k, as unit/2^d turned into (−1, 1]: an odd multiple of π/2^d, the class of π/2^d
      const auto d = static_cast<std::uint64_t>(j - k);
      math::Integer turns = math::denotation::mod(unit, math::power2(d + 1));
      if (turns > math::power2(d)) {
        turns -= math::power2(d + 1);
      }
      b.phase(q[j], x.mul(x.number(*Rational::fraction(turns, math::power2(d))), x.pi()),
              {circuit::Control{.qubit = q[k], .value = true}});
    }
  }
  for (std::int64_t i = 0; i < m / 2; ++i) {
    b.swap(q[i], q[m - 1 - i]);
  }
}

std::optional<mlir::Value> characterBlock(circuit::CircuitBuilder &b, math::ExactExprs &x, llvm::ArrayRef<Qubit> q,
                                          std::size_t s, const math::Integer &unit) {
  const std::size_t low = q.size() - s;
  std::optional<mlir::Value> projected;
  if (s > 0) { // ⟨+| on the top bits of the input, |+⟩ on the output's
    projected = b.alloc(static_cast<unsigned>(s));
    const std::vector<Qubit> to = circuit::CircuitBuilder::qubits(*projected);
    for (std::size_t k = 0; k < s; ++k) {
      b.h(q[low + k]);
      b.swap(q[low + k], to[k]);
      b.h(q[low + k]);
    }
  }
  qft(b, x, q.take_front(low), unit);
  return projected;
}

void characterLemma(math::ExactExprs &x, XId m, XId s, XId times, select::Inventory &inventory) {
  qftLemma(x, x.sub(m, s), times, inventory);
  inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::h, .count = x.mul(times, x.add(s, s))});
  inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::swap, .count = x.mul(times, s)});
  inventory.ancillas = x.add(inventory.ancillas, x.mul(times, s));
}

void qftLemma(math::ExactExprs &x, math::XId m, math::XId times, select::Inventory &inventory) {
  const XId zero = x.number(Rational(0));
  const XId one = x.number(Rational(1));
  const XId two = x.number(Rational(2));
  const XId parity = x.sub(one, x.positive(x.tz(x.add(m, two)))); // m mod 2
  const auto pi = [&](std::int64_t p, std::int64_t q) { return x.mul(x.number(*Rational::fraction(p, q)), x.pi()); };
  inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::h, .count = x.mul(times, m)});
  inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::phase,
                                               .controls = 1,
                                               .angle = pi(1, 2),
                                               .count = x.mul(times, x.max(zero, x.sub(m, one)))});
  inventory.groups.push_back(
      select::GateGroup{.kind = select::GateKind::phase,
                        .controls = 1,
                        .angle = pi(1, 4),
                        .count = x.mul(std::vector<XId>{times, x.number(*Rational::fraction(1, 2)),
                                                        x.max(zero, x.sub(m, one)), x.max(zero, x.sub(m, two))})});
  inventory.groups.push_back(
      select::GateGroup{.kind = select::GateKind::swap,
                        .count = x.mul(times, x.mul(x.number(*Rational::fraction(1, 2)), x.sub(m, parity)))});
}

} // namespace marble::construct
