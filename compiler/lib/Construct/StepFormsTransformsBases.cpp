// The forms and kinds of StepFormsTransformsBases.h. The Fourier transform's gadget calls are the deleted
// FourierCircuit.cpp's `transform` verbatim; its price is that file's price for the transform alone (the narrower
// side's flags, the move and the scalar's phase are steps of their own).
//
// F_N with a = 2^s·u on `in`, N = 2^n by its form: the character block (Characters.h): the all-ones block on the top
// s′ = min(s, n) bits, the QFT with u on the others. Any other N = 2^α·K, K odd, u a unit mod N:
// F_N = P_out·(F_(2^α) ⊗ F_K)·P_in, P_in(y) = (y mod 2^α, y mod K), P_out(k₁, k₂) = (k₁K + k₂2^α) mod N, both
// bijections by the Chinese remainders; F_K is the odd transform (FourierOdd.cpp). α = |c|·√(2^s′·N) either way, σ₁.

#include "Construct/StepFormsTransformsBases.h"

#include <format>

#include "Construct/Characters.h"
#include "Construct/Fourier.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Circuit/ModularInverse.h"
#include "marble/Support/Check.h"
#include "marble/math/Denotation.h"

namespace marble::construct::steps {
namespace {

using circuit::Control;
using circuit::Qubit;
using math::Integer;
using math::Rational;
using math::XId;

constexpr std::uint8_t pricedIn(PricePass pass) { return static_cast<std::uint8_t>(1U << static_cast<unsigned>(pass)); }

// ---- the transform, written (FourierCircuit.cpp's `transform`) ----

// F_N with a = 2^s·u on `in`, N = 2^α·K: the block on the 2^α part and the odd transform between the Chinese
// remainder maps; the block's register to postselect, where it has one.
mlir::FailureOr<std::optional<mlir::Value>> transform(LowerContext &lx, const Integer &modulus, std::uint64_t s,
                                                      const Integer &unit, llvm::ArrayRef<Qubit> in) {
  circuit::CircuitBuilder &b = lx.builder;
  using Projection = std::optional<mlir::Value>;
  if (modulus <= Integer(1)) { // F_1 = [1]; Range 0 has no entries
    return Projection();
  }
  const std::uint64_t a = math::trailing_zeros(modulus);
  const Integer k = math::divexact(modulus, math::power2(a));
  const std::uint64_t top = std::min(s, a); // the block's all-ones bits
  const Integer lowUnit = math::denotation::mod(unit, math::power2(a - top));
  if (k == Integer(1)) {
    return characterBlock(b, lx.exact, in, top, lowUnit);
  }
  const Integer twoA = math::power2(a);
  std::optional<Integer> inverse; // 2^(−a) mod K, for P_out
  if (a > 0) {
    auto unitInverse = circuit::inverseModuloIfUnit(twoA, k);
    if (!unitInverse) {
      b.reject(std::move(unitInverse).error());
      return mlir::failure();
    }
    inverse = *std::move(unitInverse);
  }
  const llvm::ArrayRef<Qubit> low = in.take_front(a);
  const llvm::ArrayRef<Qubit> high = in.drop_front(a);
  // padding: x_hi ≥ K is moved to a register G, outside the arithmetic register, both postselected on 0 at the end
  const mlir::Value flag = b.alloc(1);
  const mlir::Value garbage = b.alloc(static_cast<unsigned>(high.size()));
  circuit::compareAtLeast(b, high, k, circuit::CircuitBuilder::qubits(flag)[0]);
  for (std::size_t i = 0; i < high.size(); ++i) {
    b.swap(high[i], circuit::CircuitBuilder::qubits(garbage)[i],
           {Control{.qubit = circuit::CircuitBuilder::qubits(flag)[0], .value = true}});
  }
  const Integer twist = math::denotation::mod(math::power2(s) * unit, k); // u₂
  // P_in: x_hi ← u₂·(2^a·x_hi + x_lo) mod K (nothing where u₂·2^a ≡ 1 and a = 0)
  circuit::multiplyInPlace(b, high, twist * twoA, k);
  for (std::size_t j = 0; j < low.size(); ++j) {
    const circuit::CircuitBuilder::Controlled under(b, {Control{.qubit = low[j], .value = true}});
    circuit::addConstantModulus(b, high, math::denotation::mod(twist * math::power2(j), k), k);
  }
  Projection projected;
  if (a > 0) {
    projected = characterBlock(b, lx.exact, low, top, lowUnit);
  }
  std::expected<XId, math::Error> success = fourierSuccess(lx.exact, k);
  if (!success) {
    b.reject(std::move(success).error());
    return mlir::failure();
  }
  fourierOddCircuit(b, lx.exact, high, k, fourierRotation(lx.exact, *success));
  if (inverse) { // P_out: k_lo = K·k₁ mod 2^a, k_hi = k₂ − 2^(−a)·k_lo mod K
    circuit::multiplyInPlace(b, low, k, twoA);
    for (std::size_t j = 0; j < low.size(); ++j) {
      const circuit::CircuitBuilder::Controlled under(b, {Control{.qubit = low[j], .value = true}});
      circuit::addConstantModulus(b, high, -(*inverse * math::power2(j)), k);
    }
  }
  b.postselect(flag);
  b.postselect(garbage);
  return projected;
}

mlir::LogicalResult writeFourier(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(modulus, ctx.count(step.values[0]));
  MARBLE_CHECK(twist, ctx.count(step.values[1]));
  MARBLE_CHECK(qubits, ctx.qubits(step.wires[0]));
  if (twist->sign() == 0)
    return ctx.internalError(step, "a Fourier transform with twist 0");
  const std::uint64_t halvings = math::trailing_zeros(*twist);
  const Integer unit = math::divexact(*twist, math::power2(halvings));
  MARBLE_CHECK(projected, transform(ctx.lower, *modulus, halvings, unit, *qubits));
  // the block's register is postselected as the verb ends: a narrower side (its restriction, written beside) has no
  // block, so nothing of the circuit sits between the two postselects
  if (projected->has_value())
    ctx.builder().postselect(**projected);
  return mlir::success();
}

// ---- the transform, priced ----

// The exponent n of a modulus that is 2^n by its form, as the reading of the entry decides it.
std::optional<XId> exponentOfModulus(PriceContext &ctx, XId modulus) {
  const auto &node = ctx.exact.node(modulus);
  if (node.op == math::XOp::size)
    return powerOf2(ctx.exact, ctx.queries.context(), math::PolyId(node.leaf));
  // 2^n written as a power (the size of a register's extent 2^n reads so)
  if (node.op == math::XOp::pow && node.args.size() == 2 && ctx.exact.node(node.args[0]).op == math::XOp::number &&
      ctx.exact.node(node.args[0]).number == Rational(2))
    return node.args[1];
  if (node.op == math::XOp::number && node.number.is_integer() && node.number.numerator().sign() > 0) {
    const Integer &value = node.number.numerator();
    const std::uint64_t twos = math::trailing_zeros(value);
    if (value == math::power2(twos))
      return ctx.exact.number(Rational(static_cast<std::int64_t>(twos)));
  }
  return std::nullopt;
}

// Every qubit the list keeps beside the data so far: the inventory's ancillas and each step's.
XId heldSoFar(PriceContext &ctx) {
  llvm::SmallVector<XId, 4> held{ctx.inventory.ancillas};
  llvm::append_range(held, ctx.ancillas);
  return ctx.exact.add(held);
}

mlir::LogicalResult priceFourier(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  math::ExactExprs &x = ctx.exact;
  const XId modulus = step.values[0];
  const std::optional<Rational> twist = x.rational(step.values[1]);
  if (!twist || !twist->is_integer() || twist->numerator().sign() == 0)
    return ctx.stop(step, "a Fourier transform whose twist is not a closed nonzero integer");
  const std::uint64_t halvings = math::trailing_zeros(twist->numerator());
  const Integer unit = math::divexact(twist->numerator(), math::power2(halvings));
  const XId zero = x.number(Rational(0));
  const std::optional<XId> exponent = exponentOfModulus(ctx, modulus);
  const XId width = exponent ? *exponent : x.width(modulus);
  select::Inventory part{.groups = {}, .width = width, .ancillas = zero, .temporaries = zero};
  // A transform acting on the whole of the input or the output (the wider side's register: the narrower side's codes
  // are a part of the transform's) is the circuit's width: that register's, as the price writes it (n for 2^n
  // codes, the width of 2^n spelled n by math wherever it is read).
  const auto &acted = step.wires.front().spans;
  if (acted.size() == 1 && (acted.front().slot == Slot::input() || acted.front().slot == Slot::output()) &&
      x.is_zero(acted.front().start) == math::Truth::yes && (!exponent || acted.front().width == *exponent))
    ctx.inventory.width = acted.front().width;
  // What the list priced before the transform (the narrower columns' flags) runs beside it.
  const std::size_t besideGroups = ctx.inventory.groups.size();
  const bool phasedBefore = !ctx.inventory.phases.empty();
  const XId besideTemporaries = ctx.inventory.temporaries;
  if (exponent) {
    // s′ = min(s, n) as -max(-s, -n): the number s where that is decided on the domain
    const XId split = x.number(Rational(static_cast<std::int64_t>(halvings)));
    const XId top = x.neg(x.max(x.neg(split), x.neg(*exponent)));
    const std::optional<Rational> decided = x.rational(top);
    if (decided && decided->is_zero())
      qftLemma(x, width, x.number(Rational(1)), part); // the plain QFT: no block
    else
      characterLemma(x, *exponent, top, x.number(Rational(1)), part);
  } else {
    auto counted = fourierInventory(x, modulus, halvings, unit);
    if (!counted)
      return ctx.stop(step, "the Fourier transform's gate counts");
    part = *std::move(counted);
  }
  llvm::append_range(ctx.inventory.groups, part.groups);
  ctx.ancillas.push_back(part.ancillas);
  ctx.workspace.push_back(part.temporaries);
  for (auto &phase : select::takePhases(part))
    select::appendPhase(ctx.inventory, std::move(phase));
  // A transform in phases (the odd modulus's stretches): what ran before it is a phase of its own after them, holding
  // every qubit kept so far, as the price runs a flag alongside it (its peak is otherwise not read).
  if (!phasedBefore && besideGroups > 0 && !ctx.inventory.phases.empty())
    select::appendPhase(ctx.inventory,
                        select::Inventory{.groups = std::vector<select::GateGroup>(
                                              ctx.inventory.groups.begin(),
                                              ctx.inventory.groups.begin() + static_cast<std::ptrdiff_t>(besideGroups)),
                                          .width = ctx.inventory.width,
                                          .ancillas = heldSoFar(ctx),
                                          .temporaries = besideTemporaries});
  return mlir::success();
}

std::optional<Step> noInverse(const Step &) { return std::nullopt; }

// ---- the lemma of a register's bit phases ----

// c·π / 2^E as c and E, where the angle is written so: a quotient by a power of two, or a product with a power of two.
struct Dyadic {
  Rational multiple;
  XId exponent;
};
std::optional<Dyadic> dyadicOf(math::ExactExprs &x, XId angle) {
  const auto &node = x.node(angle);
  const auto numerator = [&](XId value) -> std::optional<Rational> {
    if (value == x.pi())
      return Rational(1);
    const auto &n = x.node(value);
    if (n.op == math::XOp::mul && n.args.size() == 2) {
      for (const auto [number, pi] : {std::pair(n.args[0], n.args[1]), std::pair(n.args[1], n.args[0])})
        if (pi == x.pi() && x.node(number).op == math::XOp::number)
          return x.node(number).number;
    }
    return std::nullopt;
  };
  const auto twoPower = [&](XId value) -> std::optional<XId> {
    const auto &n = x.node(value);
    if (n.op == math::XOp::pow && n.args.size() == 2 && x.node(n.args[0]).op == math::XOp::number &&
        x.node(n.args[0]).number == Rational(2))
      return n.args[1];
    return std::nullopt;
  };
  if (node.op == math::XOp::quotient && node.args.size() == 2) {
    const auto multiple = numerator(node.args[0]);
    const auto exponent = twoPower(node.args[1]);
    if (multiple && exponent)
      return Dyadic{.multiple = *multiple, .exponent = *exponent};
  }
  if (node.op == math::XOp::mul) {
    std::optional<Rational> multiple;
    std::optional<XId> exponent;
    bool pi = false;
    for (const XId factor : node.args) {
      if (factor == x.pi())
        pi = true;
      else if (x.node(factor).op == math::XOp::number)
        multiple = x.node(factor).number;
      else if (const auto power = twoPower(factor))
        exponent = x.neg(*power);
      else
        return std::nullopt;
    }
    if (pi && exponent)
      return Dyadic{.multiple = multiple.value_or(Rational(1)), .exponent = *exponent};
  }
  return std::nullopt;
}

} // namespace

// A repeat over the bits j = 0 … n − 1 of a register of n qubits whose body is a phase at c·π/2^(n − 1 − j), c an
// integer: the bit's class by e = n − 1 − j against a = tz(c): e < a a multiple of 2π (I), e = a a multiple of π (Z),
// e = a + 1 an S, e = a + 2 a T, e ≥ a + 3 an R. Each class keeps its own representative angle (the circuit's count
// reads each angle's class and residue, also under a control, which halves an angle). Under a control the classes are
// those of c = 1 (Z, S, and an R at π/4 for all the rest, which is three rotations each).
std::optional<std::vector<select::GateGroup>> bitPhases(PriceContext &ctx, const Step &, const select::GateGroup &group,
                                                        const Binder &binder, Value count, Value first) {
  if (group.kind != select::GateKind::phase || !group.angle)
    return std::nullopt;
  math::ExactExprs &x = ctx.exact;
  const auto firstValue = x.rational(first);
  if (!firstValue || !firstValue->is_zero())
    return std::nullopt;
  const auto dyadic = dyadicOf(x, *group.angle);
  if (!dyadic || !dyadic->multiple.is_integer() || dyadic->multiple.numerator().sign() == 0)
    return std::nullopt;
  // e = A − j with A free of j, and the bits j < n with A = n − 1
  const XId top = x.add(dyadic->exponent, binder.variable);
  if (readsBinder(x, top, binder))
    return std::nullopt;
  const XId one = x.number(Rational(1));
  const XId zero = x.number(Rational(0));
  if (x.is_zero(x.sub(x.add(top, one), count)) != math::Truth::yes)
    return std::nullopt;
  const std::uint64_t a = math::trailing_zeros(dyadic->multiple.numerator());
  const auto angle = [&](std::int64_t numerator, std::int64_t halvings = 0) {
    return x.mul(x.number(math::times_prime_power(Rational(numerator), Integer(2), -halvings)), x.pi());
  };
  std::vector<select::GateGroup> out;
  const auto add = [&](XId at, XId copies) {
    select::GateGroup next = group;
    next.angle = at;
    next.count = copies;
    out.push_back(next);
  };
  const XId width = count;
  // The controls of the circuit's own are the one the bank puts on the ancilla (the controls of the enclosing
  // circuits are in force and are added to the groups after). Uncontrolled, the classes by the angle's 2-adic
  // valuation: I (a multiple of 2 pi) for e < a, Z for e = a, S, T, then R; each class keeps its own representative
  // angle (the circuit's count reads each angle's class and residue, also under a control, which halves an angle).
  if (group.controls == 0) {
    const XId shift = x.number(Rational(static_cast<std::int64_t>(a)));
    add(angle(2), x.sub(width, x.max(zero, x.sub(width, shift))));                    // I: min(a, n)
    add(angle(1), x.positive(x.sub(width, shift)));                                   // Z
    add(angle(1, 1), x.positive(x.sub(width, x.add(shift, one))));                    // S
    add(angle(1, 2), x.positive(x.sub(width, x.add(shift, x.number(Rational(2))))));  // T
    add(angle(1, 3), x.max(zero, x.sub(width, x.add(shift, x.number(Rational(3)))))); // R
    return out;
  }
  // Under one control the classes are those of c = 1: Z, S, and an R at pi/4 for all the rest (three rotations each).
  if (group.controls != 1 || a != 0)
    return std::nullopt;
  add(angle(1), x.positive(width));
  add(angle(1, 1), x.positive(x.sub(width, one)));
  add(angle(1, 2), x.max(zero, x.sub(width, x.number(Rational(2)))));
  return out;
}

const StepKind fourierTransform{.name = "fourier transform",
                                .passes = pricedIn(PricePass::gates),
                                .price = priceFourier,
                                .write = writeFourier,
                                .inverse = noInverse};

// ---- the forms ----

bool acceptsFourierTransform(const StepBuilder &, Term) { return true; }

mlir::LogicalResult emitFourierTransform(StepBuilder &builder, Term node) {
  const auto operands = builder.operands(node);
  const auto q = builder.wires(operands[0]);
  const auto modulus = builder.value(operands[1]);
  const auto twist =
      operands.size() > 2 ? builder.value(operands[2]) : std::optional<Value>(builder.exact().number(Rational(1)));
  if (!q || !modulus || !twist)
    return builder.stop(node, std::format("a Fourier transform whose qubits, modulus or twist is not read ({}{}{})",
                                          q ? "" : "qubits ", modulus ? "" : "modulus ", twist ? "" : "twist"));
  builder.emit(
      Step{.kind = &fourierTransform, .wires = {*q}, .values = {*modulus, *twist}, .source = builder.sourceOf(node)});
  return mlir::success();
}

} // namespace marble::construct::steps
