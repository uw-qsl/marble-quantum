#include "Construct/StepFormsPhasesBits.h"

#include <array>

#include "Construct/BitAmplitudeRotations.h"
#include "Construct/BitMatrix.h"
#include "Construct/BitProductPhases.h"
#include "Construct/ModularBitPhases.h"
#include "Construct/Registers.h"
#include "Construct/Uniform.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Support/Check.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/Denotation.h"

// Each kind below calls its gadget and prices with the groups of the gadget's lemma, in the order the gadget writes
// them.

namespace marble::construct::steps {
namespace {

using math::Integer;
using math::Rational;
using math::XId;
using select::GateGroup;
using select::GateKind;

constexpr std::uint8_t gatesPass = 1U << static_cast<unsigned>(PricePass::gates);

// ---------------------------------------------------------------------------------------------------------------
// Reading the term: only the verbs and literals of the operands
// ---------------------------------------------------------------------------------------------------------------

bool isVerb(const StepBuilder &b, Term t, Verb verb) { return b.verbOf(t) == verb; }

bool isInteger(const StepBuilder &b, Term t, std::int64_t value) {
  return isVerb(b, t, Verb::integer) && b.literalOf(t) == value;
}

// The qubit that a control `qubit == 1` names, or none.
std::optional<Term> oneQubitControl(const StepBuilder &b, Term control) {
  if (!isVerb(b, control, Verb::wireIs))
    return std::nullopt;
  const auto parts = b.operands(control);
  if (parts.size() != 2 || !isInteger(b, parts[1], 1))
    return std::nullopt;
  return parts[0];
}

// 2^k as a power of the integer 2 whose exponent is a binder: its binder.
std::optional<Term> powerOfTwoOfBinder(const StepBuilder &b, Term t) {
  if (!isVerb(b, t, Verb::power))
    return std::nullopt;
  const auto parts = b.operands(t);
  if (parts.size() == 2 && isInteger(b, parts[0], 2) && isVerb(b, parts[1], Verb::binder))
    return parts[1];
  return std::nullopt;
}

// c * 2^k, either order: the term c and the binder k.
struct ScaledByPowerOfTwo {
  Term other;
  Term binder;
};
std::optional<ScaledByPowerOfTwo> scaledByPowerOfTwo(const StepBuilder &b, Term t) {
  if (!isVerb(b, t, Verb::multiply))
    return std::nullopt;
  const auto parts = b.operands(t);
  if (parts.size() != 2)
    return std::nullopt;
  if (const auto k = powerOfTwoOfBinder(b, parts[1]))
    return ScaledByPowerOfTwo{.other = parts[0], .binder = *k};
  if (const auto k = powerOfTwoOfBinder(b, parts[0]))
    return ScaledByPowerOfTwo{.other = parts[1], .binder = *k};
  return std::nullopt;
}

struct BinaryWeightAngle {
  Term slope;
  Term modulus;
  Term binder;
};
std::optional<BinaryWeightAngle> binaryWeightAngle(const StepBuilder &b, Term angle) {
  if (!isVerb(b, angle, Verb::fractionOfTurn))
    return std::nullopt;
  const auto parts = b.operands(angle);
  if (parts.size() != 2)
    return std::nullopt;
  const auto scaled = scaledByPowerOfTwo(b, parts[0]);
  if (!scaled)
    return std::nullopt;
  return BinaryWeightAngle{.slope = scaled->other, .modulus = parts[1], .binder = scaled->binder};
}

// base^(step * 2^k) somewhere in an angle: its base, step and binder.
struct ScaledPower {
  Term base;
  Term step;
  Term binder;
  Term exponent; // step * 2^k
};
// NOLINTNEXTLINE(misc-no-recursion): one level per nesting of the angle, at most 16 (depth is checked first)
std::optional<ScaledPower> scaledPowerIn(const StepBuilder &b, Term t, unsigned depth = 0) {
  if (depth > 16)
    return std::nullopt;
  if (isVerb(b, t, Verb::power)) {
    const auto parts = b.operands(t);
    if (parts.size() == 2)
      if (const auto scaled = scaledByPowerOfTwo(b, parts[1]))
        return ScaledPower{.base = parts[0], .step = scaled->other, .binder = scaled->binder, .exponent = parts[1]};
  }
  for (const Term part : b.operands(t))
    if (const auto found = scaledPowerIn(b, part, depth + 1))
      return found;
  return std::nullopt;
}

// ---------------------------------------------------------------------------------------------------------------
// Exact helpers
// ---------------------------------------------------------------------------------------------------------------

// The angle of a body's group whose value reads the repeat's binder: an opaque function of this name on (a, b,
// binder), so that the repeat asks the summation lemmas for it (the lemma reads a and b from the body step).
std::uint32_t markerFunction(math::ExactExprs &x, const char *name) {
  return x.function(
      name, [](std::span<const Integer>, const math::Context &) -> std::optional<Integer> { return std::nullopt; },
      math::Growth::constant);
}

mlir::FailureOr<XId> markerAngle(PriceContext &ctx, const Step &step, const char *name,
                                 std::span<const XId> arguments) {
  const std::expected<XId, math::Error> call = ctx.exact.call(markerFunction(ctx.exact, name), arguments);
  if (!call) {
    (void)ctx.stop(step, name);
    return mlir::failure();
  }
  return *call;
}

// The inverse of a kind that runs backwards by a flag.
std::optional<Step> inverted(const Step &step) {
  Step back = step;
  back.inverse = !back.inverse;
  return back;
}

// ---------------------------------------------------------------------------------------------------------------
// phaseOnBinaryWeight: controlled_by(bit, phase(fraction_of_turn(c * 2^k, m)))
// ---------------------------------------------------------------------------------------------------------------

constexpr const char *binaryWeightMarker = "bit-weight-phase";

mlir::LogicalResult priceBinaryWeight(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  const std::array arguments{step.values[0], step.values[1], step.values[2]};
  MARBLE_CHECK(marker, markerAngle(ctx, step, binaryWeightMarker, arguments));
  const XId angle = *marker;
  ctx.inventory.groups.push_back(
      GateGroup{.kind = GateKind::phase, .angle = angle, .count = ctx.exact.number(Rational(1))});
  return mlir::success();
}

mlir::LogicalResult writeBinaryWeight(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(qubits, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(bit, ctx.count(step.values[2]));
  const std::optional<std::uint64_t> index = bit->as_natural_at_most(UINT64_MAX);
  if (!index || qubits->size() != 1)
    return ctx.internalError(step, "A bit's phase is written on one qubit, at its own position");
  return writeBinaryWeightPhase(ctx.lower, step.values[0], step.values[1], *index, (*qubits)[0]);
}

} // namespace

std::optional<std::vector<GateGroup>> phases_bits::sumBinaryWeights(PriceContext &ctx, const Step &body,
                                                                    const GateGroup &group, const Binder &binder,
                                                                    Value count, Value first) {
  // The body's operands: slope, modulus, the bit (the binder).
  if (body.kind != &phaseOnBinaryWeight || body.values.size() != 3 || body.values[2] != binder.variable)
    return std::nullopt;
  auto groups = binaryWeightPhaseGroups(ctx.exact, ctx.queries, body.values[0], body.values[1], first, count);
  if (mlir::failed(groups))
    return std::nullopt;
  for (GateGroup &each : *groups) {
    each.controls = group.controls;
    each.inForce = group.inForce;
  }
  return std::move(groups);
}

bool phases_bits::acceptsBinaryWeight(const StepBuilder &b, Term node) {
  const auto parts = b.operands(node);
  if (parts.size() != 2 || !oneQubitControl(b, parts[0]) || !isVerb(b, parts[1], Verb::phaseBy))
    return false;
  const auto angle = b.operands(parts[1]);
  return angle.size() == 1 && binaryWeightAngle(b, angle[0]).has_value();
}

mlir::LogicalResult phases_bits::emitBinaryWeight(StepBuilder &b, Term node) {
  const auto parts = b.operands(node);
  const auto shape = binaryWeightAngle(b, b.operands(parts[1])[0]);
  const auto qubit = b.wires(*oneQubitControl(b, parts[0]));
  const auto slope = b.value(shape->slope);
  const auto modulus = b.value(shape->modulus);
  const auto binder = b.binderOf(shape->binder); // the enclosing repeat binds it
  const std::optional<Value> bit = binder ? std::optional(binder->variable) : std::nullopt;
  if (!qubit || !slope || !modulus || !bit)
    return b.stop(node, "a phase by the weight of a bit");
  Step step{.kind = &phaseOnBinaryWeight};
  step.wires.push_back(*qubit);
  step.values = {*slope, *modulus, *bit};
  b.emit(std::move(step));
  return mlir::success();
}

namespace {

// ---------------------------------------------------------------------------------------------------------------
// bitMonomialPhases: repeat(bit_monomials(...), t -> controlled_by(bits(t), phase(fraction_of_turn(coefficient(t),
// m))))
// ---------------------------------------------------------------------------------------------------------------

mlir::LogicalResult priceBitMonomials(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  auto gates = construct::priceBitMonomials(ctx.exact, ctx.queries, step.values);
  if (mlir::failed(gates))
    return mlir::failure();
  for (GateGroup &group : gates->groups)
    ctx.inventory.groups.push_back(group);
  ctx.weaken(gates->claim);
  return mlir::success();
}

mlir::LogicalResult writeBitMonomials(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(qubits, ctx.qubits(step.wires[0]));
  return writeBitMonomialPhases(ctx.lower, step.values, *qubits);
}

// repeat over `bitMonomials` whose body is controlled_by(monomialBits(t),
// phase(fraction_of_turn(monomialCoefficient(t), m))).
} // namespace

bool phases_bits::acceptsBitMonomials(const StepBuilder &b, Term node) {
  const auto parts = b.operands(node); // items, index, body
  if (parts.size() != 3 || !isVerb(b, parts[0], Verb::bitMonomials) || !isVerb(b, parts[2], Verb::controlled))
    return false;
  const auto body = b.operands(parts[2]);
  if (body.size() != 2 || !isVerb(b, body[0], Verb::monomialBits) || !isVerb(b, body[1], Verb::phaseBy))
    return false;
  const auto angle = b.operands(body[1]);
  return angle.size() == 1 && isVerb(b, angle[0], Verb::fractionOfTurn) &&
         isVerb(b, b.operands(angle[0])[0], Verb::monomialCoefficient);
}

mlir::LogicalResult phases_bits::emitBitMonomials(StepBuilder &b, Term node) {
  const auto family = b.operands(b.operands(node)[0]); // the register, then the encoding of the polynomial
  const auto wires = b.wires(family[0]);
  if (!wires)
    return b.stop(node, "the bits of a register");
  Step step{.kind = &bitMonomialPhases};
  step.wires.push_back(*wires);
  for (const Term entry : family.drop_front()) {
    const auto value = b.value(entry);
    if (!value)
      return b.stop(node, "a coefficient of a polynomial in the bits");
    step.values.push_back(*value);
  }
  b.emit(std::move(step));
  return mlir::success();
}

namespace {

// ---------------------------------------------------------------------------------------------------------------
// multiplexedRotation: for_each_value_of(one qubit, v -> rotate_y(target, angle(v)))
// ---------------------------------------------------------------------------------------------------------------

constexpr const char *nivenMarker = "multiplexed-power-angle";

mlir::LogicalResult priceMultiplexed(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  // values: angle(v), base, step, k. One bit's two Walsh rotations and CNOTs, summed over the bits by the lemma.
  const std::array arguments{step.values[1], step.values[2], step.values[3]};
  MARBLE_CHECK(marker, markerAngle(ctx, step, nivenMarker, arguments));
  const XId angle = *marker;
  ctx.inventory.groups.push_back(
      GateGroup{.kind = GateKind::ry, .angle = angle, .count = ctx.exact.number(Rational(1))});
  return mlir::success();
}

mlir::LogicalResult writeMultiplexed(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(control, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(target, ctx.qubits(step.wires[1]));
  if (control->size() != 1 || target->size() != 1 || !step.binder)
    return ctx.internalError(step, "A multiplexed rotation is written on one control and one target");
  // The form took exactly 2 acos((1 - v + v w) / max(1, |w|)), w = base^(step 2^k): the branches v = 0, 1 are the
  // angles (GeometricBitWeights.cpp, bitThetas of 1 and w), built the same way (the power kept open), so that the
  // written angles are those expressions.
  auto &x = ctx.lower.exact;
  MARBLE_CHECK(base, ctx.value(step.values[1]));
  MARBLE_CHECK(exponent, ctx.value(step.values[4]));
  std::vector<XId> angles = bitThetas(x, x.number(Rational(1)), x.pow_open(*base, *exponent));
  // The named fault exchanges the zero and one branches of the multiplexed rotation.
  if (compilerFault(CompilerFault::bit_product_branch_swap))
    std::swap(angles[0], angles[1]);
  circuit::multiplexedRy(ctx.builder(), {(*control)[0]}, (*target)[0], angles, step.inverse);
  return mlir::success();
}

// 2 * acos((1 - v + v * w) / maximum(1, abs(w))) with w = base^(step * 2^k) and v the value's binder: the rotation
// whose branches are 2 acos(1 / max(1, |w|)) and 2 acos(w / max(1, |w|)).
bool isBitWeightAngle(const StepBuilder &b, Term angle, Term value) {
  const auto is = [&](Term t, Verb verb, std::size_t count) {
    return isVerb(b, t, verb) && b.operands(t).size() == count;
  };
  if (!is(angle, Verb::multiply, 2) || !isInteger(b, b.operands(angle)[0], 2) ||
      !is(b.operands(angle)[1], Verb::arccosine, 1))
    return false;
  const Term quotient = b.operands(b.operands(angle)[1])[0];
  if (!is(quotient, Verb::divide, 2))
    return false;
  const Term numerator = b.operands(quotient)[0];
  const Term largest = b.operands(quotient)[1];
  if (!is(numerator, Verb::add, 2) || !is(largest, Verb::maximum, 2) || !isInteger(b, b.operands(largest)[0], 1) ||
      !is(b.operands(largest)[1], Verb::magnitude, 1))
    return false;
  const Term w = b.operands(b.operands(largest)[1])[0];
  const Term zeroBranch = b.operands(numerator)[0];
  const Term oneBranch = b.operands(numerator)[1];
  if (!is(zeroBranch, Verb::subtract, 2) || !isInteger(b, b.operands(zeroBranch)[0], 1) ||
      b.operands(zeroBranch)[1] != value || !is(oneBranch, Verb::multiply, 2) || b.operands(oneBranch)[0] != value ||
      b.operands(oneBranch)[1] != w || !is(w, Verb::power, 2))
    return false;
  return scaledByPowerOfTwo(b, b.operands(w)[1]).has_value();
}

// For_each_value_of on one qubit (every code), its body one rotation about Y of one qubit by that angle.
} // namespace

bool phases_bits::acceptsMultiplexed(const StepBuilder &b, Term node) {
  const auto parts = b.operands(node); // q, the value, the body
  if (parts.size() != 3 || b.literalOf(node) != 0 || !isVerb(b, parts[2], Verb::rotate) ||
      b.literalOf(parts[2]) != 0) // Axis::y
    return false;
  const auto rotation = b.operands(parts[2]);
  return rotation.size() == 2 && isBitWeightAngle(b, rotation[1], parts[1]);
}

mlir::LogicalResult phases_bits::emitMultiplexed(StepBuilder &b, Term node) {
  const auto parts = b.operands(node);
  const auto rotation = b.operands(parts[2]);
  const auto power = scaledPowerIn(b, rotation[1]);
  // The value's binder first: the angle reads it.
  const Binder valueBinder = b.bind(parts[1]);
  const auto control = b.wires(parts[0]);
  const auto target = b.wires(rotation[0]);
  const auto angle = b.value(rotation[1]);
  const auto base = b.value(power->base);
  const auto stepValue = b.value(power->step);
  // w's exponent, step 2^k with the binder symbolic: the writer raises the base to it, the power kept open.
  const auto exponent = b.value(power->exponent);
  const auto binder = b.binderOf(power->binder); // the enclosing repeat binds it
  const std::optional<Value> bit = binder ? std::optional(binder->variable) : std::nullopt;
  if (!control || !target || !angle || !base || !stepValue || !bit || !exponent)
    return b.stop(node, "a rotation multiplexed on a qubit");
  Step step{.kind = &multiplexedRotation};
  step.wires = {*control, *target};
  step.values = {*angle, *base, *stepValue, *bit, *exponent};
  step.binder = valueBinder;
  b.emit(std::move(step));
  return mlir::success();
}

namespace {

std::optional<Step> inverseMultiplexed(const Step &step) {
  Step back = step;
  back.inverse = !back.inverse;
  return back;
}

// The lemma: bit b's angles are 2 acos(g / A) of g_0 = 1 and g_1 = base^(step 2^b), A = max(|g_0|, |g_1|). Where the
// bits are a number (a fixed register) each is classified (Niven: acos of a rational is a rational multiple of pi only
// at 0, +-1/2 and +-1, so the angles are R except where |g_1| is 0, 1/2, 1 or 2, which base and step 2^b show without
// building g_1); else every bit is an R, exact for a rational ratio outside 0 and +-1, a bound otherwise.
} // namespace

std::optional<std::vector<GateGroup>> phases_bits::sumMultiplexed(PriceContext &ctx, const Step &body,
                                                                  const GateGroup &group, const Binder &binder,
                                                                  Value count, Value first) {
  auto &x = ctx.exact;
  // The body's operands: the angle, base, step, the bit (the binder), w's exponent.
  if (body.kind != &multiplexedRotation || body.values.size() != 5 || body.values[3] != binder.variable)
    return std::nullopt;
  const XId base = body.values[1];
  const XId stepValue = body.values[2];
  const XId one = x.number(Rational(1));
  std::vector<GateGroup> groups;
  const auto bitGroups = [&](XId branch, XId times, bool classify) {
    select::Inventory scratch{
        .width = x.number(Rational(0)), .ancillas = x.number(Rational(0)), .temporaries = x.number(Rational(0))};
    bitLemma(x, bitThetas(x, one, branch), times, classify, scratch);
    for (GateGroup &each : scratch.groups) {
      each.controls += group.controls;
      each.inForce = group.inForce;
      groups.push_back(each);
    }
  };
  const std::optional<Rational> bits = x.rational(count);
  const std::optional<Rational> start = x.rational(first);
  if (bits && start && bits->is_integer() && start->is_integer()) { // a fixed register: each bit classified
    const std::optional<Rational> baseNumber = x.rational(base);
    const std::optional<Rational> power = x.rational(stepValue);
    const bool niven = baseNumber && power && power->is_integer();
    const auto special = [&](std::int64_t b) {
      const Rational e = *power * Rational(math::power2(static_cast<std::uint64_t>(b)));
      const Rational m = math::abs(*baseNumber);
      return m.is_zero() || m == Rational(1) || e.is_zero() ||
             (e == Rational(1) && (m == Rational(2) || m == *Rational::fraction(1, 2))) ||
             (e == Rational(-1) && (m == Rational(2) || m == *Rational::fraction(1, 2)));
    };
    const std::int64_t from = static_cast<std::int64_t>(*start->numerator().as_natural_at_most(INT64_MAX));
    const std::int64_t to = from + static_cast<std::int64_t>(*bits->numerator().as_natural_at_most(INT64_MAX));
    for (std::int64_t bit = from; bit < to; ++bit) {
      const XId branch =
          x.pow_open(base, x.mul(stepValue, x.number(Rational(math::power2(static_cast<std::uint64_t>(bit))))));
      bitGroups(branch, one, !niven || special(bit));
    }
    return groups;
  }
  // a parameter width: R each, exact for a rational ratio outside {0, 1, -1}, else a bound
  const XId ratio = x.pow_open(base, stepValue);
  const std::optional<Rational> s = x.rational(ratio);
  if (!s || s->is_zero() || *s == Rational(1) || *s == Rational(-1))
    ctx.weaken(select::CountBound{});
  bitGroups(ratio, count, false);
  return groups;
}

namespace {

// ---------------------------------------------------------------------------------------------------------------
// geometricState: prepare_state(geometric(count, ratio), q)
// ---------------------------------------------------------------------------------------------------------------

mlir::LogicalResult priceGeometric(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  // G_n(r): U_n's tree with an Ry for each Hadamard, each an R; its inverse costs the same.
  appendUnderControls(ctx, step, stateGroups(ctx.exact, true, step.values[0], ctx.exact.number(Rational(1))));
  return mlir::success();
}

mlir::LogicalResult writeGeometric(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(qubits, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(count, ctx.count(step.values[0]));
  circuit::geometric(ctx.builder(), *qubits, *count, step.values[1], step.inverse);
  return mlir::success();
}

} // namespace

bool phases_bits::acceptsGeometric(const StepBuilder &b, Term node) {
  return b.literalOf(node) == static_cast<int>(marble::declaration::detail::TableKind::geometric) &&
         b.operands(node).size() == 3;
}

mlir::LogicalResult phases_bits::emitGeometric(StepBuilder &b, Term node) {
  const auto parts = b.operands(node); // q, count, ratio
  const auto qubits = b.wires(parts[0]);
  const auto count = b.value(parts[1]);
  const auto ratio = b.value(parts[2]);
  if (!qubits || !count || !ratio)
    return b.stop(node, "a geometric state");
  Step step{.kind = &geometricState};
  step.wires.push_back(*qubits);
  step.values = {*count, *ratio};
  b.emit(std::move(step));
  return mlir::success();
}

namespace {

// ---------------------------------------------------------------------------------------------------------------
// oneQubitMatrix: circuit_of(matrix_of_entries(a, b, c, d), one qubit)
// ---------------------------------------------------------------------------------------------------------------

BitTable tableOf(const Step &step) { return {step.values[0], step.values[1], step.values[2], step.values[3]}; }

mlir::LogicalResult priceOneQubit(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  auto &x = ctx.exact;
  const std::optional<BitDecomposition> plan = decomposeBitMatrix(x, tableOf(step));
  if (!plan)
    return ctx.stop(step, "a one-qubit matrix decided 0, or complex and not diagonal");
  select::Inventory scratch{
      .width = x.number(Rational(0)), .ancillas = x.number(Rational(0)), .temporaries = x.number(Rational(0))};
  bitDecompositionLemma(x, *plan, x.number(Rational(1)), scratch);
  for (GateGroup &group : scratch.groups)
    ctx.inventory.groups.push_back(group);
  ctx.ancillas.push_back(scratch.ancillas);
  return mlir::success();
}

mlir::LogicalResult writeOneQubit(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(qubits, ctx.qubits(step.wires[0]));
  const std::optional<BitDecomposition> plan = decomposeBitMatrix(ctx.lower.exact, tableOf(step));
  if (!plan || qubits->size() != 1)
    return ctx.internalError(step, "A one-qubit matrix must have a decomposition and one qubit");
  MARBLE_CHECK(placed, bitDecompositionAt(ctx.lower, *plan));
  writeBitDecomposition(ctx.lower, *placed, (*qubits)[0]);
  return mlir::success();
}

} // namespace

bool phases_bits::acceptsOneQubit(const StepBuilder &b, Term node) {
  const auto parts = b.operands(node); // matrix, qubits
  return parts.size() == 2 && isVerb(b, parts[0], Verb::explicitMatrix) && b.operands(parts[0]).size() == 5;
}

mlir::LogicalResult phases_bits::emitOneQubit(StepBuilder &b, Term node) {
  const auto parts = b.operands(node);
  const auto qubit = b.wires(parts[1]);
  if (!qubit)
    return b.stop(node, "the qubit of a one-qubit matrix");
  Step step{.kind = &oneQubitMatrix};
  step.wires.push_back(*qubit);
  for (const Term entry : b.operands(parts[0]).drop_front()) {
    const auto value = b.value(entry);
    if (!value)
      return b.stop(node, "an entry of a one-qubit matrix");
    step.values.push_back(*value);
  }
  // The record's text of the decomposition ("rotation per bit", "LCU per bit"); a diagonal matrix gives none (the
  // header's name stands).
  if (const auto plan = decomposeBitMatrix(b.exact(), tableOf(step)); plan && !plan->diagonal)
    step.description = std::string(plan->description());
  b.emit(std::move(step));
  return mlir::success();
}

namespace {

std::optional<Step> noInverse(const Step &) { return std::nullopt; }

} // namespace

// ---------------------------------------------------------------------------------------------------------------
// The kinds and the tables
// ---------------------------------------------------------------------------------------------------------------

const StepKind phaseOnBinaryWeight{.name = "phase by the weight of a bit",
                                   .passes = gatesPass,
                                   .price = priceBinaryWeight,
                                   .write = writeBinaryWeight};
const StepKind bitMonomialPhases{.name = "phases of the terms of a polynomial in bits",
                                 .passes = gatesPass,
                                 .price = priceBitMonomials,
                                 .write = writeBitMonomials,
                                 .inverse = noInverse};
const StepKind multiplexedRotation{.name = "rotation multiplexed on a qubit",
                                   .passes = gatesPass,
                                   .price = priceMultiplexed,
                                   .write = writeMultiplexed,
                                   .inverse = inverseMultiplexed};
const StepKind geometricState{.name = "geometric state",
                              .passes = gatesPass,
                              .price = priceGeometric,
                              .write = writeGeometric,
                              .inverse = inverted,
                              .underControls = true};
const StepKind oneQubitMatrix{.name = "one-qubit matrix",
                              .passes = gatesPass,
                              .price = priceOneQubit,
                              .write = writeOneQubit,
                              .inverse = noInverse};

} // namespace marble::construct::steps
