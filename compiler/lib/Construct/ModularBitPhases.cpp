#include "Construct/ModularBitPhases.h"

#include "Construct/Registers.h"
#include "marble/Support/Check.h"

#include "marble/Support/InternalDiagnostic.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/Denotation.h"
#include <format>
#include <limits>

namespace marble::construct {
namespace {

using circuit::Qubit;
using math::XId;

// The lemma. With M' = M / gcd(a, M) = 2^t·K, K odd, bit i's angle is 2π·a'·2^i / M', a' prime to M'. Where K > 1,
// its reduced denominator keeps K: no multiple of π/4, so each of the w bits is an R (never a Clifford, a T or no
// gate). Where K = 1 it is an odd multiple of 2π / 2^d, d = t − i: R for d ≥ 4, T at d = 3, a Clifford at d = 2
// (±π/2) and d = 1 (π), the identity (no gate) for d ≤ 0. The bits of each class are counted by an indicator in the
// parameters, each class priced by one angle of it (π/8, π/4, π/2, π), which rows price exactly under any controls,
// since a control halves the angle and keeps the class (an odd K stays in the denominator; a power of 2's d + 1). For
// M = 2^k, t = k − tz(a) and K = 1 by its form; for any other M, [K > 1] and t are ExactExprs functions of a and M
// (`phase-odd-part`, `phase-twos`), open for a parameter and numbers at a target. a = 0 has no gate; M = 0 none
// either (phase(e, 0) = 1).

// The function of a and M at a size giving [K > 1] (with `odd`) or t, for |M| / gcd(|a|, |M|) = 2^t·K with K odd;
// 0 for M = 0 (no gate). Its work, a step per limb of the larger (a gcd, a quotient, the trailing zeros), is charged
// before it is done.
math::ExactExprs::Function reduced(bool odd) {
  return [odd](std::span<const math::Integer> args, const math::Context &ctx) -> std::optional<math::Integer> {
    if (args.size() != 2) {
      return std::nullopt;
    }
    const std::uint64_t limbs = 1 + std::max(args[0].bits(), args[1].bits()) / 64;
    if (!ctx.spend_ops(math::SaturatingCount(math::kStepOps) * limbs, "a phase's modulus").has_value()) {
      return std::nullopt;
    }
    const math::Integer m = math::abs(args[1]);
    if (m.is_zero()) {
      return math::Integer(0);
    }
    const math::Integer prime = math::divexact(m, math::gcd(math::abs(args[0]), m)); // M', at least 1
    const std::uint64_t t = math::trailing_zeros(prime);
    if (!odd) {
      return math::Integer(static_cast<std::int64_t>(t));
    }
    return math::Integer(math::divexact(prime, math::power2(t)) > math::Integer(1) ? 1 : 0);
  };
}

struct Residue {
  math::Integer modulus;
  math::Integer start;
};

std::expected<Residue, math::Error> residueAt(math::ExactExprs &x, const math::Names &names, XId slope, XId modulus);

// What a's form does not give past the bits budget: a coefficient that is no number at the target is one only because
// ExactExprs::at keeps a power past number_bits open (1 + 2^(2^25)), so the reading it lacks is the budget's refusal,
// `needed` bits where they are known.
math::Error pastTheBitsBudget(const math::ExactExprs &x, std::string message, std::optional<std::uint64_t> needed) {
  const std::uint64_t allowed = x.context().budget().number_bits;
  return math::over_resource("compiler.phase-residue", math::knobName(math::Knob::number_bits), needed, allowed,
                             std::move(message))
      .error();
}

// o mod 2^bits for a = o·2^s, o odd: a number where a is one or bits is within the bits budget; past the budget, o
// itself (a's value over its 2^s) where it is below 2^bits, since a residue of more bits than the budget is no number.
mlir::FailureOr<XId> residue(LowerContext &lx, XId a, const math::Integer &bits) {
  math::ExactExprs &x = lx.exact;
  if (const std::optional<math::Rational> v = x.rational(a)) {
    if (!v->is_integer()) { // the coefficient of an index formula: an integer by its sort, checked
      return lx.reportInternalError("lowering a diagonal phase",
                                    std::format("A phase's coefficient must be an integer, found {}", v->text()));
    }
    const math::Integer odd = math::divexact(v->numerator(), math::power2(math::trailing_zeros(v->numerator())));
    const std::optional<std::uint64_t> width = bits.as_natural_at_most(odd.bits()); // a cut below odd's own bits
    return x.number(math::Rational(width && *width < odd.bits() ? math::modulo_power2(odd, *width) : odd));
  }
  const std::string_view limit = math::knobName(math::Knob::number_bits);
  if (const std::optional<std::uint64_t> width = bits.as_natural_at_most(lx.queries.context().budget().number_bits)) {
    if (const std::optional<math::ExactExprs::TwoAdic> r = x.two_adic(a, *width)) {
      return x.number(math::Rational(r->unit));
    }
    return lx.declineOrReportFault(
        "lowering a diagonal phase", "cannot lower a phase",
        pastTheBitsBudget(x,
                          std::format("its coefficient is past the {} limit and its residue mod 2^{} is not read by "
                                      "its form: {}",
                                      limit, bits.text(), x.text(a)),
                          std::nullopt));
  }
  if (const std::optional<math::ExactExprs::TwoAdic> head = x.two_adic(a, 1)) {
    const XId odd = x.mul(a, x.pow_open(x.number(math::Rational(2)), x.number(-math::Rational(head->valuation))));
    if (x.less(x.abs(odd), x.pow_open(x.number(math::Rational(2)), x.number(math::Rational(bits)))) ==
        math::Truth::yes) {
      return odd;
    }
  }
  const std::optional<std::uint64_t> needed = bits.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  return lx.declineOrReportFault(
      "lowering a diagonal phase", "cannot lower a phase",
      pastTheBitsBudget(
          x, std::format("its coefficient's residue mod 2^{} is past the {} limit: {}", bits.text(), limit, x.text(a)),
          needed));
}

// 2^k mod m by squaring (m >= 1).
math::Integer twoToTheMod(std::uint64_t k, const math::Integer &m) {
  math::Integer result = math::denotation::mod(math::Integer(1), m);
  math::Integer base = math::denotation::mod(math::Integer(2), m);
  for (; k != 0; k >>= 1U) {
    if ((k & 1U) != 0) {
      result = math::denotation::mod(result * base, m);
    }
    base = math::denotation::mod(base * base, m);
  }
  return result;
}

// For M a number at the target: bit i's angle is 2π·r_i / M, r_i = a·2^i mod |M|; no gate where r_i = 0.
mlir::LogicalResult phases(LowerContext &lx, XId slope, XId modulusX, std::uint64_t i, Qubit bit) {
  math::ExactExprs &x = lx.exact;
  std::expected<Residue, math::Error> at = residueAt(x, lx.names, slope, modulusX);
  if (!at.has_value()) {
    return lx.declineOrReportFault("lowering a diagonal phase", "cannot lower a phase", at.error());
  }
  if (at->modulus.is_zero()) {
    return mlir::success(); // phase(e, 0) = 1
  }
  const math::Integer modulus = math::abs(at->modulus);
  const math::Integer r = math::denotation::mod(at->start * twoToTheMod(i, modulus), modulus);
  if (!r.is_zero()) { // 2π·a·2^i / M, its whole turns taken out
    const XId turns = x.number(*math::Rational::fraction(r, at->modulus));
    const XId two = x.number(math::Rational(compilerFault(CompilerFault::phase_wave_sign) ? -2 : 2));
    lx.builder.phase(bit, x.mul(std::vector<XId>{two, turns, x.pi()}));
  }
  return mlir::success();
}

// M = 2^k: bit i's angle by a's 2-adic reading, so that no number of k bits is built.
mlir::LogicalResult powerOf2Phases(LowerContext &lx, XId slope, XId exponent, std::uint64_t bitIndex, Qubit bit) {
  math::ExactExprs &x = lx.exact;
  std::expected<XId, math::Error> a = x.at(slope, lx.names); // its powers open past the bits budget
  std::expected<math::Integer, math::Error> k = x.count(exponent, lx.names);
  for (const math::Error *e : {a.has_value() ? nullptr : &a.error(), k.has_value() ? nullptr : &k.error()}) {
    if (e != nullptr) {
      return lx.declineOrReportFault("lowering a diagonal phase", "cannot lower a phase", *e);
    }
  }
  if (x.is_zero(*a) != math::Truth::yes) {
    // a = o·2^s, o odd: s and o mod 2^(e + 1) by a's 2-adic reading, a power by its exponent, so that 2^N·i at
    // N = 2^25 builds no number of 2^25 bits
    const std::optional<math::ExactExprs::TwoAdic> head = x.two_adic(*a, 1);
    if (!head) { // a number has its 2-adic head: a is past the bits budget
      return lx.declineOrReportFault("lowering a diagonal phase", "cannot lower a phase",
                                     pastTheBitsBudget(x,
                                                       std::format("its coefficient's trailing zeros are not read past "
                                                                   "the {} limit: {}",
                                                                   math::knobName(math::Knob::number_bits), x.text(*a)),
                                                       std::nullopt));
    }
    if (head->valuation.sign() < 0) { // the coefficient of an index formula: an integer by its sort
      return lx.reportInternalError("lowering a diagonal phase",
                                    std::format("A phase's coefficient must be an integer, found {}", x.text(*a)));
    }
    {
      // 2π·a·2^i / 2^k = π·o / 2^e, e = k − s − i − 1: none for e < 0 (whole turns), and o taken mod 2^(e + 1);
      // 2^(−e) is kept open past a number's most bits (ExactExprs::pow), so no modulus is refused for its size.
      const math::Integer e = *k - head->valuation - math::Integer(static_cast<std::int64_t>(bitIndex + 1));
      if (e.sign() < 0) {
        return mlir::success();
      }
      MARBLE_CHECK(o, residue(lx, *a, e + math::Integer(1)));
      const XId turns = x.mul(*o, x.pow(x.number(math::Rational(2)), x.number(-math::Rational(e))));
      lx.builder.phase(bit, x.mul(compilerFault(CompilerFault::phase_wave_sign) ? x.neg(turns) : turns, x.pi()));
    }
  }
  return mlir::success();
}

std::expected<Residue, math::Error> residueAt(math::ExactExprs &x, const math::Names &names, XId slope, XId modulus) {
  std::expected<math::Integer, math::Error> m = x.count(modulus, names);
  std::expected<XId, math::Error> a = x.at(slope, names); // its powers open past the bits budget
  for (const math::Error *e : {a.has_value() ? nullptr : &a.error(), m.has_value() ? nullptr : &m.error()}) {
    if (e != nullptr) {
      math::Error unread = *e; // its code and refusal kept
      unread.message = "its modulus or coefficient is not read here: " + e->message;
      return std::unexpected(std::move(unread));
    }
  }
  if (m->is_zero()) {
    return Residue{.modulus = *m, .start = math::Integer(0)};
  }
  // a mod |M|: a's number, or its residue by its form where it is past the number_bits limit (2^N·i at N = 2^25)
  const std::optional<math::Rational> number = x.rational(*a);
  if (number && !number->is_integer()) { // the coefficient of an index formula: an integer by its sort
    return math::internal_error(std::format("A phase's coefficient must be an integer, found {}", number->text()));
  }
  const std::optional<math::Integer> start =
      number ? std::optional(math::denotation::mod(number->numerator(), math::abs(*m))) : x.residue(*a, math::abs(*m));
  if (!start) {
    return std::unexpected(pastTheBitsBudget(
        x, "its coefficient's residue mod " + math::abs(*m).text() + " is not read: " + x.text(*a), std::nullopt));
  }
  return Residue{.modulus = *m, .start = *start};
}

} // namespace

std::optional<XId> powerOfTwoExponentOf(math::ExactExprs &x, const normalize::Queries &queries, XId modulus) {
  const auto &node = x.node(modulus);
  if (node.op == math::XOp::size)
    return powerOf2(x, queries.context(), math::PolyId{node.leaf});
  if (const std::optional<math::Rational> number = x.rational(modulus);
      number && number->is_integer() && number->numerator().sign() > 0 &&
      number->numerator() == math::power2(math::trailing_zeros(number->numerator())))
    return x.number(math::Rational(static_cast<std::int64_t>(math::trailing_zeros(number->numerator()))));
  return std::nullopt;
}

mlir::FailureOr<std::vector<select::GateGroup>> binaryWeightPhaseGroups(math::ExactExprs &x,
                                                                        normalize::Queries &queries, XId slope,
                                                                        XId modulusX, XId first, XId count) {
  const XId zero = x.number(math::Rational(0));
  const XId one = x.number(math::Rational(1));
  const XId a = slope;
  const std::optional<XId> k = powerOfTwoExponentOf(x, queries, modulusX);
  const XId some = x.positive(x.abs(a)); // a = 0: no gate
  // Read from a mod M, whose gcd with M is a's, so it is a number at a target even where a is past the bits budget.
  const auto reading = [&](const char *name, bool odd) -> mlir::FailureOr<XId> {
    std::expected<XId, math::Error> read =
        x.call(x.function(name, reduced(odd), odd ? math::Growth::constant : math::Growth::polylog),
               std::vector<XId>{x.mod(a, modulusX), modulusX});
    if (!read) {
      return reportInternalError(queries.terms().here(), "counting a diagonal phase's gates", read.error());
    }
    return *read;
  };
  XId odd = zero; // [K > 1]: every bit an R
  XId d0 = zero;  // t: bit i's d is t − i where K = 1
  if (k) {
    d0 = x.sub(*k, x.tz(a));
  } else {
    MARBLE_CHECK(oddPart, reading("phase-odd-part", true));
    MARBLE_CHECK(twos, reading("phase-twos", false));
    odd = *oddPart;
    d0 = *twos;
  }
  const XId even = x.sub(one, odd);
  const XId end = x.add(first, count);
  // [first <= y < first + count] for an integer y
  const auto within = [&](XId y) {
    const XId shifted = x.add(x.sub(y, first), one);
    return x.sub(x.positive(shifted), x.positive(x.sub(shifted, count)));
  };
  // the bits i of the range with d = t - i at least 4: i <= d0 - 4
  const XId rCount = x.max(zero, x.sub(x.neg(x.max(x.neg(end), x.neg(x.sub(d0, x.number(math::Rational(3)))))), first));
  const auto pi = [&](std::int64_t p, std::int64_t q) {
    return x.mul(x.number(*math::Rational::fraction(p, q)), x.pi());
  };
  return std::vector<select::GateGroup>{
      select::GateGroup{.kind = select::GateKind::phase,
                        .angle = pi(1, 8),
                        .count = x.mul(some, x.add(x.mul(odd, count), x.mul(even, rCount)))},
      select::GateGroup{.kind = select::GateKind::phase,
                        .angle = pi(1, 4),
                        .count = x.mul(std::vector<XId>{some, even, within(x.sub(d0, x.number(math::Rational(3))))})},
      select::GateGroup{.kind = select::GateKind::phase,
                        .angle = pi(1, 2),
                        .count = x.mul(std::vector<XId>{some, even, within(x.sub(d0, x.number(math::Rational(2))))})},
      select::GateGroup{.kind = select::GateKind::phase,
                        .angle = pi(1, 1),
                        .count = x.mul(std::vector<XId>{some, even, within(x.sub(d0, one))})}};
}

std::optional<MissingPrice> missingBinaryWeightPrice(math::ExactExprs &exact, const math::Names &names, XId slope,
                                                     XId modulus, std::optional<XId> powerOfTwoExponent) {
  if (powerOfTwoExponent)
    return std::nullopt;
  const auto reading = residueAt(exact, names, slope, modulus);
  return reading ? std::nullopt : std::optional(MissingPrice::unknown("a phase's " + reading.error().message));
}

mlir::LogicalResult writeBinaryWeightPhase(LowerContext &lower, XId slope, XId modulus, std::uint64_t bitIndex,
                                           Qubit bit) {
  if (const std::optional<XId> exponent = powerOfTwoExponentOf(lower.exact, lower.queries, modulus))
    return powerOf2Phases(lower, slope, *exponent, bitIndex, bit);
  return phases(lower, slope, modulus, bitIndex, bit);
}

} // namespace marble::construct
