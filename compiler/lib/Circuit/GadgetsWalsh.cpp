// The exact Walsh angles W[m] = Σ_j (−1)^popcount(j & m) θ_j / n of a multiplexed rotation.
// With at most log₂ n distinct θ (a loader's 0, ±c and padding), each value's indicator pattern is
// transformed over the integers and W[m] is a flat sum of those values. Otherwise each W[m] in which at most
// bit_width(n) values other than numbers and π survive (as in most of a Toeplitz matrix's or an odd function's angles)
// is their flat sum with its exact multiple of π and rational part (GadgetsWalshForms.h), so exact zeros and multiples
// of π show in its form; every other W[m] is the θ's Walsh transform as one defined value (ExactExprs::walsh_angles),
// a node that its readers decide, class and write from its balls, the transform of the θ's balls (WalshTransform.h).
// Where its balls leave a question about it open (settledByItsBalls), it is written from its exact form: where they
// leave its class open, the flat sum of its values with those related exactly read as one (relatedValues) if that
// settles it; else the transform's butterflies.

#include <algorithm>
#include <bit>
#include <utility>

#include "llvm/ADT/DenseMap.h"

#include "GadgetsWalshForms.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Circuit/Qasm.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/WalshTransform.h"

namespace marble::circuit {

using math::Integer;
using math::Rational;
using math::XId;

namespace {

// W[m] as its exact flat form: its multiple of π, its rational and its few other values' terms.
XId flatForm(math::ExactExprs &x, const KnownWalshAngle &known) {
  std::vector<XId> terms{x.mul(x.number(known.pi), x.pi()), x.number(known.rational)};
  for (const auto &[value, weight] : known.terms) {
    terms.push_back(x.mul(x.number(weight), value));
  }
  return x.add(terms);
}

// Every W[m] as the transform's butterflies over the θ, as written: a sum node of two operands each, n·log₂ n of them
// shared by all the angles, for the angles whose balls do not decide their class (a zero or a multiple of π/4 by an
// identity of more values than relatedValues sets beside each other): the decider reads them as it reads any sums, each
// node once and charged, and the exact tests (an expansion, the turns' exact test) read through them.
std::vector<XId> walshButterflies(math::ExactExprs &x, llvm::ArrayRef<XId> thetas, XId scale) {
  const std::uint64_t n = thetas.size();
  std::vector<XId> w(n);
  for (std::uint64_t j = 0; j < n; ++j) {
    w[j] = x.mul(scale, thetas[j]);
  }
  for (std::uint64_t h = 1; h < n; h *= 2) {
    for (std::uint64_t block = 0; block < n; block += 2 * h) {
      for (std::uint64_t j = block; j < block + h; ++j) {
        const XId a = w[j];
        const XId b = w[j + h];
        w[j] = x.butterfly(a, b, false);
        w[j + h] = x.butterfly(a, b, true);
      }
    }
    if (x.context().meter_refused()) {
      return {};
    }
  }
  return w;
}

// The nodes of the transform's butterflies over the θ that a flat form can also make, made before the flat forms and
// in the butterflies' order: each θ_j/n, then each butterfly whose operands are equal or one of them 0, which folds to
// their double, 0, an operand or its negation (ExactExprs::butterfly). A flat sum's terms are ordered by their nodes'
// places, so each angle's text is the one it had when the butterflies were made for every table where some angle has
// no flat form. Example: θ_34 = θ_35 = 2·arccos(3/11) at n = 64 make 1/16·arccos(3/11) at the first level, before any
// flat form. Any other butterfly, a sum or two different numbers' sum (whose denominator grows with the level), is not
// made: it is named by its operands, so that two equal ones still fold. Once every operand is such a one or 0, no
// butterfly makes a node, and the rest is not read. False where the meter refused.
bool makeFoldingButterflies(math::ExactExprs &x, llvm::ArrayRef<XId> thetas, XId scale) {
  constexpr std::uint64_t kNotMade = std::uint64_t{1} << 32U; // an operand at or past it: a sum not made, by index
  const std::uint64_t n = thetas.size();
  const std::uint64_t zero = x.number(Rational(0)).value;
  std::vector<std::uint64_t> w(n);
  for (std::uint64_t j = 0; j < n; ++j) {
    w[j] = x.mul(scale, thetas[j]).value;
  }
  llvm::DenseMap<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t> notMade; // by operands, and the sign
  const auto node = [](std::uint64_t v) { return XId{static_cast<std::uint32_t>(v)}; };
  const auto isZero = [&](std::uint64_t v) {
    return v < kNotMade && x.node(node(v)).op == math::XOp::number && x.node(node(v)).number.is_zero();
  };
  const auto fold = [&](std::uint64_t a, std::uint64_t b, bool subtract) -> std::uint64_t {
    if (a < kNotMade && b < kNotMade && (a == b || isZero(a) || isZero(b))) {
      return x.butterfly(node(a), node(b), subtract).value;
    }
    if (a == b && subtract) {
      return zero;
    }
    if (isZero(b) || (isZero(a) && !subtract)) {
      return isZero(b) ? a : b;
    }
    const std::uint64_t sign = subtract ? kNotMade : 0;
    return notMade.try_emplace({a, b + sign}, kNotMade + notMade.size()).first->second;
  };
  for (std::uint64_t h = 1; h < n; h *= 2) {
    if (!x.context().spend_ops(math::SaturatingCount(n), "making the Walsh angles' folding butterflies")) {
      return false;
    }
    bool made = false; // whether an operand is still a node other than 0
    for (std::uint64_t block = 0; block < n; block += 2 * h) {
      for (std::uint64_t j = block; j < block + h; ++j) {
        const std::uint64_t a = w[j];
        const std::uint64_t b = w[j + h];
        w[j] = fold(a, b, false);
        w[j + h] = fold(a, b, true);
        made = made || (w[j] < kNotMade && !isZero(w[j])) || (w[j + h] < kNotMade && !isZero(w[j + h]));
      }
    }
    if (x.context().meter_refused()) {
      return false;
    }
    if (!made) {
      break;
    }
  }
  return true;
}

// What W[m]'s balls settle of the questions asked of a rotation's angle after this, which decides how it is written.
// Those are its class (pricing's T and R, Select/Inventory.cpp; the circuit's count and its check, Circuit/Count.cpp,
// Compile/LowerAll.cpp), so whether it is 0, a multiple of π/4 or of π; its sign and its turn in the period
// (ExactExprs::reduce_angle); and its nearest double as the file writes it (Circuit/QasmAngle.cpp), which the count of
// the written file, δ and every reader take.
//  - every question: it stands as its defined value, walsh_angle(L, m). Some ball holds no multiple of π/4, which
//    settles the class, the sign and the turn; its balls give its nearest double (the writer's, since |W[m]| < 2π keeps
//    it in the period's range: an average of the θ in (−2π, 2π], and ±2π a multiple of π/4); and the writer's own
//    question has its answer (period 4π, every caller's gate being a rotation). Its negation, as an inverse writes it,
//    is settled with it: its balls are W[m]'s negated, and rounding to nearest is odd.
//  - its class but not its double: its exact form, the transform's butterflies, as any exact angle is written. No
//    identity hides a zero or a quarter in it, so no relation is looked for. Example: an angle about 5·10^-302 holds
//    no multiple of π/4 in its 1,024-bit ball, but that ball, 2^-1020 wide, holds many doubles.
//  - not its class (a multiple of π/4 in its ball at every precision): it may be a zero or a quarter that an identity
//    of values whose forms differ hides, so the values related exactly are read as one first (relatedValues).
enum class Settled : std::uint8_t { everything, itsClass, nothing };
Settled settledByItsBalls(math::ExactExprs &x, XId angle, bool nearAQuarter) {
  if (nearAQuarter) {
    return Settled::nothing;
  }
  return x.nearest(angle).has_value() && x.rotation(angle).decided && writable(x, angle, true) ? Settled::everything
                                                                                               : Settled::itsClass;
}

} // namespace

std::vector<XId> walshAngles(math::ExactExprs &x, llvm::ArrayRef<XId> input) {
  if (input.empty()) {
    return {};
  }
  const std::uint64_t n = input.size();
  const auto levels = static_cast<std::uint64_t>(std::bit_width(n) - 1);
  const std::uint64_t spentBefore = x.context().work_spent(); // the steps charged to these angles from here
  if (!x.context().spend_ops(math::walsh_transform_ops(n), "preparing the Walsh transform's angles")) {
    return {};
  }
  std::vector<XId> thetas;
  thetas.reserve(input.size());
  for (const XId angle : input) {
    thetas.push_back(x.normalize_angle_terms(angle));
    if (x.context().meter_refused()) {
      return {};
    }
  }
  if (n == 1) {
    return {thetas[0]};
  }
  // Angle i is W[gray(i)], by the fast transform's n log₂ n steps rather than the sum's n² terms. With at most log₂ n
  // distinct values among the θ, each value's indicator pattern is transformed over the integers and W[m] is a flat sum
  // of at most log₂ n terms, in which exact zeros cancel as like terms.
  std::vector<XId> distinct;
  std::vector<std::uint64_t> distinctOf(n);
  for (std::uint64_t j = 0; j < n && distinct.size() <= levels; ++j) {
    if (!math::check_for_compilation_stop(x.context())) {
      return {};
    }
    const auto at = std::ranges::find(distinct, thetas[j]);
    distinctOf[j] = static_cast<std::uint64_t>(at - distinct.begin());
    if (at == distinct.end()) {
      distinct.push_back(thetas[j]);
    }
  }
  // 1/n made before either branch reads the θ, as it always was: a sum's terms are ordered by their nodes' places
  const XId scale = x.number(*Rational::fraction(Integer(1), Integer(static_cast<std::int64_t>(n))));
  std::vector<XId> w(n);
  if (distinct.size() <= levels) {
    const auto patternWork = math::walsh_transform_ops(n) * 2;
    if (!x.context().spend_ops(patternWork * distinct.size(), "transforming the distinct Walsh angles")) {
      return {};
    }
    std::vector<std::vector<Integer>> counts(distinct.size(), std::vector<Integer>(n));
    for (std::uint64_t j = 0; j < n; ++j) {
      counts[distinctOf[j]][j] = Integer(1);
      if (!math::check_for_compilation_stop(x.context())) {
        return {};
      }
    }
    for (std::vector<Integer> &pattern : counts) {
      if (!math::walsh_transform(pattern, x.context())) {
        return {};
      }
    }
    for (std::uint64_t m = 0; m < n; ++m) {
      std::vector<XId> terms;
      for (std::size_t a = 0; a < distinct.size(); ++a) {
        if (!counts[a][m].is_zero()) {
          terms.push_back(x.mul(x.number(Rational(counts[a][m])), distinct[a]));
        }
      }
      w[m] = x.mul(scale, x.add(terms));
      if (x.context().meter_refused()) {
        return {};
      }
    }
  } else {
    const std::optional<WalshAngleForms> forms = walshAnglesKnownByForm(x, thetas);
    if (!forms || x.context().meter_refused()) {
      return {};
    }
    const std::vector<std::optional<KnownWalshAngle>> &known = forms->known;
    // the butterflies' nodes first where they were made, beside flat forms
    const auto flat = [](const std::optional<KnownWalshAngle> &k) { return k.has_value(); };
    if (std::ranges::any_of(known, flat) && !std::ranges::all_of(known, flat) &&
        !makeFoldingButterflies(x, thetas, scale)) {
      return {};
    }
    std::vector<std::uint64_t> manyValues; // the m whose W[m] keeps more values: walsh_angle(L, m), L the θ's list
    for (std::uint64_t m = 0; m < n; ++m) {
      if (known[m]) { // as the exact value
        w[m] = flatForm(x, *known[m]);
      } else {
        manyValues.push_back(m);
      }
      if (x.context().meter_refused()) {
        return {};
      }
    }
    // Each angle as what its own balls, refined as the decider refines any value's, settle of it (settledByItsBalls):
    // its defined value, its butterflies, or its form with related values read as one, else its butterflies. One
    // whose balls hold a multiple of π/4 at every precision (an exact zero, or a value 10^-400 from one) is not asked
    // of the exact tests here, nor one whose double they leave open.
    const std::vector<std::pair<XId, bool>> angles = x.walsh_angles(thetas, manyValues);
    if (angles.size() != manyValues.size()) {
      return {};
    }
    std::vector<std::uint64_t> classOpen;
    std::vector<std::uint64_t> exact; // written from the butterflies
    for (std::size_t k = 0; k < manyValues.size(); ++k) {
      const auto &[angle, nearAQuarter] = angles[k];
      switch (settledByItsBalls(x, angle, nearAQuarter)) {
      case Settled::everything:
        w[manyValues[k]] = angle;
        break;
      case Settled::itsClass:
        exact.push_back(manyValues[k]);
        break;
      case Settled::nothing:
        classOpen.push_back(manyValues[k]);
        break;
      }
      if (x.context().meter_refused()) {
        return {};
      }
    }
    // A zero or a multiple of π/4 by an identity of values whose forms differ (arg(1 + i) and arg(2 + 2i) are two
    // forms of π/4) is its flat form with the values related exactly read as one, so that the zeros they hide cancel
    // by their form; any other angle these leave is written from the butterflies.
    if (!classOpen.empty()) {
      // the search wastes at most as much as these angles have cost so far (relatedValues)
      const std::uint64_t credit = x.context().work_spent() - spentBefore;
      const auto related = walshAnglesKnownAfterRelating(x, thetas, forms->others, classOpen, credit);
      if (!related || x.context().meter_refused()) {
        return {};
      }
      for (const std::uint64_t m : classOpen) {
        if (const std::optional<KnownWalshAngle> &relatedForm = (*related)[m]) {
          w[m] = flatForm(x, *relatedForm);
        } else {
          exact.push_back(m);
        }
        if (x.context().meter_refused()) {
          return {};
        }
      }
    }
    // The transform's butterflies, made once, which the decider and the exact tests read through.
    if (!exact.empty()) {
      const std::vector<XId> butterflies = walshButterflies(x, thetas, scale);
      if (butterflies.empty()) {
        return {};
      }
      for (const std::uint64_t m : exact) {
        w[m] = butterflies[m];
      }
    }
  }
  std::vector<XId> out;
  out.reserve(n);
  for (std::uint64_t i = 0; i < n; ++i) {
    out.push_back(w[i ^ (i >> 1U)]);
  }
  return out;
}

} // namespace marble::circuit
