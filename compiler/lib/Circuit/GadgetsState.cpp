// The table state |0⟩ → t/‖t‖ for a real table t with signs, by a binary tree of angles. The angles are computed
// apart from the circuit, so the one list is both what the circuit applies and what a lemma prices.

#include "marble/Circuit/Gadgets.h"

#include <algorithm>
#include <format>

namespace marble::circuit {

using math::Rational;
using math::XId;

// Each tree node splits its block of values in half, and its angle 2·atan2(‖upper‖, ‖lower‖) gives each half its share
// of amplitude. At the last level the halves are single values, and 2·atan2(b, a) on the signed pair sets the signs.
std::expected<TableAngles, std::string> tableStateAngles(math::ExactExprs &x, unsigned w, llvm::ArrayRef<XId> values,
                                                         bool nonnegative) {
  const std::uint64_t n = std::uint64_t{1} << w;
  if (values.size() > n) {
    return std::unexpected(std::format("a table of {} values on {} qubits", values.size(), w));
  }
  const XId zero = x.number(Rational(0));
  const XId two = x.number(Rational(2));
  // Whether v < 0. No one circuit is right for both signs, so a sign that cannot be decided is a refusal. A value at
  // least 0 by its form (a magnitude: a root, a width, a size at least 0 on the domain, their products and sums:
  // ExactExprs::positive_form) is decided so at every size, as a state's amplitudes √w of weights are; asking its sign
  // of the enclosures instead fails wherever it reads a parameter (1/2 · √L).
  // A principal square root, and a product of such roots and of values at least 0 by their form: an amplitude is a
  // real value, and a real principal root is never below 0 whatever is known of the sign of what it roots (√((P − 1)²)
  // written √2 · √((P − 1)(P/2 − 1/2)), whose second factor no form decides).
  const auto rootOrMagnitude = [&](XId v) {
    const auto one = [&](XId f) { return x.node(f).op == math::XOp::sqrt || x.positive_form(f); };
    const auto &n = x.node(v);
    return one(v) || (n.op == math::XOp::mul && std::ranges::all_of(n.args, one));
  };
  const auto negative = [&](XId v) -> std::expected<bool, std::string> {
    if (nonnegative || x.positive_form(v) || rootOrMagnitude(v)) {
      return false;
    }
    const math::Truth below = x.less(v, zero);
    if (below == math::Truth::unknown) {
      return std::unexpected("the sign of a table's value is not decided: " + x.text(v));
    }
    return below == math::Truth::yes;
  };
  TableAngles out;
  if (w == 0) { // one value: |0⟩ times its sign
    if (!values.empty()) {
      const std::expected<bool, std::string> below = negative(values[0]);
      if (!below.has_value()) {
        return std::unexpected(below.error());
      }
      out.negative = *below;
    }
    return out;
  }
  std::vector<XId> squares; // |t_j|², 0 past the table's length
  squares.reserve(n);
  for (std::uint64_t j = 0; j < n; ++j) {
    squares.push_back(j < values.size() ? x.mul(values[j], values[j]) : zero);
  }
  const auto squaredNorm = [&](std::uint64_t lo, std::uint64_t hi) {
    return x.add(std::vector<XId>(squares.begin() + static_cast<std::ptrdiff_t>(lo),
                                  squares.begin() + static_cast<std::ptrdiff_t>(hi)));
  };
  // The angle between two halves' norms, 2·arccos(√(L / (L + U))) for the lower half's squared norm L and the upper
  // half's U: the ratio is formed of the sums of squares, before any root, so that two halves in a rational proportion
  // (equal halves: L / 2L) give the root of that number, where √L / √(2L) of a nested radical L is one value in a form
  // no reader folds (an angle that is π/2 cost the exact decision of a degree-8 number to be read as one).
  const auto angleOfNorms = [&](XId upper, XId lower) -> XId {
    const XId whole = x.add(lower, upper);
    if (x.is_zero(whole) == math::Truth::yes || x.is_zero(upper) == math::Truth::yes) {
      return zero;
    }
    return x.mul(two, x.acos(x.sqrt(x.quotient(lower, whole))));
  };
  // 2·atan2(s, c) as 2·arccos(c / r), negated where s < 0; 0 for (0, 0). A norm s needs no sign test (`signedS`).
  const auto angle = [&](XId s, XId c, bool signedS) -> std::expected<XId, std::string> {
    const XId r = x.sqrt(x.add(x.mul(s, s), x.mul(c, c)));
    if (x.is_zero(r) == math::Truth::yes) {
      return zero;
    }
    // s = 0 with c > 0 is angle 0 exactly; the arccos form fails there, as c / √(c²) is not provably within [−1, 1]
    if (x.is_zero(s) == math::Truth::yes && x.less(zero, c) == math::Truth::yes) {
      return zero;
    }
    // A lower value at least 0 by its form (an amplitude that is a root): its share c / r is the root of c² / r², the
    // ratio formed before the root as between two norms above.
    const bool lowerIsAMagnitude = nonnegative || x.positive_form(c) || rootOrMagnitude(c);
    const XId share =
        lowerIsAMagnitude ? x.sqrt(x.quotient(x.mul(c, c), x.add(x.mul(s, s), x.mul(c, c)))) : x.quotient(c, r);
    const XId a = x.mul(two, x.acos(share));
    if (!signedS) {
      return a;
    }
    const std::expected<bool, std::string> below = negative(s);
    if (!below.has_value()) {
      return std::unexpected(below.error());
    }
    return *below ? x.neg(a) : a;
  };
  for (unsigned level = 0; level < w; ++level) { // the target bit w − 1 − level, under the bits above it
    const unsigned span = w - level;             // each node covers 2^span values
    std::vector<XId> thetas;
    for (std::uint64_t node = 0; node < (std::uint64_t{1} << level); ++node) {
      const std::uint64_t lo = node << span;
      const std::uint64_t mid = lo + (std::uint64_t{1} << (span - 1));
      const std::uint64_t hi = lo + (std::uint64_t{1} << span);
      const std::expected<XId, std::string> theta =
          span == 1 ? angle(mid < values.size() ? values[mid] : zero, lo < values.size() ? values[lo] : zero, true)
                    : std::expected<XId, std::string>(angleOfNorms(squaredNorm(mid, hi), squaredNorm(lo, mid)));
      if (const auto &cut = x.context().meter_refusal()) {
        return std::unexpected(cut->message);
      }
      if (!theta.has_value()) {
        return std::unexpected(theta.error());
      }
      thetas.push_back(*theta);
    }
    out.levels.push_back(std::move(thetas));
  }
  return out;
}

// The levels' multiplexed rotations on `reg`, top bit first (or backwards, each negated, when inverse).
void applyTableAngles(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const TableAngles &angles, bool inverse) {
  const auto w = static_cast<unsigned>(reg.size());
  if (angles.negative) {
    b.gphase(b.exact().pi());
  }
  std::vector<unsigned> order(angles.levels.size());
  for (unsigned level = 0; level < order.size(); ++level) {
    order[level] = level;
  }
  if (inverse) {
    std::ranges::reverse(order);
  }
  for (const unsigned level : order) {
    const unsigned span = w - level;
    std::vector<Qubit> controls;
    for (unsigned above = w; above-- > span;) { // the most significant first
      controls.push_back(reg[above]);
    }
    multiplexedRy(b, controls, reg[span - 1], angles.levels[level], inverse);
  }
}

std::expected<void, std::string> tableState(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, llvm::ArrayRef<XId> values,
                                            bool inverse, bool nonnegative) {
  std::expected<TableAngles, std::string> angles =
      tableStateAngles(b.exact(), static_cast<unsigned>(reg.size()), values, nonnegative);
  if (!angles.has_value()) {
    return std::unexpected(angles.error());
  }
  applyTableAngles(b, reg, *angles, inverse);
  return {};
}

} // namespace marble::circuit
