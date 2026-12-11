// The weights' state |0⟩ → Σ_j √(w_j)|j⟩ / √(Σ w), for weights w_j ≥ 0 that are exact sums of cosines of rational
// multiples of π. A node's angle 2·arccos(√(S_lo / (S_lo + S_hi))) comes from the weights' sums, so nothing is squared
// after a root. The exact engine cannot tell two forms of one value apart (cos(π/8) and √(2 + √2)/2 are different
// basis elements to it), so an angle that is a rational multiple of π is written as that multiple wherever its cosine
// can be recognized. Angles that cancel by symmetry then cancel by form, and each Walsh angle of the table is either
// a rational multiple of π or decided by its enclosure.

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <map>

#include "marble/Circuit/Gadgets.h"
#include "marble/math/RealBall.h"

namespace marble::circuit {

using math::Rational;
using math::XId;

namespace {

// A value as a rational combination of basis elements: each term of a sum (or the value itself) is a rational times
// its non-number factors, which are the key; zero terms are dropped.
using Basis = std::map<std::vector<XId>, Rational>;

Basis combination(const math::ExactExprs &x, XId e) {
  Basis out;
  const auto term = [&](XId t) {
    const math::ExactExprs::Node &n = x.node(t);
    Rational coefficient(1);
    std::vector<XId> member;
    if (n.op == math::XOp::number) {
      coefficient = n.number;
    } else if (n.op == math::XOp::mul) {
      for (const XId f : n.args) {
        if (x.node(f).op == math::XOp::number) {
          coefficient *= x.node(f).number;
        } else {
          member.push_back(f);
        }
      }
    } else {
      member.push_back(t);
    }
    out[member] += coefficient;
  };
  if (x.node(e).op == math::XOp::add) {
    for (const XId t : x.node(e).args) {
      term(t);
    }
  } else {
    term(e);
  }
  std::erase_if(out, [](const auto &entry) { return entry.second.is_zero(); });
  return out;
}

XId expression(math::ExactExprs &x, const Basis &basis) {
  std::vector<XId> terms;
  for (const auto &[member, coefficient] : basis) {
    std::vector<XId> factors{x.number(coefficient)};
    factors.insert(factors.end(), member.begin(), member.end());
    terms.push_back(x.mul(factors));
  }
  return terms.empty() ? x.number(Rational(0)) : x.add(terms);
}

// The rational r with q = r·p when p and q are proportional combinations of the same basis, else none. It is read here
// because the engine folds a quotient of numbers only, so it would not see q / p as rational.
std::optional<Rational> proportion(const Basis &p, const Basis &q) {
  if (p.empty() || p.size() != q.size()) {
    return std::nullopt;
  }
  std::optional<Rational> ratio;
  for (auto [pi, qi] = std::pair(p.begin(), q.begin()); pi != p.end(); ++pi, ++qi) {
    if (pi->first != qi->first) {
      return std::nullopt;
    }
    std::expected<Rational, math::Error> r = math::divide(qi->second, pi->second);
    if (!r.has_value() || (ratio.has_value() && !(*ratio == *r))) {
      return std::nullopt;
    }
    ratio = *std::move(r);
  }
  return ratio;
}

// The precisions c's ball is read at: the first whose arccos is finite, finer where a denominator's ball holds two
// candidates.
constexpr std::array<long, 3> kCosineBits{64, 256, 1024};

// The r = j / d in [0, 1] with cos(rπ) = c, for d = 2^k or 3·2^k with k ≤ maxBits, else none. Its candidates are the
// integers j in the ball of d·arccos(c)/π, which holds a true r's j: at most one where the ball is narrower than 1, the
// ball read at a finer precision where it holds two. The denominators are tried from the least, and the engine's exact
// equality proves a candidate, so the ball only proposes: none is missed that it holds, and none is taken unproved.
std::optional<Rational> cosineAngle(math::ExactExprs &x, XId c, unsigned maxBits) {
  const std::uint64_t mostBits = x.context().budget().number_bits;
  std::size_t next = 0;
  long bits = 0;
  std::optional<math::RealBall> turns; // r's ball, arccos(c)/π, in [0, 1]
  const auto finer = [&] {             // the next precision's ball; false where none is left
    while (next < kCosineBits.size()) {
      bits = kCosineBits[next++];
      const std::optional<math::RealBall> cosine = x.real_ball(c, bits);
      const std::optional<math::RealBall> angle = cosine ? cosine->acos(bits) : std::nullopt;
      if (angle) {
        turns = angle->div(math::RealBall::pi(bits), bits); // π's ball holds no 0
        return turns.has_value();
      }
    }
    return false;
  };
  if (!finer()) {
    return std::nullopt;
  }
  for (unsigned k = 0; k <= maxBits; ++k) {
    for (const std::int64_t base : {1, 3}) {
      const math::Integer d = math::Integer(base) * math::power2(k);
      for (;;) {
        const auto ends =
            turns->mul_2exp(static_cast<long>(k)).mul(math::RealBall::of(Rational(base), bits), bits).ends(mostBits);
        if (!ends) {
          return std::nullopt;
        }
        math::Integer j = math::floor(ends->first); // the least integer at least the lower end
        if (Rational(j) < ends->first) {
          j += math::Integer(1);
        }
        if (ends->second < Rational(j)) {
          break; // no integer in the ball: no r of this denominator
        }
        if (Rational(j + math::Integer(1)) <= ends->second) { // two or more: read finer
          if (!finer()) {
            return std::nullopt;
          }
          continue;
        }
        if (math::Integer(0) <= j && j <= d) {
          Rational r = *Rational::fraction(j, d); // not const: returned, it is moved
          if (x.equals(c, x.cos(x.mul(x.number(r), x.pi()))) == math::Truth::yes) {
            return r;
          }
        }
        break;
      }
    }
  }
  return std::nullopt;
}

// The angle 2·arccos(√(S_lo / (S_lo + S_hi))) of a node whose halves weigh S_lo and S_hi.
XId nodeAngle(math::ExactExprs &x, XId low, XId high, unsigned maxBits) {
  const XId zero = x.number(Rational(0));
  const XId two = x.number(Rational(2));
  if (x.is_zero(high) == math::Truth::yes) {
    return zero;
  }
  if (x.is_zero(low) == math::Truth::yes) {
    return x.pi();
  }
  const Basis l = combination(x, low);
  const Basis h = combination(x, high);
  // halves in a rational proportion (the symmetric halves of a stencil's table): S_lo / S is a number, so equal halves
  // give arccos(√(1/2)) = π/4 and the angles that cancel by symmetry do cancel
  if (const std::optional<Rational> r = proportion(l, h); r.has_value() && Rational(0) < *r) {
    const std::expected<Rational, math::Error> share = math::divide(Rational(1), Rational(1) + *r);
    return x.mul(two, x.acos(x.sqrt(x.number(*share))));
  }
  // else, when S_lo + S_hi is rational, the angle's cosine (S_lo − S_hi) / (S_lo + S_hi) is a basis combination; if it
  // is the cosine of a rational multiple of π, the angle is that multiple
  Basis sum = l;
  Basis difference = l;
  for (const auto &[member, coefficient] : h) {
    sum[member] += coefficient;
    difference[member] -= coefficient;
  }
  std::erase_if(sum, [](const auto &entry) { return entry.second.is_zero(); });
  std::erase_if(difference, [](const auto &entry) { return entry.second.is_zero(); });
  if (sum.size() == 1 && sum.begin()->first.empty()) {
    Basis scaled;
    for (const auto &[member, coefficient] : difference) {
      scaled[member] = *math::divide(coefficient, sum.begin()->second);
    }
    if (const std::optional<Rational> r = cosineAngle(x, expression(x, scaled), maxBits); r.has_value()) {
      return x.mul(x.number(*r), x.pi());
    }
  }
  return x.mul(two, x.acos(x.sqrt(x.quotient(low, x.add(low, high)))));
}

} // namespace

std::expected<TableAngles, std::string> weightStateAngles(math::ExactExprs &x, unsigned w,
                                                          llvm::ArrayRef<XId> weights) {
  const std::uint64_t n = std::uint64_t{1} << w;
  if (weights.size() > n) {
    return std::unexpected(std::format("a table of {} weights on {} qubits", weights.size(), w));
  }
  const XId zero = x.number(Rational(0));
  const auto sum = [&](std::uint64_t lo, std::uint64_t hi) {
    std::vector<XId> parts;
    for (std::uint64_t j = lo; j < std::min<std::uint64_t>(hi, weights.size()); ++j) {
      parts.push_back(weights[j]);
    }
    return parts.empty() ? zero : x.add(parts);
  };
  TableAngles out;
  for (unsigned level = 0; level < w; ++level) {
    const unsigned span = w - level;
    std::vector<XId> thetas;
    for (std::uint64_t node = 0; node < (std::uint64_t{1} << level); ++node) {
      const std::uint64_t lo = node << span;
      const std::uint64_t mid = lo + (std::uint64_t{1} << (span - 1));
      thetas.push_back(nodeAngle(x, sum(lo, mid), sum(mid, lo + (std::uint64_t{1} << span)), w + 3));
    }
    out.levels.push_back(std::move(thetas));
  }
  return out;
}

std::expected<void, std::string> weightState(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, llvm::ArrayRef<XId> weights,
                                             bool inverse) {
  std::expected<TableAngles, std::string> angles =
      weightStateAngles(b.exact(), static_cast<unsigned>(reg.size()), weights);
  if (!angles.has_value()) {
    return std::unexpected(angles.error());
  }
  applyTableAngles(b, reg, *angles, inverse);
  return {};
}

} // namespace marble::circuit
