// Which values survive in each Walsh angle W[m] = Σ_j (−1)^popcount(j & m)·θ_j / n, exactly, with no expression per
// butterfly. Each θ_j reads as a rational combination: a multiple of π, a rational, and other values a (arccos(1/3), …)
// with their coefficients c_a(j). The multiples of π and the rationals are read as values too: over their common
// denominator where it stays short, else one for each denominator d with the numerators over d as their coefficients,
// so that no number grows past a flat sum's (a common denominator of n values may have n·log n bits). A value a
// survives in W[m] where C_a(m) = Σ_j (−1)^popcount(j &
// m)·c_a(j) is not 0. Its codes shifted by XOR to start at its least code j₀, with its coefficients over c_a(j₀), are
// its shape S, and C_a(m) = c_a(j₀)·(−1)^popcount(j₀ & m)·Ŝ(m), Ŝ the shape's own transform: the values of one shape
// survive at the same m, and one Ŝ decides them all (every value of a loader whose values all differ has the shape of
// one code; a mirror image's values, its pairs {j, n − 1 − j}; a block's values, its runs). For angles with many
// different shapes, the transform of their summed XOR autocorrelations identifies common zero frequencies exactly.
// This also lets the scan skip whole batches of shapes without testing them against the same zeros again.
// For O(n) shifted coefficients of bounded word cost, classification uses O(n^(3/2) log n) arithmetic operations.
// Batches hold at most B = 2^floor(log2(n)/2) coefficients, except oversized shapes in singleton batches. There are
// O(1 + n/B) batches, since two adjacent batches contain more than B coefficients. Dense transforms cost
// O((1 + n/B) n log n) and pair work within small batches costs O(n B). A frequency visits O(log n) nonsingleton
// batches with nonzero energy before it has too many surviving values, spending at most O(B) per visit. In the
// global energy pass a shape of s coefficients takes min(s², n log n) operations, at most s sqrt(n log n).

#include "GadgetsWalshForms.h"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <map>
#include <numeric>
#include <string_view>
#include <tuple>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/Sorting.h"
#include "marble/math/WalshTransform.h"

namespace marble::circuit {
namespace {

using math::Integer;
using math::Rational;
using math::SaturatingCount;
using math::XId;

// What a value of the θ's combinations is: another value (arccos(1/3)), or the multiples of π, or the rationals, of
// one denominator.
enum class Kind : std::uint8_t { other, pi, rational };
constexpr std::size_t kKinds = 3;

// A value: its kind, and its node (another value) or its denominator (π's or the rationals'). Example: the multiples
// of π with denominator 3 are {pi, -, 3}, their coefficients the numerators (2 for 2π/3).
struct Value {
  Kind kind = Kind::other;
  std::uint32_t node = 0;
  Integer denominator;
  friend bool operator<(const Value &a, const Value &b) {
    return std::tie(a.kind, a.node, a.denominator) < std::tie(b.kind, b.node, b.denominator);
  }
};

// Each value's codes j with its coefficient c(j) there, the codes ascending.
using Codes = std::vector<std::pair<std::uint64_t, Rational>>;
using Combinations = std::map<Value, Codes>;

// Each θ_j as a rational combination (ExactExprs::rational_combination), a value related to another (`related`) read
// as that one; then its multiple of π and its rational part by their denominators (below). The other values in the
// order of their nodes.
std::optional<Combinations> readCombinations(math::ExactExprs &x, llvm::ArrayRef<XId> thetas,
                                             const std::map<std::uint32_t, RelatedValue> &related) {
  Combinations out;
  std::array<std::vector<Rational>, 2> exactParts; // each θ_j's multiple of π, and its rational part
  std::map<std::uint32_t, Rational> others;        // θ_j's, by node
  for (std::uint64_t j = 0; j < thetas.size(); ++j) {
    const auto parts = x.rational_combination(thetas[j]);
    if (!parts || !x.context().spend_ops(SaturatingCount(parts->size()), "reading exact Walsh coefficients")) {
      return std::nullopt;
    }
    Rational pi(0);
    Rational rational(0);
    others.clear();
    for (const auto &[node, coefficient] : *parts) {
      if (coefficient.is_zero()) {
        continue;
      }
      const math::ExactExprs::Node &n = x.node(XId{node});
      if (n.op == math::XOp::pi) {
        pi += coefficient;
      } else if (n.op == math::XOp::number) {
        rational += coefficient * n.number;
      } else if (const auto r = related.find(node); r != related.end()) {
        pi += coefficient * r->second.piMultiple;
        if (r->second.root) {
          others[r->second.root->value] += coefficient * Rational(r->second.sign);
        }
      } else {
        others[node] += coefficient;
      }
    }
    for (const auto &[node, coefficient] : others) {
      if (!coefficient.is_zero()) {
        out[Value{.kind = Kind::other, .node = node, .denominator = {}}].emplace_back(j, coefficient);
      }
    }
    exactParts[0].push_back(std::move(pi));
    exactParts[1].push_back(std::move(rational));
  }
  // The multiples of π, then the rationals: over their common denominator where it stays short, one value whose exact
  // part every angle has; else one value for each denominator, an angle where more than bit_width(n) of them survive
  // keeping that part in its ball (a common denominator of 1/(i + 1)'s has n·log n bits). Short: n times it within a
  // machine word (the sums then fit 63 bits, as the exact parts always were), or at most bit_width(n) times the bits
  // of the longest denominator (no number past the size of a flat sum of bit_width(n) terms).
  const auto few = static_cast<std::uint64_t>(std::bit_width(thetas.size()));
  const Integer word(
      static_cast<std::int64_t>(std::numeric_limits<std::int64_t>::max() / std::max<std::uint64_t>(thetas.size(), 1)));
  for (const auto &[kind, coordinate] :
       {std::pair{Kind::pi, &exactParts[0]}, std::pair{Kind::rational, &exactParts[1]}}) {
    std::uint64_t longest = 0;
    for (const Rational &c : *coordinate) {
      longest = std::max(longest, c.denominator().bits());
    }
    std::optional<Integer> common = Integer(1);
    for (const Rational &c : *coordinate) {
      if (!x.context().spend_ops(math::walsh_transform_ops(1, common->bits() + longest),
                                 "reading exact Walsh coefficients")) {
        return std::nullopt;
      }
      common = math::lcm(*common, c.denominator());
      if (common->bits() > few * longest && word < *common) {
        common.reset();
        break;
      }
    }
    for (std::uint64_t j = 0; j < coordinate->size(); ++j) {
      const Rational &c = (*coordinate)[j];
      if (c.is_zero()) {
        continue;
      }
      if (common) {
        out[Value{.kind = kind, .node = 0, .denominator = *common}].emplace_back(j, c * Rational(*common));
      } else {
        out[Value{.kind = kind, .node = 0, .denominator = c.denominator()}].emplace_back(j, c.numerator());
      }
    }
  }
  return out;
}

// The values of one shape: its codes j ⊕ j₀ with their coefficients over c(j₀) times `denominator` (integers), and
// each value's j₀ and c(j₀). Example: the mirror image's pairs {j, n − 1 − j} at equal coefficients are the codes 0
// and n − 1, each 1.
struct ShapeGroup {
  struct Member {
    Value value;
    std::uint64_t leastCode;
    Rational coefficient;
  };
  std::vector<std::pair<std::uint64_t, Integer>> shiftedCodes;
  Integer denominator;
  std::uint64_t bits = 0;      // the largest shifted code's coefficient's
  std::vector<Member> members; // in the order of the values
};

std::optional<std::vector<ShapeGroup>> groupByShape(const math::ExactExprs &x, const Combinations &c) {
  using Shape = std::vector<std::pair<std::uint64_t, Rational>>;
  std::map<Shape, std::size_t> index;
  std::vector<ShapeGroup> groups;
  for (const auto &[value, codes] : c) {
    const SaturatingCount work = SaturatingCount(codes.size()) * (std::bit_width(codes.size()) + 1);
    if (!x.context().spend_ops(work, "grouping the Walsh angles' values by shape")) {
      return std::nullopt;
    }
    const auto &[first, coefficient] = codes.front(); // the codes ascend: the least first
    Shape shape;
    shape.reserve(codes.size());
    for (const auto &[j, cj] : codes) {
      if (!math::check_for_compilation_stop(x.context())) {
        return std::nullopt;
      }
      shape.emplace_back(j ^ first, *math::divide(cj, coefficient));
    }
    marble::sort(shape, {}, &std::pair<std::uint64_t, Rational>::first);
    const auto [at, added] = index.try_emplace(std::move(shape), groups.size());
    if (added) {
      ShapeGroup group;
      group.denominator = Integer(1);
      for (const auto &[s, ratio] : at->first) {
        group.denominator = math::lcm(group.denominator, ratio.denominator());
        if (!math::check_for_compilation_stop(x.context())) {
          return std::nullopt;
        }
      }
      for (const auto &[s, ratio] : at->first) {
        group.shiftedCodes.emplace_back(s, (ratio * Rational(group.denominator)).numerator());
        if (!math::check_for_compilation_stop(x.context())) {
          return std::nullopt;
        }
        group.bits = std::max(group.bits, group.shiftedCodes.back().second.bits());
      }
      groups.push_back(std::move(group));
    }
    groups[at->second].members.push_back(
        ShapeGroup::Member{.value = value, .leastCode = first, .coefficient = coefficient});
  }
  return groups;
}

// Ŝ(m)·denominator at each m of `at`: summed term by term where that is less work than one transform of all n codes,
// else by that transform; charged either way. nullopt where the meter refuses.
std::optional<std::vector<Integer>> shapeTransformAt(const math::ExactExprs &x, const ShapeGroup &group,
                                                     llvm::ArrayRef<std::uint64_t> at, std::uint64_t n) {
  constexpr std::string_view what = "finding the values that survive in each Walsh angle";
  const std::uint64_t bits = group.bits + std::bit_width(group.shiftedCodes.size()); // a sum of the coefficients'
  const SaturatingCount direct = SaturatingCount(at.size()) * group.shiftedCodes.size();
  std::vector<Integer> out(at.size());
  if (!direct.exceeds(math::walsh_transform_ops(n))) {
    // a term's one addition: half of a butterfly's two, as the transform's charge counts them (WalshTransform.h)
    if (!x.context().spend_ops(direct * math::walsh_transform_ops(1, bits).dividedBy(2), what)) {
      return std::nullopt;
    }
    for (std::size_t k = 0; k < at.size(); ++k) {
      for (const auto &[s, coefficient] : group.shiftedCodes) {
        if (!math::check_for_compilation_stop(x.context())) {
          return std::nullopt;
        }
        if (std::popcount(s & at[k]) % 2 == 0) {
          out[k] += coefficient;
        } else {
          out[k] -= coefficient;
        }
      }
    }
    return out;
  }
  if (!x.context().spend_ops(math::walsh_transform_ops(n, bits), what)) {
    return std::nullopt;
  }
  std::vector<Integer> values(n);
  for (const auto &[s, coefficient] : group.shiftedCodes) {
    if (!math::check_for_compilation_stop(x.context())) {
      return std::nullopt;
    }
    values[s] = coefficient;
  }
  if (!math::walsh_transform(values, x.context())) {
    return std::nullopt;
  }
  for (std::size_t k = 0; k < at.size(); ++k) {
    out[k] = std::move(values[at[k]]);
  }
  return out;
}

// For a shape f, Walsh(Σ_j f(j) f(j XOR d))[m] = Walsh(f)[m]². Thus the summed autocorrelations of
// a batch find every common zero with one transform. A shape with broad support is cheaper to transform
// directly. The sums of squares are exact integers, so cancellation between shapes cannot hide a survivor.
std::optional<std::vector<Integer>> shapeEnergy(const math::Context &ctx, llvm::ArrayRef<ShapeGroup> groups,
                                                std::uint64_t n) {
  constexpr std::string_view what = "finding common zero frequencies of Walsh shapes";
  std::uint64_t bits = 0;
  for (const ShapeGroup &group : groups) {
    bits = std::max(bits, group.bits + std::bit_width(group.shiftedCodes.size()));
  }
  const std::uint64_t energyBits = 2 * bits + std::bit_width(groups.size());
  const auto transform = math::walsh_transform_ops(n, energyBits);
  if (!ctx.spend_ops(transform, what)) {
    return std::nullopt;
  }
  std::vector<Integer> energy(n);
  std::vector<Integer> squares;
  for (const ShapeGroup &group : groups) {
    const auto products = SaturatingCount(group.shiftedCodes.size()) * group.shiftedCodes.size();
    if (!products.exceeds(math::walsh_transform_ops(n))) {
      if (!ctx.spend_products(products, group.bits, group.bits, what) ||
          !ctx.spend_ops(products * math::walsh_transform_ops(1, energyBits), what)) {
        return std::nullopt;
      }
      for (const auto &[j, left] : group.shiftedCodes) {
        for (const auto &[k, right] : group.shiftedCodes) {
          if (!math::check_for_compilation_stop(ctx)) {
            return std::nullopt;
          }
          energy[j ^ k] += left * right;
        }
      }
    } else {
      if (!ctx.spend_ops(transform, what) || !ctx.spend_products(SaturatingCount(n), bits, bits, what)) {
        return std::nullopt;
      }
      std::vector<Integer> values(n);
      for (const auto &[j, coefficient] : group.shiftedCodes) {
        if (!math::check_for_compilation_stop(ctx)) {
          return std::nullopt;
        }
        values[j] = coefficient;
      }
      if (!math::walsh_transform(values, ctx)) {
        return std::nullopt;
      }
      squares.resize(n);
      for (std::uint64_t m = 0; m < n; ++m) {
        squares[m] += values[m] * values[m];
        if (!math::check_for_compilation_stop(ctx)) {
          return std::nullopt;
        }
      }
    }
  }
  if (!math::walsh_transform(energy, ctx)) {
    return std::nullopt;
  }
  for (std::size_t m = 0; m < squares.size(); ++m) {
    if (!math::check_for_compilation_stop(ctx)) {
      return std::nullopt;
    }
    energy[m] += squares[m];
  }
  return energy;
}

// The W[m] of `open` in flat form where at most `few` values of each kind survive, into `out`; false where the meter
// refused.
bool knownAt(const math::ExactExprs &x, const Combinations &combinations, std::vector<std::uint64_t> open,
             std::vector<std::optional<KnownWalshAngle>> &out) {
  const std::uint64_t n = out.size();
  const auto few = static_cast<std::size_t>(std::bit_width(n));
  const std::optional<std::vector<ShapeGroup>> groups = groupByShape(x, combinations);
  if (!groups) {
    return false;
  }
  // The values of each kind surviving at each m so far, and the shapes that survive there with their
  // Ŝ(m)·denominator, while at most `few` of each kind survive; `open` lists those m.
  struct Survivor {
    std::size_t group;
    Integer transform;
  };
  std::vector<std::array<std::size_t, kKinds>> surviving(n, std::array<std::size_t, kKinds>{});
  std::vector<llvm::SmallVector<Survivor, 1>> survivors(n);
  const auto visit = [&](std::size_t g) {
    const ShapeGroup &group = (*groups)[g];
    std::optional<std::vector<Integer>> transform = shapeTransformAt(x, group, open, n);
    if (!transform) {
      return false;
    }
    std::array<std::size_t, kKinds> members{};
    for (const ShapeGroup::Member &member : group.members) {
      ++members.at(static_cast<std::size_t>(member.value.kind));
    }
    std::vector<std::uint64_t> stillOpen;
    for (std::size_t k = 0; k < open.size(); ++k) {
      const std::uint64_t m = open[k];
      if (!(*transform)[k].is_zero()) {
        bool many = false;
        for (std::size_t kind = 0; kind < kKinds; ++kind) {
          surviving[m].at(kind) += members.at(kind);
          many = many || surviving[m].at(kind) > few;
        }
        if (many) {
          survivors[m] = {};
          continue;
        }
        survivors[m].push_back(Survivor{.group = g, .transform = std::move((*transform)[k])});
      }
      stillOpen.push_back(m);
    }
    open = std::move(stillOpen);
    return true;
  };
  const auto all = llvm::ArrayRef(*groups);
  std::size_t g = 0;
  // Give the direct scan one transform's worth of work. Typical tables close their dense frequencies
  // immediately. If many frequencies are still open, find the exact zeros of all remaining shapes at once.
  const auto transformWork = math::walsh_transform_ops(n);
  const auto visitDirectly = [&] {
    SaturatingCount work(0);
    while (g < all.size() && !open.empty()) {
      work = work + lesser(SaturatingCount(open.size()) * all[g].shiftedCodes.size(), transformWork);
      if (work.exceeds(transformWork)) {
        break;
      }
      if (!visit(g++)) {
        return false;
      }
    }
    return true;
  };
  if (!visitDirectly()) {
    return false;
  }
  std::vector<std::uint64_t> complete;
  const auto excludeZeros = [&](llvm::ArrayRef<ShapeGroup> batch, std::vector<std::uint64_t> &zeros) {
    if (std::ranges::any_of(batch, [](const ShapeGroup &shape) { return shape.shiftedCodes.size() == 1; })) {
      return true; // A one-code shape cannot vanish at any frequency.
    }
    const auto energy = shapeEnergy(x.context(), batch, n);
    if (!energy) {
      return false;
    }
    llvm::erase_if(open, [&](std::uint64_t m) {
      if (!(*energy)[m].is_zero()) {
        return false;
      }
      zeros.push_back(m);
      return true;
    });
    return true;
  };
  if (g < all.size() && !open.empty() && (!excludeZeros(all.drop_front(g), complete) || !visitDirectly())) {
    return false;
  }
  // Batch the remaining coefficient lists by √n entries, balancing a dense transform per batch
  // against a scan inside the batch. A large shape forms a batch by itself. Per frequency, each
  // visited batch contributes a survivor or closes that frequency, so it visits O(log n) batches.
  const std::size_t batchSize = std::size_t{1} << static_cast<unsigned>((std::bit_width(n) - 1) / 2);
  while (g < all.size() && !open.empty()) {
    std::size_t end = g + 1;
    std::size_t entries = all[g].shiftedCodes.size();
    while (end < all.size() && entries + all[end].shiftedCodes.size() <= batchSize) {
      entries += all[end++].shiftedCodes.size();
    }
    std::vector<std::uint64_t> zeros;
    if (end > g + 1 && !excludeZeros(all.slice(g, end - g), zeros)) {
      return false;
    }
    for (; g < end && !open.empty(); ++g) {
      if (!visit(g)) {
        return false;
      }
    }
    g = end;
    llvm::append_range(open, zeros);
  }
  llvm::append_range(complete, open);
  for (const std::uint64_t m : complete) {
    KnownWalshAngle known{.pi = Rational(0), .rational = Rational(0), .terms = {}};
    for (const Survivor &s : survivors[m]) {
      const ShapeGroup &group = (*groups)[s.group];
      const Rational transform =
          *Rational::fraction(s.transform, group.denominator * Integer(static_cast<std::int64_t>(n)));
      for (const ShapeGroup::Member &member : group.members) {
        const Rational weight = std::popcount(member.leastCode & m) % 2 == 0 ? member.coefficient * transform
                                                                             : -(member.coefficient * transform);
        if (member.value.kind == Kind::other) {
          known.terms.emplace_back(XId{member.value.node}, weight);
        } else {
          (member.value.kind == Kind::pi ? known.pi : known.rational) +=
              *math::divide(weight, Rational(member.value.denominator));
        }
      }
    }
    marble::sort(known.terms, {}, [](const std::pair<XId, Rational> &term) { return term.first; });
    out[m] = std::move(known);
  }
  return true;
}

} // namespace

std::optional<WalshAngleForms> walshAnglesKnownByForm(math::ExactExprs &x, llvm::ArrayRef<XId> thetas) {
  WalshAngleForms out{.known = std::vector<std::optional<KnownWalshAngle>>(thetas.size()), .others = {}};
  const std::optional<Combinations> combinations = readCombinations(x, thetas, {});
  std::vector<std::uint64_t> all(thetas.size());
  std::ranges::iota(all, std::uint64_t{0});
  if (!combinations || !knownAt(x, *combinations, std::move(all), out.known)) {
    return std::nullopt;
  }
  for (const auto &[value, codes] : *combinations) {
    if (value.kind == Kind::other) {
      out.others.push_back(XId{value.node});
    }
  }
  return out;
}

std::optional<std::vector<std::optional<KnownWalshAngle>>>
walshAnglesKnownAfterRelating(math::ExactExprs &x, llvm::ArrayRef<XId> thetas, llvm::ArrayRef<XId> others,
                              llvm::ArrayRef<std::uint64_t> at, std::uint64_t credit) {
  std::vector<std::optional<KnownWalshAngle>> out(thetas.size());
  const std::optional<std::map<std::uint32_t, RelatedValue>> related = relatedValues(x, others, credit);
  if (!related) {
    return std::nullopt;
  }
  if (related->empty()) {
    return out;
  }
  const std::optional<Combinations> merged = readCombinations(x, thetas, *related);
  if (!merged || !knownAt(x, *merged, std::vector<std::uint64_t>(at.begin(), at.end()), out)) {
    return std::nullopt;
  }
  return out;
}

} // namespace marble::circuit
