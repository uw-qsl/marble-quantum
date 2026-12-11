// The σ₁ certificate's witnesses (Certifier.h): vectors x per class, their quotients |xᴴMx|/‖x‖² ≤ σ₁
// folded over one e-node per class and memoized by (class, witness), the best of the candidates kept, and the Ritz
// bound over a few of them.

#include <algorithm>
#include <cassert>
#include <iterator>
#include <optional>

#include "Certify/Certifier.h"
#include "Certify/Ring.h"
#include "Certify/Ritz.h"
#include "Certify/Scale.h"
#include "Certify/WitnessForm.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/CompactScalar.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::certify {

using math::PolyId;
using math::Rational;
using math::XId;

namespace {

std::string turnName(const Rational &turn) {
  if (turn.is_zero()) {
    return "uniform";
  }
  if (turn == *Rational::fraction(math::Integer(1), math::Integer(2))) {
    return "alternating";
  }
  return "character at 2π·" + turn.text();
}

// A witness's name for the report: its components' profiles joined by ⊗.
std::string nameOf(const Witness &w) {
  std::string out;
  for (std::size_t k = 0; k < w.size(); ++k) {
    out += (k == 0 ? "" : " ⊗ ") + w[k].name;
  }
  return out;
}

// The profiles of one component: the uniform and the alternating vector, and the character at `turn` where there is
// one (the symbol's maximizer), each with these tapers.
std::vector<Profile> profilesOf(math::Context &ctx, Failures &failures, PolyId extent, std::size_t components,
                                const std::optional<Rational> &maximizer,
                                const std::vector<std::pair<PolyId, PolyId>> &supports) {
  const Ring ring(ctx, failures);
  const Rational half = *Rational::fraction(math::Integer(1), math::Integer(2));
  const PolyId zero = ctx.constant(Rational(0));
  const PolyId one = ctx.constant(Rational(1));
  const std::optional<PolyId> less = ring.sub(extent, one);
  if (!less) {
    return {};
  }
  // (i + 1)(E − i) = E + (E − 1)·i − i², positive on 0 ≤ i < E and zero just outside it: a taper that vanishes at the
  // ends
  const IndexPoly bump{extent, *less, ctx.constant(Rational(-1))};
  std::vector<std::pair<IndexPoly, std::string>> tapers{{{one}, ""}};
  // where the program cuts a box, the tapered vectors are the box's
  if (components == 1 && supports.empty()) {
    tapers.emplace_back(IndexPoly{zero, one}, ", tapered by i");
  }
  if (components <= Certifier::kTaperedComponents && supports.empty()) {
    tapers.emplace_back(bump, ", tapered by (i + 1)(N − i)");
  }
  if (components == 1 && supports.empty()) {
    if (const std::optional<IndexPoly> square = failures.keep(times(ctx, bump, bump))) {
      tapers.emplace_back(*square, ", tapered by ((i + 1)(N − i))²");
    }
  }
  std::vector<Profile> out;
  std::vector<Rational> turns{Rational(0), half};
  if (maximizer && !maximizer->is_zero() && !(*maximizer == half)) {
    turns.push_back(*maximizer);
  }
  for (const Rational &turn : turns) {
    for (const auto &[taper, suffix] : tapers) {
      out.push_back(Profile{.turn = turn, .taper = taper, .support = std::nullopt, .name = turnName(turn) + suffix});
    }
  }
  // on a box: the vector and the bump (i − L + 1)(U − i) of the support [L, U), alternating or uniform
  for (const auto &[low, high] : supports) {
    const std::optional<PolyId> sum = ring.add(high, low);
    const std::optional<PolyId> first = ring.sub(ctx.constant(Rational(1)), low);
    const std::optional<PolyId> c0 = first ? ring.mul(high, *first) : std::nullopt;
    const std::optional<PolyId> c1 = sum ? ring.sub(*sum, ctx.constant(Rational(1))) : std::nullopt;
    if (!c0 || !c1) {
      continue;
    }
    const IndexPoly boxed{*c0, *c1, ctx.constant(Rational(-1))};
    for (const Rational &turn : {Rational(0), half}) {
      const std::string where = " on [" + ctx.text(low) + ", " + ctx.text(high) + ")";
      out.push_back(
          Profile{.turn = turn, .taper = {one}, .support = std::pair(low, high), .name = turnName(turn) + where});
      out.push_back(Profile{.turn = turn,
                            .taper = boxed,
                            .support = std::pair(low, high),
                            .name = turnName(turn) + ", tapered (i − L + 1)(U − i)" + where});
    }
  }
  return out;
}

} // namespace

struct Certifier::WitnessSearch {
  explicit WitnessSearch(normalize::Queries &q)
      : queries(q), account(math::ScopeKind::decision, q.context().budget().decision_steps) {
    scope.emplace(queries, account);
  }
  [[nodiscard]] bool cut() const { return scope->cut(); }

  normalize::Queries &queries;
  math::MeterAllowance account; // the search's decision_steps, spent across its scopes
  std::optional<normalize::Queries::CheckScope> scope;
};

void Certifier::noteFound(const Bound &bound) {
  assert(search_ != nullptr && search_->scope && "a bound is found within the witness search");
  if (search_->cut()) {
    return; // closed and opened again, the scope would take the work its refusal ended
  }
  search_->scope.reset();
  values_.noteBound(bound, true);
  search_->scope.emplace(search_->queries, search_->account);
}

void Certifier::witnesses(saturate::ClassId c, Facts &out) {
  const std::optional<std::vector<PolyId>> extents = extentsOf(c);
  if (!extents || extents->size() > kWitnessComponents) {
    return;
  }
  const bool retrying = witnessesCut_;
  const std::size_t beforeLo = out.lo.size();
  const std::size_t beforeHi = out.hi.size();
  // A Toeplitz matrix is a compression of the Laurent operator. Its upper bound uses the certificate allowance.
  // The same reading gives the witness search a candidate plane wave.
  const std::optional<Symbol> shifts = extents->size() == 1 ? toeplitz(c, extents->front()) : std::nullopt;
  if (shifts) {
    supremum(*shifts, out);
  }
  // the witnesses' algebra, a recipe whose answer is optional: a refusal there ends the witnesses, not the class's
  // other bounds (nor, past them, the compilation), and a stop at its limits is counted (math::ScopeKind::decision)
  WitnessSearch search(selector_.queries());
  search_ = &search;
  witnessesIn(c, out, *extents, shifts);
  witnessesCut_ = search.cut();
  search_ = nullptr;
  if (retrying) {
    // A retry can complete the same witness again. Its earlier proof already has a place in the report.
    const auto discardRepeated = [](std::vector<Bound> &bounds, std::size_t before) {
      const auto added = bounds.begin() + static_cast<std::ptrdiff_t>(before);
      const auto repeated = std::ranges::remove_if(std::ranges::subrange(added, bounds.end()), [&](const Bound &b) {
        return std::any_of(bounds.begin(), added, [&](const Bound &earlier) {
          return earlier.value == b.value && earlier.from == b.from && earlier.rule == b.rule;
        });
      });
      bounds.erase(repeated.begin(), repeated.end());
    };
    discardRepeated(out.lo, beforeLo);
    discardRepeated(out.hi, beforeHi);
  }
}

bool Certifier::holdsOnlyScales(saturate::ClassId c) const {
  const saturate::EGraph &graph = selector_.graph();
  const auto nodes = graph.nodes(c);
  return !nodes.empty() &&
         std::ranges::all_of(nodes, [&](saturate::NodeId n) { return graph.node(n).kind == normalize::Kind::scale; });
}

Certifier::BelowScales Certifier::belowScales(saturate::ClassId c) {
  const saturate::EGraph &graph = selector_.graph();
  llvm::DenseSet<std::uint32_t> met{selector_.canonical(c)};
  BelowScales below{.cls = c, .modulus = std::nullopt};
  while (holdsOnlyScales(below.cls)) {
    const saturate::ENode &scale = graph.node(graph.nodes(below.cls).front());
    if (!met.insert(selector_.canonical(scale.children.front())).second) {
      break;
    }
    const XId modulus = magnitude(x_, math::factored_scalar(x_, selector_.queries().terms().at(scale.term).formula));
    below = {.cls = scale.children.front(), .modulus = below.modulus ? x_.mul_open(*below.modulus, modulus) : modulus};
  }
  return below;
}

XId Certifier::scaledBack(const BelowScales &below, XId value) {
  return below.modulus ? x_.mul_open(*below.modulus, value) : value;
}

void Certifier::witnessesIn(saturate::ClassId c, Facts &out, const std::vector<PolyId> &extents,
                            const std::optional<Symbol> &shifts) {
  // Read the forms below c's scales and multiply each bound back once.
  const BelowScales below = belowScales(c);
  math::Context &ctx = x_.context();
  std::vector<std::vector<Profile>> profiles;
  const std::optional<Rational> maximizer = shifts ? symbolTurn(*shifts) : std::nullopt;
  // the orders of the boxes' ends are asked in some comprehension's scope
  std::set<std::uint32_t> seen;
  const std::optional<saturate::NodeId> anchor = anchorOf(c, seen);
  std::optional<Ordering> order;
  if (anchor) {
    const saturate::ENode &node = selector_.graph().node(*anchor);
    order.emplace(selector_.queries(), failures_, selector_.queries().terms().at(node.term), node.scope, orders_);
  }
  if (shifts && order) { // the trace bounds, which need the order of N against their thresholds
    traceBounds(*shifts, *order, out);
  }
  const Boxes boxes = boxesOf(c);
  for (const PolyId extent : extents) {
    std::vector<std::pair<PolyId, PolyId>> supports;
    for (const PolyId high : boxes.uppers) {
      if (boxes.extents.at(high.value()) == extent) {
        // the box starts where the longest shift of the product leaves its elements inside (the nodes whose elements
        // all lie in the box)
        const auto pair = std::pair(ctx.constant(Rational(boxes.reach)), high);
        if (std::ranges::find(supports, pair) == supports.end()) {
          supports.push_back(pair);
        }
      }
    }
    profiles.push_back(profilesOf(ctx, failures_, extent, extents.size(), maximizer, supports));
    if (profiles.back().empty()) {
      return;
    }
  }
  // every combination, one profile a component: the quotient |xᴴMx|/‖x‖² of each
  std::vector<Candidate> found;
  std::vector<std::size_t> choice(profiles.size(), 0);
  std::size_t tried = 0;
  for (bool more = true; more && tried++ < kMostWitnesses;) {
    Witness w;
    for (std::size_t k = 0; k < choice.size(); ++k) {
      w.push_back(profiles[k][choice[k]]);
    }
    const std::optional<Form> f = form(below.cls, w, w);
    const std::optional<PolyId> bottom = f ? inner(ctx, failures_, extents, w, w) : std::nullopt;
    std::optional<Thresholds> supported = Thresholds{};
    for (const Profile &p : w) {
      if (p.support && supported) { // a box's ends in order (Faulhaber's sum is exact for lower ≤ upper only)
        const std::optional<PolyId> width = ring_.sub(p.support->second, p.support->first);
        const auto where = width && order ? order->atLeastZero(*width) : std::nullopt;
        supported = where ? std::optional(laterOf(std::move(*supported), *where)) : std::nullopt;
      }
    }
    // ‖x‖² > 0 (a quotient by 0 is 0 in the exact expressions, but the Rayleigh quotient has no vector without it: the
    // taper by i is the zero vector at N = 1)
    const std::optional<Thresholds> massive = bottom && order ? order->positive(*bottom) : std::nullopt;
    if (f && bottom && supported && massive) {
      Bound b{.value = x_.quotient(x_.abs(f->numerator), compilerFault(CompilerFault::witness_unnormalized)
                                                             ? x_.number(Rational(1))
                                                             : x_.size(*bottom)),
              .rule = "the Rayleigh quotient of the " + nameOf(w) + " vector",
              .from = laterOf(laterOf(f->from, *supported), *massive)};
      if (values_.at(b).has_value()) { // a value at the size
        // the class's bound, noted the moment it is found, outside the search's decision scope (noteFound)
        noteFound(Bound{.value = scaledBack(below, b.value), .rule = b.rule, .from = b.from});
        found.push_back(Candidate{.w = w, .name = nameOf(w), .bound = std::move(b)});
      }
    }
    more = false;
    for (std::size_t k = choice.size(); k-- > 0 && !more;) {
      if (++choice[k] < profiles[k].size()) {
        more = true;
      } else {
        choice[k] = 0;
      }
    }
  }
  // ranked by their values below the scales, which share one modulus (the scaled values of a deep chain all round to
  // 0 as doubles, and would rank alike); only the ones kept are scaled back
  marble::sort(found, [&](const Candidate &a, const Candidate &b) {
    return strongerAt(values_, a.bound, b.bound, Pick::greatest);
  });
  const std::size_t before = out.lo.size();
  std::ranges::move(ritzBounds(below, extents, found), std::back_inserter(out.lo));
  // the strongest at the size, and the bound the report picks (Facts.h) where it is not among them
  std::vector<Bound> bounds;
  bounds.reserve(found.size());
  for (const Candidate &f : found) {
    bounds.push_back(f.bound);
  }
  const std::optional<std::size_t> widest = pick(values_, bounds, Pick::greatest);
  for (std::size_t i = 0; i < found.size(); ++i) {
    if (i < kRitzCandidates || i == widest) {
      Bound &b = found[i].bound;
      b.value = scaledBack(below, b.value);
      out.lo.push_back(std::move(b));
    }
  }
  // a witness's bound that one the class held already dominates at the size is left out, as join leaves out a
  // member's (a verdict read off a bound's form, tight by a limit or growth, may go with it, as there): every verdict
  // reads each bound kept, so a dominated one adds work and no strength
  const auto known = out.lo.begin() + static_cast<std::ptrdiff_t>(before);
  const auto dropped = std::ranges::remove_if(std::ranges::subrange(known, out.lo.end()), [&](const Bound &b) {
    return std::any_of(out.lo.begin(), known, [&](const Bound &k) { return dominates(values_, k, b); });
  });
  out.lo.erase(dropped.begin(), out.lo.end());
}

} // namespace marble::certify
