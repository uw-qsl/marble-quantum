// The tight frame of free boundaries (Selection.h's tightFrame; Construct/Gather.h's tightGather). Every outer factor
// whose maps hold a plain gather takes the tight gather of its comprehension in that part, and its other parts take
// their classes' least-α and least-cost members, under one ⊗ each. A frame is all tight or none, since a tight gather
// on one side and a padded one, or none, on the other is no factorization of the product. Every tight gather's
// corners have the same bits, and the layout's corner offsets agree on the rows' paths and the columns'.

#include "marble/Support/Check.h"
#include <algorithm>
#include <limits>
#include <map>

#include "Assembly.h"
#include "Selection.h"

#include "Construct/ConstructionAdapter.h"
#include "Construct/TightGatherCircuit.h"
#include "Construct/TightGatherConstruction.h"

namespace marble::construct {
namespace {

mlir::FailureOr<std::optional<TightGather>> tightGather(MatchContext &match, const normalize::Term &entry,
                                                        const normalize::Env &env) {
  MARBLE_CHECK(leaf, declaration::selectedLeaf<marble::declaration::TightGather>(match, entry, env, {}));
  if (!*leaf)
    return std::optional<TightGather>();
  // the corners and the orientation the leaf was read with, read again from the match: the leaf's circuit is a step
  // list, which keeps no plan of the family's
  MARBLE_CHECK(offsets, readIndependentOffsets(match, entry, env));
  const auto corners = *offsets ? marble::declaration::corner_coordinates(**offsets) : std::nullopt;
  if (!corners)
    return match.reportInternalError("reading tight gather parts", "A tight gather needs its normalized corner layout");
  return std::optional(TightGather{.leaf = std::move(**leaf), .bits = *corners, .mirror = (*offsets)->data.mirror});
}

} // namespace
} // namespace marble::construct

namespace marble::select {

mlir::FailureOr<std::optional<Selector::TightFrame>> Selector::tightFrame(const ProductSite &site) {
  const saturate::EGraph &graph = *seeded_.graph;
  normalize::Terms &terms = *seeded_.terms;
  TightFrame out;
  bool before = false; // a tight factor on each side of p
  bool after = false;
  // a node of factor f's class as its tight form: its parts paired one to one with `maps` (read from that node), the
  // tight gather where a part's map is a plain gather, else the part's class's least-α and least-cost members, each
  // choice under one ⊗; none where a gather is not tight, its corners differ from the frame's, or a part has no member
  const auto tightOf = [&](std::size_t f, saturate::NodeId n,
                           const std::vector<TranslationMap> &maps) -> mlir::FailureOr<std::vector<RealizationRef>> {
    const saturate::ClassId k = site.factors[f];
    const saturate::ENode &node = graph.node(n);
    const normalize::Term &t = terms.at(node.term);
    const bool isKron = t.kind == normalize::Kind::kron;
    const std::vector<normalize::TermId> parts = nodeParts(terms, node);
    if (parts.size() != maps.size() || (isKron && node.children.size() != parts.size())) {
      return std::vector<RealizationRef>{};
    }
    std::vector<std::vector<RealizationRef>> choices;
    std::optional<std::vector<std::size_t>> bits;
    for (std::size_t i = 0; i < parts.size(); ++i) {
      const normalize::Term &part = terms.at(parts[i]);
      const saturate::ClassId own = isKron ? node.children[i] : k;
      if (!std::ranges::contains(maps[i].plain, true)) {
        std::vector<RealizationRef> picked;
        for (const bool cost : {false, true}) {
          MARBLE_CHECK(one, best(frontier(own), cost));
          if (*one != nullptr && !std::ranges::contains(picked, *one)) {
            picked.push_back(*one);
          }
        }
        if (picked.empty()) {
          return std::vector<RealizationRef>{};
        }
        if (picked.size() < frontier(own).size())
          outcome_.include({.attempt = "tight frame", .reason = UnfinishedReason::memberRestriction});
        choices.push_back(std::move(picked));
        continue;
      }
      const normalize::Env env = isKron ? normalize::operandEnv(terms, t, graph.env(k), i) : graph.env(k);
      MARBLE_CHECK(g, construct::tightGather(match_, part, env));
      const std::vector<std::size_t> &frame = bits ? *bits : out.bits;
      if (!g->has_value() || (!frame.empty() && (*g)->bits != frame) || (*g)->mirror != (f > site.p)) {
        return std::vector<RealizationRef>{}; // not a box's, other corners, or the other side's direction
      }
      bits = (*g)->bits;
      choices.push_back({leaf(combine_, own, parts[i], part.type, std::move((*g)->leaf))});
    }
    if (!bits) {
      return std::vector<RealizationRef>{}; // no part's gather is tight here: the factor is no D^−½·G
    }
    std::vector<std::vector<RealizationRef>> combos{{}};
    for (const std::vector<RealizationRef> &choice : choices) {
      std::vector<std::vector<RealizationRef>> next;
      for (const std::vector<RealizationRef> &prefix : combos) {
        for (const RealizationRef &r : choice) {
          next.push_back(prefix);
          next.back().push_back(r);
        }
      }
      combos = std::move(next);
    }
    std::vector<RealizationRef> built;
    for (std::vector<RealizationRef> &combo : combos) {
      if (combo.size() == 1) {
        built.push_back(std::move(combo.front()));
        continue;
      }
      MARBLE_CHECK(r, select::kron(combine_, k, t.type, combo));
      built.push_back(*std::move(r));
    }
    out.bits = *std::move(bits);
    return built;
  };
  for (std::size_t f = 0; f < site.factors.size(); ++f) {
    if (f == site.p) {
      continue;
    }
    const std::vector<TranslationMap> &maps = f < site.p ? site.left[f] : site.right[f - site.p - 1];
    if (std::ranges::none_of(maps, [](const TranslationMap &m) { return std::ranges::contains(m.plain, true); })) {
      continue; // no gather (a mask, an identity): its frontier
    }
    // the site's node first, then the class's others, each with its own maps (one whole comp the site read may hold
    // a gather beside a copied component, which the class's ⊗ node has as two parts)
    mlir::FailureOr<std::vector<RealizationRef>> built = tightOf(f, site.nodes[f], maps);
    for (const saturate::NodeId n : graph.nodes(site.factors[f])) {
      if (mlir::failed(built) || !built->empty()) {
        if (mlir::succeeded(built) && (n != site.nodes[f] || graph.nodes(site.factors[f]).size() > 1))
          outcome_.include({.attempt = "tight frame", .reason = UnfinishedReason::memberRestriction});
        break;
      }
      if (n == site.nodes[f]) {
        continue;
      }
      mlir::FailureOr<std::optional<std::vector<TranslationMap>>> own =
          nodeMaps(*seeded_.queries, graph, site.factors[f], n, f < site.p);
      MARBLE_CHECK_OK(own);
      if (own->has_value()) {
        built = tightOf(f, n, **own);
      }
    }
    MARBLE_CHECK_OK(built);
    if (built->empty()) {
      return std::optional<TightFrame>(); // a factor with a gather and no tight one: the frame stays padded
    }
    (f < site.p ? before : after) = true;
    out.factors.emplace(f, *std::move(built));
  }
  if (!before || !after) {
    return std::optional<TightFrame>();
  }
  return std::optional(std::move(out));
}

std::optional<TightLayout> tightLayout(const AssemblyPattern &pattern, std::span<const std::size_t> free,
                                       const std::vector<std::vector<bool>> &sides, std::span<const std::size_t> bits,
                                       SearchOutcome &outcome) {
  const std::size_t n = pattern.corners.size();
  const std::size_t dims = free.size();
  if (n == 0 ||
      !outcome.permits(dims < std::numeric_limits<std::size_t>::digits, "tight layout",
                       UnfinishedReason::numberLimit) ||
      bits.size() != (std::size_t{1} << dims) || pattern.rows.size() != n || pattern.cols.size() != n) {
    return std::nullopt;
  }
  // each corner's offsets on the free components, in their order (the forms that carry them), the same on the rows'
  // path and the columns' (the weights are both sides': D^−½ on each)
  const auto offsetsOf = [&](const FormPath &q) -> std::optional<std::vector<math::Integer>> {
    std::vector<std::size_t> carried;
    std::vector<math::Integer> at;
    for (const Affine &form : q.end) {
      const std::optional<std::optional<std::size_t>> one = carriedComponent(form);
      if (one && *one) {
        carried.push_back(**one);
        at.push_back(form.offset);
      }
    }
    return std::ranges::equal(carried, free) ? std::optional(std::move(at)) : std::nullopt;
  };
  std::vector<std::vector<math::Integer>> offsets(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::optional<std::vector<math::Integer>> row = offsetsOf(pattern.rows[i]);
    if (!row || row != offsetsOf(pattern.cols[i])) {
      return std::nullopt;
    }
    offsets[i] = *std::move(row);
  }
  // the local component that holds z: corners agree exactly where it does, and its value's bits are the offsets
  const std::size_t width = pattern.corners.front().size();
  std::optional<std::size_t> zAt;
  std::vector<std::uint64_t> zs; // each corner's value at the column, an index of `bits`
  for (std::size_t q = 0; q < width && !zAt; ++q) {
    bool holds = true;
    zs.clear();
    for (std::size_t i = 0; i < n && holds; ++i) {
      const std::optional<std::uint64_t> z =
          pattern.corners[i][q].as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
      if (!z || *z >= bits.size()) {
        holds = false;
        break;
      }
      zs.push_back(*z);
      for (std::size_t dim = 0; dim < dims; ++dim) {
        holds = holds && offsets[i][dim] == math::Integer(static_cast<std::int64_t>((bits[*z] >> dim) & 1U));
      }
    }
    zAt = holds ? std::optional(q) : std::nullopt;
  }
  if (!zAt) {
    return std::nullopt;
  }
  std::map<std::vector<math::Integer>, std::size_t> index;
  for (std::size_t i = 0; i < n; ++i) {
    index.emplace(pattern.corners[i], i);
  }
  TightLayout out;
  for (std::size_t i = 0; i < n; ++i) {
    std::vector<math::Integer> moved = pattern.corners[i];
    moved[*zAt] = math::Integer(static_cast<std::int64_t>(bits[zs[i]]));
    const auto at = index.find(moved);
    if (at == index.end()) {
      return std::nullopt;
    }
    out.relabel.push_back(at->second);
  }
  for (const std::vector<bool> &s : sides) {
    std::vector<math::Rational> w;
    for (std::size_t i = 0; i < n; ++i) {
      std::int64_t elements = 1;
      for (std::size_t dim = 0; dim < dims; ++dim) {
        const bool high = offsets[i][dim] == math::Integer(1);
        elements *= (high ? s[2 * dim + 1] : s[2 * dim]) ? 1 : 2; // the side its node sits on, touched: 1 element
      }
      w.emplace_back(elements);
    }
    out.weights.push_back(std::move(w));
  }
  return out;
}

} // namespace marble::select
