// Assembly with a zero summand at a product L @ (I ⊗ … ⊗ I ⊗ k) @ R, where k is a parameter-free square block, the
// identities act on the elements, and the factors of L and R are translation maps (Assembly.h). An element's corners
// land at e + offsets, so L·(I ⊗ Z)·R = 0 wherever Z's entries sum to zero over each set of corner pairs meeting at
// one entry (an offset group); the middle may then be I ⊗ (k + Z) instead, with Z and A ≥ ‖k + Z‖ from ZeroSummand.h.
// The groups are read off the maps' forms, symbolically in the elements (SelectionAssembled.cpp), where no two
// offsets alias; at a size where they do, the groups that meet are unions of these, so they sum to zero too. Nothing
// is enumerated at a size: the work is k's, whatever N.
// Or, two-phase assembly: L @ (Φ ⊗ k) @ R, Φ a phase field over the elements (Phases.h), whose middle is
// Σ_p P_p ⊗ (E_p·k + Z), one Z for both phases (moduli {E_p}), each at the common A. Or, with free boundaries (a plain
// gather, a mask of fixed degrees of freedom among the outer maps), one Z for each class of element
// (SelectionBoundary.cpp).

#include "marble/Support/Check.h"
#include <algorithm>

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#include "Assembly.h"
#include "Selection.h"

#include "Construct/Phases.h"

namespace marble::select {
using math::Integer;
using math::Rational;
using normalize::Kind;

namespace {

bool hasAssemblyMiddle(const saturate::EGraph &graph, const saturate::ENode &product) {
  llvm::SmallVector<saturate::ClassId> pending(product.children.begin(), product.children.end());
  llvm::DenseSet<std::uint32_t> seen;
  while (!pending.empty()) {
    const auto factor = graph.find(pending.pop_back_val());
    if (!seen.insert(factor.value).second) {
      continue;
    }
    for (const auto nodeId : graph.nodes(factor)) {
      const auto &node = graph.node(nodeId);
      if (node.kind == Kind::kron) {
        return true;
      }
      if (node.kind == Kind::matmul) {
        llvm::append_range(pending, node.children);
      }
    }
  }
  return false;
}

} // namespace

mlir::LogicalResult Selector::assembly(saturate::ClassId c, const saturate::ENode &e, Frontier &out) {
  const saturate::EGraph &graph = *seeded_.graph;
  // A Kronecker factor is required for the middle. Check each class once before listing the complete product.
  if (!hasAssemblyMiddle(graph, e)) {
    return mlir::success();
  }
  normalize::Terms &terms = *seeded_.terms;
  normalize::Queries &queries = *seeded_.queries;
  math::Context &ctx = queries.context();
  // the product's factors, nested @s flattened (a class with an @ node is its factors'), each class on its path once
  std::vector<saturate::ClassId> factors;
  std::vector<std::uint32_t> path{graph.find(c).value};
  bool cyclic = false;
  using FlattenFrame = TraversalFrame<saturate::ClassId, std::monostate>; // a chain of @s at any depth
  const auto flatten = [&](saturate::ClassId k) -> FlattenFrame {
    const saturate::ClassId root = graph.find(k);
    if (std::ranges::contains(path, root.value)) {
      cyclic = true;
      co_return std::monostate{};
    }
    const auto kron = [&](saturate::NodeId n) { return graph.node(n).kind == Kind::kron; };
    if (std::ranges::any_of(graph.nodes(root),
                            kron)) { // a ⊗ class is one factor (the middle or a map), not flattened through an @
      factors.push_back(root);
      co_return std::monostate{};
    }
    for (const saturate::NodeId n : graph.nodes(root)) {
      if (graph.node(n).kind == Kind::matmul) {
        path.push_back(root.value);
        for (const saturate::ClassId child : graph.node(n).children) {
          co_await child;
        }
        path.pop_back();
        // This is the first product. Only other products are untried flattenings; comprehensions and sums
        // fail the reader's structural premise and cannot hide an alternative factor list.
        if (std::ranges::any_of(graph.nodes(root), [&](saturate::NodeId other) {
              return other != n && graph.node(other).kind == Kind::matmul;
            }))
          outcome_.include({.attempt = "assembly factors", .reason = UnfinishedReason::memberRestriction});
        co_return std::monostate{};
      }
    }
    factors.push_back(root);
    co_return std::monostate{};
  };
  for (const saturate::ClassId child : e.children) {
    (void)FlattenFrame::run(child, flatten);
  }
  if (cyclic) {
    return mlir::success();
  }
  const std::size_t r = factors.size();
  // a class's node as ⊗ parts, each a translation map in the direction asked; and that node
  using NodeMaps = std::pair<saturate::NodeId, std::vector<TranslationMap>>;
  const auto mapsOf = [&](saturate::ClassId k, bool forward) -> mlir::FailureOr<std::optional<NodeMaps>> {
    for (const saturate::NodeId n : graph.nodes(k)) {
      MARBLE_CHECK(maps, nodeMaps(queries, graph, k, n, forward));
      if (maps->has_value()) {
        if (n != graph.nodes(k).back())
          outcome_.include({.attempt = "assembly maps", .reason = UnfinishedReason::memberRestriction});
        return std::optional(NodeMaps{n, **std::move(maps)});
      }
    }
    return std::optional<NodeMaps>();
  };
  for (std::size_t p = 1; p + 1 < r; ++p) {
    // the middle: a ⊗ whose last part is k on parameter-free shapes, the others square identities
    for (const saturate::NodeId mid : graph.nodes(factors[p])) {
      const saturate::ENode &node = graph.node(mid);
      const normalize::Term &kron = terms.at(node.term);
      if (kron.kind != Kind::kron || node.children.size() < 2) {
        continue;
      }
      const normalize::Term &k = terms.at(kron.operands.back());
      std::optional<std::vector<math::PolyId>> kRows = queries.extents(k.type.getRows());
      std::optional<std::vector<math::PolyId>> kCols = queries.extents(k.type.getCols());
      if (!kRows || !kCols) {
        return mlir::failure();
      }
      std::vector<Integer> rows;
      bool fixed = k.type.getRows() == k.type.getCols(); // its block read from its class (SelectionAssembled.cpp)
      for (const math::PolyId q : *kRows) {
        const std::optional<Rational> v = ctx.constant_value(q);
        fixed = fixed && v.has_value();
        rows.push_back(v ? v->numerator() : Integer(0));
      }
      fixed = fixed && std::ranges::all_of(*kCols, [&](math::PolyId q) { return ctx.constant_value(q).has_value(); });
      std::vector<std::vector<TranslationMap>> left;
      std::vector<std::vector<TranslationMap>> right;
      std::vector<saturate::NodeId> nodes(r, mid);
      bool maps = fixed;
      for (std::size_t f = 0; f < r && maps; ++f) {
        if (f == p) {
          continue;
        }
        MARBLE_CHECK(m, mapsOf(factors[f], f < p));
        maps = m->has_value();
        if (maps) {
          nodes[f] = (*m)->first;
        }
        (f < p ? left : right).push_back(maps ? std::move((*m)->second) : std::vector<TranslationMap>{});
      }
      // the parts before k: identities, or one phase field among them over its own components, its literals
      // then numbered among the element's
      std::optional<construct::PhaseField> phase;
      std::size_t before = 0; // the element's components before the part
      for (std::size_t i = 0; i + 1 < kron.operands.size() && maps; ++i) {
        const normalize::Term &part = terms.at(kron.operands[i]);
        if (part.kind != Kind::comp || part.type.getRows() != part.type.getCols()) {
          maps = false;
          break;
        }
        const normalize::Env env = normalize::operandEnv(terms, kron, graph.env(factors[p]), i);
        MARBLE_CHECK(id, translationMap(queries, part, env, true));
        const std::size_t own = part.type.getRows().getSizes().size();
        if (id->has_value() && isIdentity(queries.formulas(), **id)) {
          before += own;
          continue;
        }
        mlir::FailureOr<std::optional<construct::PhaseField>> field =
            phase ? mlir::FailureOr<std::optional<construct::PhaseField>>(std::nullopt)
                  : construct::phaseField(match_, part, env);
        MARBLE_CHECK_OK(field);
        maps = field->has_value(); // one phase field at most
        if (maps) {
          phase = **std::move(field);
          for (construct::Literal &l : phase->box) {
            l.component += before;
          }
        }
        before += own;
      }
      if (!maps) {
        continue;
      }
      // a free boundary (a plain gather) or a mask among the outer maps: the classes' zero summands
      // (SelectionBoundary.cpp), whose groups differ at the edges; the periodic groups hold through translations only
      const auto bounded = [](const std::vector<std::vector<TranslationMap>> &side) {
        return std::ranges::any_of(side, [](const std::vector<TranslationMap> &f) {
          return std::ranges::any_of(f, [](const TranslationMap &m) { return m.bounded(); });
        });
      };
      if (bounded(left) || bounded(right)) {
        if (phase) {
          continue; // a phase field beside free boundaries: not built
        }
        const ProductSite site{.c = c,
                               .factors = factors,
                               .p = p,
                               .mid = mid,
                               .extents = rows,
                               .left = left,
                               .right = right,
                               .nodes = nodes};
        MARBLE_CHECK_OK(boundaryAssembled(site, out));
        continue;
      }
      MARBLE_CHECK_OK(assembled(c, factors, p, mid, rows, phase, left, right, out));
    }
  }
  return mlir::success();
}

} // namespace marble::select
