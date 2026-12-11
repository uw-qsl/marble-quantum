// A class's candidates from one of its e-nodes (Selection.h's nodeCandidates): a comprehension's leaves, a scale's,
// a family's, and the binary combinators' products of the children's frontiers, an n-ary sum's as a balanced tree whose
// partial sums the class's complete candidates bound and the class budget thins (Budget::candidates_per_class).

#include "Selection.h"
#include "marble/Support/Check.h"
#include "marble/math/TraversalFrame.h"

namespace marble::select {
namespace {

// The children frontiers' combinations, pruned as they are made: monotone costs make a dominated partial combination
// dominated in every completion.
template <class Make>
mlir::LogicalResult product(const std::vector<RealizationRef> &left, const std::vector<RealizationRef> &right,
                            Frontier &out, Make make,
                            llvm::function_ref<mlir::LogicalResult(Frontier &, RealizationRef)> keep) {
  for (const RealizationRef &a : left) {
    for (const RealizationRef &b : right) {
      const std::optional<RealizationRef> p = make(a, b);
      if (!p || mlir::failed(keep(out, *p))) {
        return mlir::failure();
      }
    }
  }
  return mlir::success();
}

} // namespace

mlir::LogicalResult Selector::nodeCandidates(saturate::ClassId c, saturate::NodeId n, Frontier &out) {
  const saturate::EGraph &graph = *seeded_.graph;
  const auto keepIn = [&](Frontier &set, RealizationRef p) { return keep(set, std::move(p)); };
  const saturate::ENode &e = graph.node(n);
  const normalize::Term &term = seeded_.terms->at(e.term);
  const bool sum = e.kind == normalize::Kind::add;
  if (sum && !isPrivatePart(c)) {
    MARBLE_CHECK_OK(priceParts(e, out)); // the private parts below it, for the joins that follow
  }
  std::vector<const std::vector<RealizationRef> *> kids;
  for (const saturate::ClassId k : e.children) {
    if (graph.find(k) == graph.find(c)) {
      outcome_.include(NotFinished{.attempt = "candidate enumeration",
                                   .reason = UnfinishedReason::cycle}); // a node that reads its own class: its
                                                                        // derivations are cyclic, not taken
      kids.clear();
      break;
    }
    kids.push_back(&joined(k)); // a private part's set as its sum prices it; any other class's frontier
  }
  if (kids.size() != e.children.size()) {
    return mlir::success();
  }
  switch (e.kind) {
  case normalize::Kind::comp:
    if (mlir::failed(leaves(c, e.term, out)) || mlir::failed(optional([&] { return anchoredFamily(c, e, out); }))) {
      return mlir::failure();
    }
    break;
  case normalize::Kind::scale:
    MARBLE_CHECK_OK(scaled(c, term, *kids[0], out));
    break;
  case normalize::Kind::sum:
  case normalize::Kind::dsum:
    for (const RealizationRef &body : *kids[0]) {
      const std::optional<RealizationRef> p =
          family(combine_, c, term.type, e.kind == normalize::Kind::sum, term.var, term.shape, body);
      if (!p || mlir::failed(keep(out, *p))) {
        return mlir::failure();
      }
    }
    if (mlir::failed(weighted(c, e, term, out)) ||
        (e.kind == normalize::Kind::sum && mlir::failed(optional([&] { return anchoredFamily(c, e, out); })))) {
      return mlir::failure();
    }
    break;
  case normalize::Kind::matmul:
  case normalize::Kind::kron:
  case normalize::Kind::add: {
    // Left to right for @ and ⊗; for +, a balanced tree of binary sums, each partial result pruned.
    mlir::MLIRContext *ctx = term.type.getContext();
    // A ⊗'s type: its parts' side by side. Made once for the pairs of two partial results whose members are alike in
    // type (making it reads every axis of the prefix), and for a pair that is not alike, its own.
    struct KronShape {
      MatrixType left;
      MatrixType right;
      MatrixType joined;
    };
    const auto kronShape = [&](const Realization &a, const Realization &b) {
      return KronShape{.left = a.type,
                       .right = b.type,
                       .joined = MatrixType::get(ctx, concat(a.type.getRows(), b.type.getRows()),
                                                 concat(a.type.getCols(), b.type.getCols()))};
    };
    const auto join = [&](const RealizationRef &a, const RealizationRef &b,
                          const std::optional<KronShape> &alikeShape) -> mlir::FailureOr<RealizationRef> {
      if (e.kind == normalize::Kind::matmul) {
        return matmul(combine_, c, MatrixType::get(ctx, a->type.getRows(), b->type.getCols()), a, b);
      }
      if (e.kind == normalize::Kind::kron) {
        const bool alike = alikeShape && a->type == alikeShape->left && b->type == alikeShape->right;
        return kron(combine_, c, alike ? alikeShape->joined : kronShape(*a, *b).joined, {a, b});
      }
      return lcu(combine_, c, a->type, a, b);
    };
    // the class's complete candidates so far (compression, dense, another e-node's) bound a sum's partial sums where a
    // part has several members, since only then can its products multiply them (a sum of one-member parts has one
    // sum; a sum of two parts has no partial sum but its parts)
    const bool bounded = combine_.boundSums && e.kind == normalize::Kind::add && kids.size() > 2 && !out.empty() &&
                         std::ranges::any_of(kids, [](const std::vector<RealizationRef> *k) { return k->size() > 1; });
    std::optional<std::optional<SumBounds>> bounds; // read once, at the first partial set
    const auto boundsOf = [&]() -> mlir::FailureOr<const SumBounds *> {
      if (!bounds) {
        MARBLE_CHECK(b, sumBounds(kids, term.type.getRows() == term.type.getCols()));
        bounds = *std::move(b);
      }
      return bounds->has_value() ? &**bounds : nullptr;
    };
    // The partial result of the operands [lo, hi), `depth` levels below the whole: a product's left operands are one
    // level deeper per factor, so the tree is walked on the shared frames.
    struct OperandRange {
      std::size_t lo;
      std::size_t hi;
      unsigned depth;
    };
    using RangeFrame = TraversalFrame<OperandRange, mlir::FailureOr<std::vector<RealizationRef>>>;
    const auto range = [&](OperandRange operands) -> RangeFrame {
      const auto [lo, hi, depth] = operands;
      // a partial result below the whole: its members a complete candidate dominates every completion of left out
      const auto narrow = [&](std::vector<RealizationRef> &set) -> mlir::LogicalResult {
        if (!bounded || hi - lo == kids.size()) {
          return mlir::success();
        }
        MARBLE_CHECK(b, boundsOf());
        if (*b == nullptr) {
          return mlir::success();
        }
        std::vector<RealizationRef> kept;
        for (RealizationRef &p : set) {
          MARBLE_CHECK(pruned, boundedOut(p, lo, hi, depth, **b, out.members()));
          if (!*pruned) {
            kept.push_back(std::move(p));
          }
        }
        set = std::move(kept);
        return mlir::success();
      };
      std::vector<RealizationRef> set;
      if (hi - lo == 1) {
        set = *kids[lo];
        MARBLE_CO_CHECK_OK(narrow(set));
        co_return set;
      }
      JoinSet made;
      const std::size_t mid = e.kind == normalize::Kind::add ? lo + (hi - lo) / 2 : hi - 1;
      std::optional<std::vector<RealizationRef>> left = co_await OperandRange{.lo = lo, .hi = mid, .depth = depth + 1};
      std::optional<std::vector<RealizationRef>> right = co_await OperandRange{.lo = mid, .hi = hi, .depth = depth + 1};
      if (!left || !right) {
        co_return mlir::failure();
      }
      joinPairs_ = joinPairs_ + (math::SaturatingCount(left->size()) * right->size());
      const std::optional<KronShape> alikeShape = e.kind == normalize::Kind::kron && !left->empty() && !right->empty()
                                                      ? std::optional(kronShape(*left->front(), *right->front()))
                                                      : std::nullopt;
      const auto joined = [&](const RealizationRef &a, const RealizationRef &b) { return join(a, b, alikeShape); };
      if (mlir::failed(product(*left, *right, made, joined, keepIn))) {
        co_return mlir::failure();
      }
      co_return handOn(std::move(made), c, narrow);
    };
    std::optional<std::vector<RealizationRef>> all =
        RangeFrame::run(OperandRange{.lo = 0, .hi = kids.size(), .depth = 0}, range);
    if (!all ||
        (e.kind == normalize::Kind::add && (mlir::failed(optional([&] { return fused(c, e, out); })) ||
                                            mlir::failed(optional([&] { return blocks(c, e, out); })) ||
                                            mlir::failed(optional([&] { return exclusive(c, e, out); })) ||
                                            mlir::failed(optional([&] { return symbol(c, e, out); })) ||
                                            mlir::failed(optional([&] { return anchoredFamily(c, e, out); })))) ||
        (e.kind == normalize::Kind::matmul && (mlir::failed(optional([&] { return assembly(c, e, out); })) ||
                                               mlir::failed(optional([&] { return fused(c, e, out); }))))) {
      return mlir::failure();
    }
    for (RealizationRef &p : *all) {
      MARBLE_CHECK_OK(keep(out, std::move(p)));
    }
    break;
  }
  }
  return mlir::success();
}

} // namespace marble::select
