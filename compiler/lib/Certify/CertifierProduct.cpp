// The σ₁ certificate's pushes (Certifier.h): yᴴMx as ⟨y, Mx⟩, the witness x a vector of pieces pushed through M (a
// product's factors from the last), and the readings of a class's comprehensions it needs.

#include "marble/math/PolynomialSum.h"

#include "Certify/Certifier.h"
#include "Certify/Ordering.h"

namespace marble::certify {

using math::PolyId;
using math::Rational;
using math::XId;

std::optional<Entries> Certifier::entriesFor(saturate::NodeId n, const Fixed &fixed) {
  return fixedEntries_.get(std::pair(n.value, fixed), [&] {
    const saturate::ENode &e = selector_.graph().node(n);
    normalize::Queries &queries = selector_.queries();
    return readEntries(queries, failures_, x_, queries.terms().at(e.term), e.scope, fixed);
  });
}

std::optional<saturate::NodeId> Certifier::anchorOf(saturate::ClassId root, std::set<std::uint32_t> &seen) {
  using Frame = TraversalFrame<saturate::ClassId, std::optional<saturate::NodeId>>; // at any depth of classes
  const saturate::EGraph &graph = selector_.graph();
  return Frame::run(root, [&](saturate::ClassId c) -> Frame {
    if (!seen.insert(selector_.canonical(c)).second) {
      co_return std::nullopt;
    }
    for (const saturate::NodeId n : graph.nodes(c)) {
      if (graph.node(n).kind == normalize::Kind::comp) {
        co_return n;
      }
    }
    for (const saturate::NodeId n : graph.nodes(c)) {
      for (const saturate::ClassId k : graph.node(n).children) {
        if (const std::optional<saturate::NodeId> found = co_await k) {
          co_return found;
        }
      }
    }
    co_return std::nullopt;
  });
}

namespace {

// The witness x as a vector (Vector.h): its profile on each large component, and on the small ones one piece per
// tuple of their values, x's entries there in the coefficient (a piece whose entry is 0 left out). None where an
// entry is not read (WitnessForm.h's entryAt), or where the tuples number more than kSmallExtent.
std::optional<Vector> vectorOf(math::ExactExprs &x, Failures &failures, const Witness &w,
                               const std::vector<PolyId> &extents) {
  math::Context &ctx = x.context();
  const std::vector<std::int64_t> small = smallComponents(ctx, extents);
  std::int64_t tuples = 1;
  for (const std::int64_t extent : small) {
    tuples = extent > 0 && tuples <= kSmallExtent ? tuples * extent : tuples;
  }
  if (tuples > kSmallExtent) {
    return std::nullopt;
  }
  Piece start{.coefficient = x.number(Rational(1)),
              .large = std::vector<std::optional<Support>>(extents.size()),
              .small = std::vector<std::int64_t>(extents.size(), -1)};
  for (std::size_t k = 0; k < extents.size(); ++k) {
    if (small[k] == 0) {
      const auto [lower, upper] = rangeOf(ctx, w[k], extents[k]);
      start.large[k] = Support{.turn = w[k].turn, .taper = w[k].taper, .lower = lower, .upper = upper};
    }
  }
  Vector out{.pieces = {std::move(start)}, .from = {}};
  for (std::size_t k = 0; k < extents.size(); ++k) {
    if (small[k] == 0) {
      continue;
    }
    std::vector<Piece> next;
    for (const Piece &p : out.pieces) {
      for (std::int64_t v = 0; v < small[k]; ++v) {
        const std::optional<XId> entry = entryAt(x, failures, w[k], v, Side::column);
        if (!entry) {
          return std::nullopt;
        }
        if (x.rational(*entry) == Rational(0)) {
          continue;
        }
        Piece at = p;
        at.coefficient = x.mul(p.coefficient, *entry);
        at.small[k] = v;
        next.push_back(std::move(at));
      }
    }
    out.pieces = std::move(next);
  }
  return out;
}

} // namespace

std::optional<Form> Certifier::throughPush(saturate::ClassId c, const Witness &left, const Witness &right) {
  math::Context &ctx = x_.context();
  const std::optional<std::vector<PolyId>> extents = extentsOf(c);
  std::set<std::uint32_t> seen;
  const std::optional<saturate::NodeId> anchor = anchorOf(c, seen);
  if (!extents || !anchor || left.size() != extents->size() || right.size() != extents->size()) {
    return std::nullopt;
  }
  // x pushed through c's matrix (the push's own memo keeps it for the vectors y it is paired with: Ritz pairs each
  // vector with each other)
  const std::optional<Vector> witness = vectorOf(x_, failures_, right, *extents);
  const std::optional<Vector> made = witness ? push(c, *witness) : std::nullopt;
  if (!made) {
    return std::nullopt;
  }
  const Vector &pushed = *made;
  Thresholds from = pushed.from; // with the decisions of the pairing's intervals
  // ⟨y, M·x⟩: each piece a product over the components, of Σ_i taper_y(i)·taper_piece(i) on the common support for a
  // large one, of y's entry at the piece's value, conjugated, for a small one
  const saturate::ENode &node = selector_.graph().node(*anchor);
  Ordering order(selector_.queries(), failures_, selector_.queries().terms().at(node.term), node.scope, orders_);
  std::vector<XId> terms;
  for (const Piece &p : pushed.pieces) {
    std::vector<XId> factorsOf{p.coefficient};
    bool vanishes = false; // the common support of the two profiles is empty on some component
    for (std::size_t k = 0; k < left.size() && !vanishes; ++k) {
      if (!p.large[k]) {
        const std::optional<XId> entry = entryAt(x_, failures_, left[k], p.small[k], Side::row);
        if (!entry) {
          return std::nullopt;
        }
        factorsOf.push_back(*entry);
        continue;
      }
      if (!(p.large[k]->turn == left[k].turn)) {
        return std::nullopt;
      }
      const std::optional<IndexPoly> both = failures_.keep(times(ctx, left[k].taper, p.large[k]->taper));
      const auto [lower, upper] = rangeOf(ctx, left[k], (*extents)[k]);
      const std::optional<Ordering::Interval> common =
          order.intersect({lower, p.large[k]->lower}, {upper, p.large[k]->upper}, from);
      if (!both || !common) {
        return std::nullopt;
      }
      vanishes = common->span == Span::empty;
      if (!vanishes) {
        const std::optional<PolyId> sum =
            failures_.keep(math::sum_polynomial_over_interval(ctx, *both, common->lower, common->upper));
        if (!sum) {
          return std::nullopt;
        }
        factorsOf.push_back(x_.size(*sum));
      }
    }
    if (!vanishes) {
      terms.push_back(x_.mul(factorsOf));
    }
  }
  return Form{.numerator = x_.add(terms), .from = std::move(from)};
}

} // namespace marble::certify
