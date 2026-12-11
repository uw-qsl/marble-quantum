// Witness vectors pushed through a class's matrices (Certifier.h; Vector.h), so the σ₁ certificate can take yᴴMx as
// ⟨y, Mx⟩ where no member folds in closed form. A comprehension is pushed with its small components enumerated and
// each large one carried as a profile, never row by row.

#include "marble/math/PolynomialSum.h"

#include <set>

#include "Certify/Certifier.h"
#include "Certify/Ordering.h"
#include "Certify/Phase.h"
#include "Certify/Ring.h"
#include "Certify/Thresholds.h"

namespace marble::certify {

using math::PolyId;
using math::Rational;
using math::XId;

namespace {

bool isOne(const math::Context &ctx, const IndexPoly &taper) {
  return taper.size() == 1 && ctx.constant_value(taper.front()) == Rational(1);
}

// A push's own work, which no arithmetic charges (every loop costs something), in table look-ups
// (kLookupOps: a node read, a component of a tuple of values tried, a piece of a vector's key written); false where
// the meter refuses it, which ends the push.
bool charged(const math::Context &ctx, std::uint64_t lookups) {
  return ctx.spend_ops(math::SaturatingCount(lookups) * kLookupOps, "pushing a witness through a matrix").has_value();
}

} // namespace

std::optional<Through> Certifier::throughPairing(const Pairing &g, const Support &f, PolyId rowExtent, PolyId colExtent,
                                                 Ordering &order, Thresholds &from) {
  math::Context &ctx = x_.context();
  const std::uint64_t degree = std::uint64_t{g.rowPower} + g.colPower;
  if (g.paired && degree + f.taper.size() > ctx.budget().closed_sum_degree) {
    return std::nullopt; // the profile after the push would be too large to sum
  }
  const std::optional<IndexPoly> rowPower = monomial(ctx, g.rowPower);
  const std::optional<IndexPoly> colPower = monomial(ctx, g.colPower);
  if (!rowPower || !colPower) {
    return std::nullopt;
  }
  const auto minus = [&](PolyId p, const math::Integer &d) { return ring_.sub(p, ctx.constant(Rational(d))); };
  const auto vanishing = [&] { return Through{.support = std::nullopt, .factor = x_.number(Rational(0))}; };
  if (!g.paired) { // a rank-one factor: the columns summed (a geometric sum unless the character is uniform), the rows
                   // a power
    if (!f.turn.is_zero()) {
      return std::nullopt;
    }
    const std::optional<Ordering::Interval> columns =
        order.intersect({f.lower, g.colLower}, {f.upper, g.colUpper}, from);
    if (!columns) {
      return std::nullopt;
    }
    if (columns->span == Span::empty) {
      return vanishing(); // no column of the profile is in the separation's range
    }
    const std::optional<IndexPoly> weighted = failures_.keep(times(ctx, f.taper, *colPower));
    const std::optional<PolyId> sum =
        weighted ? failures_.keep(math::sum_polynomial_over_interval(ctx, *weighted, columns->lower, columns->upper))
                 : std::nullopt;
    if (!sum) {
      return std::nullopt;
    }
    return Through{.support = Support{.turn = Rational(0), .taper = *rowPower, .lower = g.lower, .upper = g.upper},
                   .factor = x_.size(*sum)};
  }
  const math::Integer &d = g.offset; // column = row + d (modulo the extent where periodic)
  const std::optional<IndexPoly> moved = failures_.keep(shifted(ctx, f.taper, d));
  const std::optional<IndexPoly> column = failures_.keep(shifted(ctx, *colPower, d));
  const std::optional<IndexPoly> weights = column ? failures_.keep(times(ctx, *rowPower, *column)) : std::nullopt;
  const std::optional<IndexPoly> taper = moved && weights ? failures_.keep(times(ctx, *moved, *weights)) : std::nullopt;
  const std::optional<PolyId> low = minus(f.lower, d);
  const std::optional<PolyId> high = minus(f.upper, d);
  if (!taper || !low || !high) {
    return std::nullopt;
  }
  if (g.periodic) {
    // no wrap: the rows col − d inside [0, M); else the whole circle with the character periodic on M
    const std::optional<PolyId> overrun = ring_.sub(rowExtent, *high);
    const auto fitsLow = order.atLeastZero(*low);
    const auto fitsHigh = overrun ? order.atLeastZero(*overrun) : std::nullopt;
    if (!fitsLow || !fitsHigh) {
      const bool circle = ctx.constant_value(f.lower) == Rational(0) && f.upper == colExtent && isOne(ctx, f.taper) &&
                          isOne(ctx, *taper);
      const math::Integer denominator = f.turn.denominator();
      const std::uint64_t twos = math::trailing_zeros(denominator);
      if (!circle || !(denominator == math::power2(twos))) {
        return std::nullopt;
      }
      const auto periodic = divisibleFrom(ctx, colExtent, static_cast<std::uint32_t>(twos));
      if (!periodic) {
        return std::nullopt;
      }
      from = laterOf(std::move(from), *periodic);
      return Through{.support = Support{.turn = f.turn, .taper = f.taper, .lower = g.lower, .upper = g.upper},
                     .factor = phase(x_, f.turn, d)};
    }
    from = laterOf(laterOf(std::move(from), *fitsLow), *fitsHigh);
  }
  const std::optional<Ordering::Interval> rows = order.intersect({*low, g.lower}, {*high, g.upper}, from);
  if (!rows) {
    return std::nullopt;
  }
  if (rows->span == Span::empty) {
    return vanishing(); // the profile's rows, moved, meet none of the pairing's
  }
  return Through{.support = Support{.turn = f.turn, .taper = *taper, .lower = rows->lower, .upper = rows->upper},
                 .factor = phase(x_, f.turn, d)};
}

std::optional<Vector> Certifier::pushComp(saturate::NodeId n, const Vector &v) {
  const saturate::ENode &e = selector_.graph().node(n);
  normalize::Queries &queries = selector_.queries();
  const normalize::Term &term = queries.terms().at(e.term);
  const std::optional<std::vector<PolyId>> rows = queries.extents(term.type.getRows());
  const std::optional<std::vector<PolyId>> cols = queries.extents(term.type.getCols());
  if (!rows || !cols) {
    return std::nullopt;
  }
  const math::Context &ctx = x_.context();
  const std::vector<std::int64_t> smallRows = smallComponents(ctx, *rows);
  const std::vector<std::int64_t> smallCols = smallComponents(ctx, *cols);
  // with the small components given values, each large column must be paired with a large row or separated from its
  // own (EntryTerms.h): where they number differently no tuple of values reads, which the shapes say before any is
  // tried (an index map from a register to k of its bits, k small rows and one large column, would try 2^k). The
  // zero vector has no piece to read for: it is pushed to the zero vector whatever the shapes.
  if (!v.pieces.empty() && std::ranges::count(smallRows, 0) != std::ranges::count(smallCols, 0)) {
    return std::nullopt;
  }
  Ordering order(queries, failures_, term, e.scope, orders_);
  Vector out;
  out.from = v.from;
  for (const Piece &piece : v.pieces) {
    if (piece.large.size() != cols->size()) {
      return std::nullopt;
    }
    Fixed fixed;
    for (std::size_t b = 0; b < cols->size(); ++b) {
      if ((smallCols[b] > 0) == piece.large[b].has_value()) {
        return std::nullopt; // a small component holds one value, a large one a profile
      }
      if (smallCols[b] > 0) {
        fixed[{false, b}] = piece.small[b];
      }
    }
    // every assignment of the small row components, each a piece of the vector out and each charged: the meter, not a
    // cap on their number, ends a push of too many (one declined past 16 tuples lost σ₁ where the push reaches it). A
    // tuple's work grows with the components it gives values (the values copied and the table keyed by them, a look-up
    // each) and with the entry terms it reads (each a piece written, a component and a pairing read each)
    std::vector<std::int64_t> values(rows->size(), 0);
    for (bool more = true; more;) {
      Fixed here = fixed;
      for (std::size_t a = 0; a < rows->size(); ++a) {
        if (smallRows[a] > 0) {
          here[{true, a}] = values[a];
        }
      }
      if (!charged(ctx, 1 + here.size())) {
        return std::nullopt;
      }
      const std::optional<Entries> entries = entriesFor(n, here);
      if (!entries) {
        return std::nullopt;
      }
      out.from = laterOf(std::move(out.from), entries->from);
      for (const EntryTerm &t : entries->terms) {
        if (!charged(ctx, 1 + rows->size() + t.pairings.size())) {
          return std::nullopt;
        }
        Piece next{.coefficient = x_.mul(piece.coefficient, t.coefficient),
                   .large = std::vector<std::optional<Support>>(rows->size()),
                   .small = std::vector<std::int64_t>(rows->size(), -1)};
        for (std::size_t a = 0; a < rows->size(); ++a) {
          if (smallRows[a] > 0) {
            next.small[a] = values[a];
          }
        }
        bool vanishes = false; // a pairing's interval is empty: the term is 0
        for (std::size_t a = 0; a < t.pairings.size(); ++a) {
          const Pairing &g = t.pairings[a];
          const std::size_t row = entries->rowComponents[a];
          const std::size_t col = entries->colComponents[g.column];
          const std::optional<Through> s =
              throughPairing(g, *piece.large[col], (*rows)[row], (*cols)[col], order, out.from);
          if (!s) {
            return std::nullopt;
          }
          if (!s->support) {
            vanishes = true;
            break;
          }
          next.coefficient = x_.mul(next.coefficient, s->factor);
          next.large[row] = s->support;
        }
        if (!vanishes) {
          out.pieces.push_back(std::move(next));
        }
      }
      more = false;
      for (std::size_t a = rows->size(); a-- > 0 && !more;) {
        if (smallRows[a] == 0) {
          continue;
        }
        if (++values[a] < smallRows[a]) {
          more = true;
        } else {
          values[a] = 0;
        }
      }
    }
  }
  merge(x_, out);
  return out;
}

std::optional<Vector> Certifier::push(saturate::ClassId c, const Vector &v) {
  return Traversal<std::optional<Vector>>::run(visit(&Certifier::pushStep, this, c, v));
}

Traversal<std::optional<Vector>> Certifier::pushStep(saturate::ClassId c, const Vector &v) {
  if (!charged(x_.context(), 1 + v.pieces.size())) { // the key, written from every piece
    co_return std::nullopt;
  }
  auto asked = std::pair(selector_.canonical(c), key(v));
  if (std::optional<std::optional<Vector>> known = through_.known(asked)) {
    co_return *std::move(known);
  }
  auto making = through_.making(std::move(asked));
  std::optional<Vector> pushed = co_await visit(&Certifier::pushThroughNodesStep, this, c, v);
  // a success holds whatever it read; a failure is kept where it read no push still being made (Making::keep), so
  // that each class below is asked once per vector, not again by each ancestor's push
  making.keep(pushed, pushed.has_value());
  co_return pushed;
}

Traversal<std::optional<Vector>> Certifier::pushThroughNodesStep(saturate::ClassId c, const Vector &v) {
  // a class that holds a product of itself (A is A·I) is not pushed through again while it is being pushed
  if (!pushing_.insert(selector_.canonical(c)).second) {
    // the pushes begun since c's read its unfinished push
    through_.readOpen([&](const auto &open) { return open.first == selector_.canonical(c); });
    co_return std::nullopt;
  }
  const struct Release {
    std::set<std::uint32_t> &set;
    std::uint32_t key;
    ~Release() { set.erase(key); }
  } release{.set = pushing_, .key = selector_.canonical(c)};
  const saturate::EGraph &graph = selector_.graph();
  const normalize::Queries &queries = selector_.queries();
  // a push reads a node's operands by their classes alone: the nodes one per key (a class of k nodes of one key, as a
  // chain of scales by −1 makes, pushed its operand k times)
  for (const saturate::NodeId n : graph.nodesOnePerKey(c)) {
    const saturate::ENode &e = graph.node(n);
    if (!charged(x_.context(), 1)) {
      co_return std::nullopt;
    }
    const normalize::Term &term = queries.terms().at(e.term);
    std::optional<Vector> out;
    if (e.kind == normalize::Kind::comp) {
      out = pushComp(n, v);
    } else if (e.kind == normalize::Kind::scale) {
      out = co_await visit(&Certifier::pushStep, this, e.children.front(), v);
      if (out) {
        const XId factor = x_.scalar(term.formula);
        for (Piece &p : out->pieces) {
          p.coefficient = x_.mul(factor, p.coefficient);
        }
      }
    } else if (e.kind == normalize::Kind::add) {
      Vector sum;
      sum.from = v.from;
      bool every = true; // each summand pushed (a zero vector among them is no failure)
      for (const saturate::ClassId k : e.children) {
        std::optional<Vector> part = co_await visit(&Certifier::pushStep, this, k, v);
        if (!part) {
          every = false;
          break;
        }
        sum.from = laterOf(std::move(sum.from), part->from);
        std::ranges::move(part->pieces, std::back_inserter(sum.pieces));
      }
      if (every) {
        merge(x_, sum);
        out = std::move(sum);
      }
    } else if (e.kind == normalize::Kind::matmul) { // A₁·…·A_k·v: the last first
      out = v;
      for (std::size_t i = e.children.size(); out && i-- > 0;) {
        out = co_await visit(&Certifier::pushStep, this, e.children[i], *out);
      }
    }
    if (out) {
      co_return out;
    }
  }
  co_return std::nullopt;
}

} // namespace marble::certify
