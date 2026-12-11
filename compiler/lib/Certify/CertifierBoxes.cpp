// The σ₁ certificate's witnesses read off the program's structure (Certifier.h): a Toeplitz matrix
// with ends and the frequency of its symbol's largest modulus, and the boxes the program's predicates cut.

#include <algorithm>

#include "Certify/Certifier.h"
#include "Certify/Frequency.h"
#include "Certify/Ring.h"
#include "marble/math/Sorting.h"

namespace marble::certify {

using math::PolyId;
using math::Rational;
using math::XId;

std::optional<Symbol> Certifier::toeplitz(saturate::ClassId c, PolyId extent) {
  const saturate::EGraph &graph = selector_.graph();
  math::Context &ctx = x_.context();
  for (const saturate::NodeId n : graph.nodes(c)) {
    if (graph.node(n).kind != normalize::Kind::comp) {
      continue;
    }
    const std::optional<Entries> entries = entriesFor(n, {});
    if (!entries) {
      continue;
    }
    // every term a plain shift, kept to the rows whose column is in the range (rows max(0, −d) to E − max(0, d)): a(t)
    // = Σ_d c_d·e^(i d t)
    Symbol symbol{.moduli = {extent}, .terms = {}, .from = entries->from};
    bool shifts = entries->rowExtents.size() == 1;
    for (const EntryTerm &t : entries->terms) {
      const Pairing &g = t.pairings.front();
      // the rows a shift by d keeps, [max(-d, 0), extent - max(d, 0)), in exact integers: d may be any integer
      const math::Integer zero(0);
      const std::optional<PolyId> end = ring_.sub(extent, ctx.constant(Rational(std::max(g.offset, zero))));
      shifts = shifts && g.paired && !g.periodic && g.rowPower == 0 && g.colPower == 0 && end &&
               ctx.constant_value(g.lower) == Rational(std::max(-g.offset, zero)) && g.upper == *end;
      if (!shifts) {
        break;
      }
      auto [at, made] = symbol.terms.try_emplace({g.offset}, t.coefficient);
      if (!made) {
        at->second = x_.add(at->second, t.coefficient);
      }
    }
    if (shifts && !symbol.terms.empty()) {
      return symbol;
    }
  }
  return std::nullopt;
}

std::optional<Rational> Certifier::symbolTurn(const Symbol &symbol) {
  Samples samples;
  for (const auto &[d, coefficient] : symbol.terms) {
    const std::expected<XId, math::Error> at = x_.at(coefficient, values_.names(), math::Powers::open);
    if (!at || !x_.closed(*at) || !x_.evaluable(*at)) {
      return std::nullopt;
    }
    std::optional<std::pair<math::RealBall, math::RealBall>> ball = x_.complex_ball(*at);
    if (!ball) {
      return std::nullopt;
    }
    samples.offsets.push_back({frequencyResidue(d.front())});
    samples.coefficients.push_back(*std::move(ball));
  }
  const std::uint64_t best = bestFrequency(samples, 1, kCharacterBits, kExhaustiveStarts).front();
  return *Rational::fraction(math::Integer(static_cast<std::int64_t>(best)),
                             math::Integer(static_cast<std::int64_t>(std::uint64_t{1} << kCharacterBits)));
}

void Certifier::collectBoxes(saturate::ClassId root, std::set<std::uint32_t> &seen, Boxes &into) {
  using Frame = TraversalFrame<saturate::ClassId, std::monostate>; // a class's children's boxes, at any depth
  (void)Frame::run(root, [&](saturate::ClassId c) -> Frame {
    if (!seen.insert(selector_.canonical(c)).second) {
      co_return std::monostate{};
    }
    const saturate::EGraph &graph = selector_.graph();
    normalize::Queries &queries = selector_.queries();
    math::Context &ctx = x_.context();
    for (const saturate::NodeId n : graph.nodes(c)) {
      const saturate::ENode &e = graph.node(n);
      if (e.kind == normalize::Kind::comp) {
        const normalize::Term &term = queries.terms().at(e.term);
        const std::optional<std::vector<PolyId>> rows = queries.extents(term.type.getRows());
        const std::optional<std::vector<PolyId>> cols = queries.extents(term.type.getCols());
        if (!rows || !cols) {
          continue;
        }
        // the small components at each value in turn (the corner a table names): the brackets that bound a large
        // component read the large ones, and the shifts read the small
        const std::vector<std::int64_t> smallRows = smallComponents(ctx, *rows);
        const std::vector<std::int64_t> smallCols = smallComponents(ctx, *cols);
        for (std::int64_t v = 0; v < kSmallExtent; ++v) {
          Fixed fixed;
          bool any = false;
          for (std::size_t k = 0; k < rows->size(); ++k) {
            const std::int64_t extent = smallRows[k];
            if (extent > 0 && v < extent) {
              fixed[{true, k}] = v;
              any = true;
            } else if (extent > 0) {
              fixed[{true, k}] = extent - 1;
            }
          }
          for (std::size_t k = 0; k < cols->size(); ++k) {
            const std::int64_t extent = smallCols[k];
            if (extent > 0 && v < extent) {
              fixed[{false, k}] = v;
              any = true;
            } else if (extent > 0) {
              fixed[{false, k}] = extent - 1;
            }
          }
          if (v > 0 && !any) {
            break;
          }
          const std::optional<Entries> entries = entriesFor(n, fixed);
          if (!entries) {
            continue;
          }
          for (const EntryTerm &t : entries->terms) {
            for (std::size_t a = 0; a < t.pairings.size(); ++a) {
              const Pairing &g = t.pairings[a];
              const PolyId extent = entries->rowExtents[a];
              if (g.paired) {
                into.reach = std::max(into.reach, math::abs(g.offset));
              }
              // a bound that is no end of the range, nor the range shifted by the pairing's offset
              const std::optional<PolyId> shiftedEnd = ring_.sub(extent, ctx.constant(Rational(g.offset)));
              if (g.upper != extent && (!shiftedEnd || g.upper != *shiftedEnd)) {
                into.uppers.push_back(g.upper);
                into.extents[g.upper.value()] = extent;
              }
            }
          }
        }
      } else {
        for (const saturate::ClassId k : e.children) {
          co_await k;
        }
      }
    }
    co_return std::monostate{};
  });
}

Certifier::Boxes Certifier::boxesOf(saturate::ClassId c) {
  std::set<std::uint32_t> seen;
  Boxes out;
  collectBoxes(c, seen, out);
  marble::sort(out.uppers, [](PolyId a, PolyId b) { return a.value() < b.value(); });
  out.uppers.erase(std::ranges::unique(out.uppers).begin(), out.uppers.end());
  return out;
}

} // namespace marble::certify
