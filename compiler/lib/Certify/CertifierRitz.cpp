// The Ritz bound over a few witnesses of one class (Certifier.h; Ritz.h).

#include <format>
#include <utility>

#include "Certify/Certifier.h"
#include "Certify/RationalFunction.h"
#include "Certify/Ritz.h"
#include "marble/math/Rewrite.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::certify {

using math::PolyId;
using math::Rational;

std::vector<Bound> Certifier::ritzBounds(const BelowScales &below, const std::vector<math::PolyId> &extents,
                                         const std::vector<Candidate> &found) {
  std::vector<Bound> out;
  math::Context &ctx = x_.context();
  const auto &graph = selector_.graph();
  auto &queries = selector_.queries();
  // A comprehension independent of one coordinate has equal rows or equal columns.
  // A separate modulus uses the characteristic polynomial to compare scaled bounds without
  // bringing that modulus into the root calculation.
  const bool useTrace = !below.modulus && llvm::any_of(graph.nodes(below.cls), [&](const auto node) {
    const auto &member = graph.node(node);
    if (member.kind != normalize::Kind::comp) {
      return false;
    }
    const auto &term = queries.terms().at(member.term);
    const auto names = math::free_variables(queries.formulas(), term.formula);
    return !llvm::is_contained(names, term.row) || !llvm::is_contained(names, term.col);
  });
  const Rational half = *Rational::fraction(math::Integer(1), math::Integer(2));
  // the candidates of one turn on each component (a real Gram matrix and a vector space of characters shared), the best
  // kRitzPool of them
  std::map<std::string, std::vector<const Candidate *>> groups;
  for (const Candidate &cand : found) {
    std::string turns;
    bool real = true;
    for (const Profile &p : cand.w) {
      real = real && (p.turn.is_zero() || p.turn == half);
      turns += p.turn.text() + ";";
    }
    if (real && groups[turns].size() < kRitzPool) {
      groups[turns].push_back(&cand);
    }
  }
  for (const std::size_t size : {std::size_t{2}, std::size_t{3}}) {
    std::optional<Bound> best;       // ranked below the scales, whose values share one modulus
    std::optional<Bound> bestScaled; // the same, as the scaled matrix's bound
    for (const auto &[turns, pool] : groups) {
      if (pool.size() < size) {
        continue;
      }
      // every subset of `size` of the pool, by a bit mask
      for (std::uint32_t mask = 0; mask < (1U << pool.size()); ++mask) {
        if (std::cmp_not_equal(std::popcount(mask), size)) {
          continue;
        }
        std::vector<const Candidate *> subset;
        for (std::size_t i = 0; i < pool.size(); ++i) {
          if (((mask >> i) & 1U) != 0) {
            subset.push_back(pool[i]);
          }
        }
        std::vector<std::vector<PolyId>> gram(size);
        std::vector<std::vector<PolyId>> b(size);
        Thresholds from;
        std::string rule;
        bool ok = true;
        for (std::size_t i = 0; ok && i < size; ++i) {
          rule += (i == 0 ? "" : "; ") + subset[i]->name + " vector";
          from = laterOf(std::move(from), subset[i]->bound.from); // the vectors' supports in order
          for (std::size_t j = 0; ok && j < size; ++j) {
            const std::optional<PolyId> g = inner(ctx, failures_, extents, subset[i]->w, subset[j]->w);
            const std::optional<Form> f = form(below.cls, subset[i]->w, subset[j]->w);
            const std::optional<PolyId> entry =
                f ? polynomialOf(x_, failures_, f->numerator, values_.fixedNames()) : std::nullopt;
            ok = g && entry;
            if (ok) {
              gram[i].push_back(*g);
              b[i].push_back(*entry);
              from = laterOf(std::move(from), f->from);
            }
          }
        }
        const RitzRank rank = useTrace ? RitzRank::atMostOne : RitzRank::unrestricted;
        std::optional<RitzBound> r = ok ? ritz(x_, failures_, gram, b, rank) : std::nullopt;
        if (!r) {
          continue;
        }
        Bound bound{.value = r->value,
                    .rule = std::format("Ritz over {} vectors ({})", size, rule),
                    .from = laterOf(std::move(from), r->from),
                    .squaredRitzPolynomial = std::move(r->characteristicPolynomial)};
        if (!best || strongerAt(values_, bound, *best, Pick::greatest)) {
          // times the modulus, χ staying the matrix's below the scales (ritzModulus beside it); noted as it is found,
          // before the next subset, outside the search's decision scope (noteFound)
          Bound scaled = bound;
          scaled.value = scaledBack(below, bound.value);
          scaled.ritzModulus = below.modulus;
          noteFound(scaled);
          best = std::move(bound);
          bestScaled = std::move(scaled);
        }
      }
    }
    if (bestScaled) {
      out.push_back(*std::move(bestScaled));
    }
  }
  return out;
}

} // namespace marble::certify
