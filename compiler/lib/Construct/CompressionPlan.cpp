// The compression's exact algebra over Q (Compression.h): A₀ = Ā − c·I on the stored values; the generators of S (the
// columns and rows of A₀, or of Ā when c = 0) projected to each sector and orthogonalized; the cores m; and the
// factorization checked by rebuilding Ā exactly, so that a plan that does not reproduce Ā is never built.

#include <algorithm>

#include "Construct/Compression.h"
#include "marble/math/Sorting.h"
#include "marble/math/Spectral.h"
#include "marble/math/Vectors.h"

namespace marble::construct {
namespace {

using math::Rational;

bool zero(const RVector &v) { return std::ranges::all_of(v, &Rational::is_zero); }

// The columns and the rows of `a` as vectors.
void generators(const RMatrix &a, std::vector<RVector> &columns, std::vector<RVector> &rows) {
  const std::size_t n = a.size();
  for (std::size_t x = 0; x < n; ++x) {
    RVector column(n);
    for (std::size_t y = 0; y < n; ++y) {
      column[y] = a[y][x];
    }
    if (!zero(column)) {
      columns.push_back(std::move(column));
    }
    if (!zero(a[x])) {
      rows.push_back(a[x]);
    }
  }
}

// Σ over the blocks of left_i·m_ij·right_jᵀ/(n_i·n′_j) + c·(I − Σ left_i·left_iᵀ/n_i for c ≠ 0) equals `a`.
bool rebuilds(const Plan &plan, const RMatrix &a) {
  const std::size_t n = a.size();
  RMatrix sum(n, RVector(n, Rational(0)));
  const auto outer = [&](const RVector &u, const RVector &w, const Rational &scale) {
    for (std::size_t x = 0; x < n; ++x) {
      if (u[x].is_zero()) {
        continue;
      }
      const Rational ux = u[x] * scale;
      for (std::size_t y = 0; y < n; ++y) {
        if (!w[y].is_zero()) {
          sum[x][y] += ux * w[y];
        }
      }
    }
  };
  for (const Block &b : plan.blocks) {
    for (std::size_t i = 0; i < b.left.g.size(); ++i) {
      RVector w(n, Rational(0)); // Σ_j m_ij·right_j/(n_i·n′_j)
      for (std::size_t j = 0; j < b.right.g.size(); ++j) {
        const Rational scale = *math::divide(b.m[i][j], b.left.norm2[i] * b.right.norm2[j]);
        for (std::size_t y = 0; y < n; ++y) {
          w[y] += scale * b.right.g[j][y];
        }
      }
      outer(b.left.g[i], w, Rational(1));
      if (!plan.twoSided) {
        outer(b.left.g[i], b.left.g[i], -plan.c * *math::divide(Rational(1), b.left.norm2[i]));
      }
    }
  }
  for (std::size_t x = 0; x < n && !plan.twoSided; ++x) {
    sum[x][x] += plan.c;
  }
  return sum == a;
}

} // namespace

std::optional<Plan> planOf(const math::Context &ctx, const std::vector<std::uint64_t> &extents, const RMatrix &a,
                           const Rational &c, std::uint64_t budget, select::SearchOutcome *outcome) {
  const Register reg(extents);
  const std::size_t n = reg.count;
  RMatrix a0 = a;
  for (std::size_t x = 0; x < n; ++x) {
    a0[x][x] -= c;
  }
  // A − cI of full rank spans the entire register, irrespective of the symmetry
  // sectors. A modular Vandermonde witness proves this before growing any basis.
  const auto fullRank = math::vandermonde_full_rank(ctx, a0);
  if (!fullRank || *fullRank) {
    return std::nullopt;
  }
  select::SearchOutcome symmetryOutcome;
  Plan plan{
      .group = Group(reg, symmetries(reg, a, budget, &symmetryOutcome)), .c = c, .twoSided = c.is_zero(), .blocks = {}};
  std::vector<RVector> columns;
  std::vector<RVector> rows;
  generators(a0, columns, rows);
  // each generator's projections on every sector at once, charged, into the sectors' bases, each
  // basis taking no more than its sector's dimension (a full sector: the vectors after it are dependent at no work)
  const std::uint32_t sectors = plan.group.sectors();
  std::vector<Block> blocks(sectors);
  std::vector<std::size_t> span(sectors);
  for (std::uint32_t s = 0; s < sectors; ++s) {
    blocks[s].sector = s;
    span[s] = plan.group.dimension(s);
  }
  const char *what = "a compression's Gram–Schmidt";
  std::uint64_t bits = 1; // an entry's, its numerator's and denominator's: a projection's additions are of these
  for (const std::vector<RVector> *list : {&columns, &rows}) {
    for (const RVector &v : *list) {
      for (const Rational &q : v) {
        bits = std::max(bits, q.numerator_bits() + q.denominator_bits());
      }
    }
  }
  const auto charge = [&](std::uint64_t additions) {
    return ctx.spend_products(math::SaturatingCount(additions), bits, bits, what).has_value();
  };
  // every sector's bases full: S is all the valid space, nothing to compress, whatever the vectors left
  const auto full = [&] {
    return std::ranges::all_of(blocks, [&](const Block &b) {
      return b.left.g.size() >= span[b.sector] && (!plan.twoSided || b.right.g.size() >= span[b.sector]);
    });
  };
  for (const bool fromRows : {false, true}) {
    for (const RVector &v : fromRows ? rows : columns) {
      std::optional<std::vector<RVector>> parts = plan.group.projections(v, charge);
      if (!parts) {
        return std::nullopt; // past the meter's work: declined
      }
      for (std::uint32_t s = 0; s < sectors; ++s) {
        Orthogonal &basis = fromRows && plan.twoSided ? blocks[s].right : blocks[s].left;
        if (extend(basis, (*parts)[s], ctx, span[s], what) == Extended::refused) {
          return std::nullopt;
        }
      }
      if (full()) {
        return std::nullopt;
      }
    }
  }
  for (Block &block : blocks) {
    if (!plan.twoSided) {
      block.right = block.left; // S is reduced by A₀ on both sides: one basis
    }
    if (block.left.g.size() != block.right.g.size()) {
      return std::nullopt; // never, for an invariant Ā: rank Ā·Π_s = rank Π_s·Āᵀ
    }
    if (block.left.g.empty()) {
      continue;
    }
    block.m.assign(block.left.g.size(), RVector(block.right.g.size(), Rational(0)));
    for (std::size_t j = 0; j < block.right.g.size(); ++j) {
      const RVector image = multiply(a, block.right.g[j]);
      for (std::size_t i = 0; i < block.left.g.size(); ++i) {
        std::expected<Rational, math::Error> entry = math::inner_product(ctx, block.left.g[i], image, what);
        if (!entry.has_value()) {
          return std::nullopt; // past the meter's work: declined
        }
        block.m[i][j] = *std::move(entry);
      }
    }
    plan.dimension += block.left.g.size();
    plan.blocks.push_back(std::move(block));
  }
  if (plan.blocks.empty() || plan.dimension >= n) {
    return std::nullopt; // Ā = c·P (or 0), or S is all the valid space: nothing to compress
  }
  marble::sort(plan.blocks, [](const Block &x, const Block &y) { return x.left.g.size() > y.left.g.size(); });
  if (!rebuilds(plan, a)) {
    return std::nullopt;
  }
  // Full rank or zero above proves there is no compressed candidate, regardless of the sectors.
  if (outcome != nullptr)
    outcome->include(symmetryOutcome);
  return plan;
}

} // namespace marble::construct
