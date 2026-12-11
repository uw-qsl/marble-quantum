#include "Schur.h"

#include <algorithm>
#include <numeric>

#include "SchurSupport.h"
#include "marble/math/Spectral.h"

namespace marble::select {
namespace {

using math::Rational;
using Component = SchurComponent;
using Vector = std::vector<Rational>;
using Matrix = std::vector<Vector>;

// The least A for which both inequalities hold at (p, q) on the component.
Rational needed(const Component &c, std::span<const unsigned> rows, std::span<const unsigned> cols,
                std::span<const Rational> bounds, const Vector &p, const Vector &q, unsigned levels) {
  (void)levels;
  Rational a(0);
  Vector rowSums(p.size(), Rational(0));
  Vector colSums(q.size(), Rational(0));
  for (const std::size_t k : c.pairs) {
    const auto r = static_cast<std::size_t>(std::ranges::find(c.rows, rows[k]) - c.rows.begin());
    const auto s = static_cast<std::size_t>(std::ranges::find(c.cols, cols[k]) - c.cols.begin());
    rowSums[r] += bounds[k] * q[s];
    colSums[s] += bounds[k] * p[r];
  }
  for (std::size_t r = 0; r < p.size(); ++r) {
    a = std::max(a, *math::divide(rowSums[r], p[r]));
  }
  for (std::size_t s = 0; s < q.size(); ++s) {
    a = std::max(a, *math::divide(colSums[s], q[s]));
  }
  return a;
}

} // namespace

bool schurHolds(unsigned levels, std::span<const unsigned> rows, std::span<const unsigned> cols,
                std::span<const Rational> bounds, const Schur &weights) {
  std::vector<Rational> rowSums(levels, Rational(0));
  std::vector<Rational> colSums(levels, Rational(0));
  for (std::size_t k = 0; k < rows.size(); ++k) {
    if (weights.p[rows[k]].sign() <= 0 || weights.q[cols[k]].sign() <= 0) {
      return false;
    }
    rowSums[rows[k]] += bounds[k] * weights.q[cols[k]];
    colSums[cols[k]] += bounds[k] * weights.p[rows[k]];
  }
  for (unsigned l = 0; l < levels; ++l) {
    if (rowSums[l] > weights.alpha * weights.p[l] || colSums[l] > weights.alpha * weights.q[l]) {
      return false;
    }
  }
  return true;
}

std::expected<Schur, math::Error> schur(const math::Context &ctx, unsigned levels, std::span<const unsigned> rows,
                                        std::span<const unsigned> cols, std::span<const Rational> bounds,
                                        bool bounded) {
  const std::uint64_t tau = ctx.budget().tau;
  const std::uint64_t bits = 2 * tau; // the rounding of the vectors: far below the certificate's 2^−τ
  Schur out{.alpha = Rational(0), .p = Vector(levels, Rational(0)), .q = Vector(levels, Rational(0)), .exact = true};
  for (const Component &c : schurComponents(levels, rows, cols)) {
    const std::size_t nr = c.rows.size();
    const std::size_t nc = c.cols.size();
    Matrix u(nr, Vector(nc, Rational(0)));
    for (const std::size_t k : c.pairs) {
      const auto r = static_cast<std::size_t>(std::ranges::find(c.rows, rows[k]) - c.rows.begin());
      const auto s = static_cast<std::size_t>(std::ranges::find(c.cols, cols[k]) - c.cols.begin());
      u[r][s] = bounds[k];
    }
    Matrix gram(nc, Vector(nc, Rational(0))); // UᵀU
    for (std::size_t i = 0; i < nc; ++i) {
      for (std::size_t j = 0; j < nc; ++j) {
        for (std::size_t r = 0; r < nr; ++r) {
          gram[i][j] += u[r][i] * u[r][j];
        }
      }
    }
    const auto top = math::largest_eigenvalue(ctx, gram);
    if (!top.has_value()) {
      return std::unexpected(top.error());
    }
    Vector p;
    Vector q;
    Rational a = top->sqrt_bound;
    bool exact = false;
    // The room the rounded Perron vectors need to meet the test: the certificate's own relative width, 2^−τ.
    const Rational margin = *Rational::fraction(math::Integer(1), math::power2(tau));
    // where σ is rational its Perron vectors are rational too, and A = σ exactly
    if (!bounded && top->exact.has_value() && top->delta == math::Integer(1) && top->exact->a == a * a) {
      if (std::optional<Vector> v = perronVector(gram, a * a); v.has_value()) {
        q = std::move(*v);
        for (std::size_t r = 0; r < nr; ++r) {
          Rational sum(0);
          for (std::size_t s = 0; s < nc; ++s) {
            sum += u[r][s] * q[s];
          }
          p.push_back(*math::divide(sum, a));
        }
        exact = needed(c, rows, cols, bounds, p, q, levels) <= a;
      }
    }
    if (!exact) {
      // A = the certified bound raised by the margin, so that the test holds with slack; q = (UᵀU)^(2^j)·1 by repeated
      // squaring, rounded, p = U q / (A(1 − margin)); until the test holds at A
      a = a * (Rational(1) + margin);
      Matrix power = gram;
      Rational reached(0);
      for (std::uint64_t j = 0; j <= tau; ++j) {
        q = normalizedTo(Vector(nc, Rational(1)), bits);
        Vector next(nc, Rational(0));
        for (std::size_t i = 0; i < nc; ++i) {
          for (std::size_t s = 0; s < nc; ++s) {
            next[i] += power[i][s] * q[s];
          }
        }
        q = normalizedTo(next, bits);
        p.assign(nr, Rational(0));
        for (std::size_t r = 0; r < nr; ++r) {
          Rational sum(0);
          for (std::size_t s = 0; s < nc; ++s) {
            sum += u[r][s] * q[s];
          }
          p[r] = roundedDown(*math::divide(sum, a * (Rational(1) - margin)), bits);
        }
        reached = needed(c, rows, cols, bounds, p, q, levels);
        if (reached <= a) {
          break;
        }
        Matrix squared(nc, Vector(nc, Rational(0)));
        Rational top2(0);
        for (std::size_t i = 0; i < nc; ++i) {
          for (std::size_t k = 0; k < nc; ++k) {
            for (std::size_t s = 0; s < nc; ++s) {
              squared[i][s] += power[i][k] * power[k][s];
            }
          }
        }
        for (const Vector &row : squared) {
          for (const Rational &e : row) {
            top2 = std::max(top2, e);
          }
        }
        for (std::size_t i = 0; i < nc; ++i) {
          for (std::size_t s = 0; s < nc; ++s) {
            power[i][s] = roundedDown(*math::divide(squared[i][s], top2), bits);
          }
        }
      }
      a = std::max(a, reached); // the test's own bound where the squarings did not reach the certificate
    }
    out.exact = out.exact && exact;
    out.alpha = std::max(out.alpha, a);
    for (std::size_t r = 0; r < nr; ++r) {
      out.p[c.rows[r]] = p[r];
    }
    for (std::size_t s = 0; s < nc; ++s) {
      out.q[c.cols[s]] = q[s];
    }
  }
  return out;
}

} // namespace marble::select
