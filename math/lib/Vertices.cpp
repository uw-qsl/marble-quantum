// The vertices of a polytope perturbed outward, b_i + eps^(i + 1) for constraint i (Polytope.h). The perturbation is
// lexicographic (eps^1 >> eps^2 >> ... > 0), so no d + 1 constraints meet at a point: every vertex has exactly d tight
// constraints, and its tangent cone is simplicial. A x is integral, so the perturbation adds no integer point.

#include <algorithm>

#include "Flint.h"
#include "Polytope.h"

namespace marble::math::detail {
namespace {

// The sign of a perturbed number: of its value, else of its first nonzero infinitesimal.
int sign_of(const Rational &value, const std::vector<Rational> &eps) {
  if (value.sign() != 0) {
    return value.sign();
  }
  for (const Rational &e : eps) {
    if (e.sign() != 0) {
      return e.sign();
    }
  }
  return 0;
}

} // namespace

Integer floor_of(const Perturbed &x) {
  Integer out = floor(x.value);
  if (x.value.is_integer() && sign_of(Rational(0), x.eps) < 0) {
    out -= Integer(1); // an integer minus an infinitesimal
  }
  return out;
}

std::expected<std::vector<Vertex>, Error> vertices(const Polytope &polytope, Meter &meter) {
  const std::size_t d = polytope.dims;
  const std::size_t m = polytope.rows.size();
  std::vector<Vertex> out;
  if (m < d) {
    return out;
  }
  std::vector<std::size_t> subset(d);
  for (std::size_t i = 0; i < d; ++i) {
    subset[i] = i;
  }
  while (true) {
    MARBLE_RETURN_IF_ERROR(meter.spend(1 + d * d * d / 8, "a polytope's vertices"));
    FlintMatrix tight(d, d);
    for (std::size_t r = 0; r < d; ++r) {
      for (std::size_t c = 0; c < d; ++c) {
        fmpz_set(tight.at(r, c), polytope.rows[subset[r]][c].raw());
      }
    }
    FlintMatrix scaled(d, d); // the inverse is scaled / den
    Integer den;
    if (fmpz_mat_inv(scaled.get(), den.raw(), tight.get()) != 0) {
      // The point: the inverse times b_I + eps_I, each coordinate a value plus infinitesimals on the tight
      // constraints; the infinitesimals hold the inverse itself, which the vertex's cone reads (Cones.cpp).
      Vertex vertex{.point = std::vector<Perturbed>(d, Perturbed{.eps = std::vector<Rational>(m)}), .tight = subset};
      for (std::size_t k = 0; k < d; ++k) {
        for (std::size_t l = 0; l < d; ++l) {
          const Rational entry = *Rational::fraction(scaled.entry(k, l), den);
          vertex.point[k].value += entry * Rational(polytope.bounds[subset[l]]);
          vertex.point[k].eps[subset[l]] = entry;
        }
      }
      bool feasible = true;
      for (std::size_t i = 0; i < m && feasible; ++i) {
        if (std::ranges::find(subset, i) != subset.end()) {
          continue;
        }
        // The slack b_i + eps^(i + 1) - a_i . point must be positive.
        Rational value = Rational(polytope.bounds[i]);
        std::vector<Rational> eps(m);
        eps[i] = Rational(1);
        for (std::size_t k = 0; k < d; ++k) {
          const Rational coefficient(polytope.rows[i][k]);
          if (coefficient.is_zero()) {
            continue;
          }
          value -= coefficient * vertex.point[k].value;
          for (std::size_t l = 0; l < d; ++l) {
            eps[subset[l]] -= coefficient * vertex.point[k].eps[subset[l]];
          }
        }
        feasible = sign_of(value, eps) > 0;
      }
      if (feasible) {
        out.push_back(std::move(vertex));
      }
    }
    // The next subset of {0, ..., m - 1} of size d, in lexicographic order.
    std::size_t i = d;
    while (i > 0 && subset[i - 1] == m - d + i - 1) {
      --i;
    }
    if (i == 0) {
      break;
    }
    ++subset[i - 1];
    for (std::size_t j = i; j < d; ++j) {
      subset[j] = subset[j - 1] + 1;
    }
  }
  return out;
}

} // namespace marble::math::detail
