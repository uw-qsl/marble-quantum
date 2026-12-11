// The vertex cones of Barvinok's method (Polytope.h): the tangent cone at a vertex, its signed decomposition into cones
// of small index, each made half-open by one generic vector, and the lattice points of each cone's fundamental
// parallelepiped.
//
// Decomposition (Barvinok): for a simplicial cone K = cone(g_1, ..., g_d) of index D = |det G| and an integer vector
// z = sum_i lambda_i g_i, [K] = sum_i sign(lambda_i) [K_i] modulo lower-dimensional cones, where K_i has g_i replaced
// by z, of index |lambda_i| D. A short z in the lattice G^-1 Z^d (LLL) has |lambda_i| < 1 for large D, so the indices
// fall geometrically. Made half-open by the same generic y (a facet is open when y is on its negative side), the
// identity is exact (the half-open decomposition's theorem: the signs of the lower-dimensional cones cancel); y inside
// K leaves K closed.

#include <algorithm>

#include <flint/fmpz_lll.h>
#include <flint/fmpz_mat.h>

#include "Flint.h"
#include "Polytope.h"

namespace marble::math::detail {
namespace {

// Cones of at most this index are not decomposed further: their points are enumerated. The threshold is empirical: a
// cone costs about 16 points of work, and on random polytopes of dimension up to 3 thresholds of 64 to 256 do alike.
constexpr std::int64_t kSmallIndex = 64;

// The primitive integer vector in the direction of a rational one.
std::vector<Integer> primitive(const std::vector<Rational> &v) {
  Integer scale(1);
  for (const Rational &x : v) {
    scale = lcm(scale, x.denominator());
  }
  std::vector<Integer> out;
  Integer common(0);
  for (const Rational &x : v) {
    out.push_back(divexact(x.numerator() * scale, x.denominator()));
    common = gcd(common, out.back());
  }
  for (Integer &x : out) {
    x = divexact(x, common);
  }
  return out;
}

struct Pending {
  int sign = 1;
  IntMatrix generators;
};

using RatMatrix = std::vector<std::vector<Rational>>;

// The lattice points p of v + the half-open parallelepiped of the cone: one per coset of Z^d / G Z^d, found from the
// Hermite normal form of the generators' lattice.
std::expected<std::vector<std::vector<Integer>>, Error>
parallelepiped(const IntMatrix &generators, const FlintMatrix &rows, const RatMatrix &inverse,
               const std::vector<bool> &open, const Vertex &vertex, Meter &meter) {
  const std::size_t d = generators.size();
  FlintMatrix hermite(d, d);
  fmpz_mat_hnf(hermite.get(), rows.get()); // upper triangular; its diagonal bounds a full set of residues
  std::vector<Integer> diagonal;
  diagonal.reserve(d);
  for (std::size_t i = 0; i < d; ++i) {
    diagonal.push_back(abs(hermite.entry(i, i)));
  }
  std::vector<std::vector<Integer>> out;
  std::vector<Integer> residue(d, Integer(0));
  const std::size_t m = vertex.point.front().eps.size();
  while (true) {
    MARBLE_RETURN_IF_ERROR(meter.spend(d * d, "a cone's lattice points"));
    // alpha = G^-1 (r - v): a value and infinitesimals; the point is r - sum_j k_j g_j with k_j = floor(alpha_j) on a
    // closed facet and ceil(alpha_j) - 1 on an open one.
    std::vector<Integer> point = residue;
    for (std::size_t j = 0; j < d; ++j) {
      Perturbed alpha{.eps = std::vector<Rational>(m)};
      for (std::size_t k = 0; k < d; ++k) {
        const Rational &c = inverse[j][k];
        alpha.value += c * (Rational(residue[k]) - vertex.point[k].value);
        for (std::size_t e = 0; e < m; ++e) {
          alpha.eps[e] -= c * vertex.point[k].eps[e];
        }
      }
      Integer shift;
      if (open[j]) { // ceil(alpha) - 1 = -floor(-alpha) - 1
        Perturbed negated{.value = -alpha.value, .eps = alpha.eps};
        for (Rational &e : negated.eps) {
          e = -e;
        }
        shift = -floor_of(negated) - Integer(1);
      } else {
        shift = floor_of(alpha);
      }
      for (std::size_t k = 0; k < d; ++k) {
        point[k] -= shift * generators[j][k];
      }
    }
    out.push_back(std::move(point));
    std::size_t i = 0; // the next residue, the first coordinate fastest
    for (; i < residue.size(); ++i) {
      residue[i] += Integer(1);
      if (residue[i] < diagonal[i]) {
        break;
      }
      residue[i] = Integer(0);
    }
    if (i == residue.size()) {
      break;
    }
  }
  return out;
}

} // namespace

std::expected<std::vector<ConeTerm>, Error> decompose(const Polytope &polytope, const Vertex &vertex, Meter &meter) {
  const std::size_t d = polytope.dims;
  // The rays: leaving tight constraint l, minus column l of the tight rows' inverse, which the vertex's infinitesimals
  // on that constraint hold (Vertices.cpp).
  IntMatrix rays;
  for (std::size_t l = 0; l < d; ++l) {
    std::vector<Rational> ray(d);
    for (std::size_t k = 0; k < d; ++k) {
      ray[k] = -vertex.point[k].eps[vertex.tight[l]];
    }
    rays.push_back(primitive(ray));
  }
  // The generic vector y = y0 + ε e1 + ε² e2 + ...: y0 inside the tangent cone, the unit vectors breaking its ties on a
  // facet in turn. They span, so no facet holds them all, whereas two fixed vectors could both lie on one in d >= 3.
  std::vector<Integer> generic(d, Integer(0));
  for (const std::vector<Integer> &ray : rays) {
    for (std::size_t k = 0; k < d; ++k) {
      generic[k] += ray[k];
    }
  }
  std::vector<ConeTerm> out;
  std::vector<Pending> stack{Pending{.sign = 1, .generators = rays}};
  while (!stack.empty()) {
    Pending cone = std::move(stack.back());
    stack.pop_back();
    const FlintMatrix rows(cone.generators, d); // G transposed
    Integer index;                              // |det G|, also the number of points to enumerate
    fmpz_mat_det(index.raw(), rows.get());
    index = abs(index);
    FlintMatrix scaled(d, d); // (G^T)^-1 = scaled / den
    Integer den;
    if (index.is_zero() || fmpz_mat_inv(scaled.get(), den.raw(), rows.get()) == 0) {
      return internal_error("decompose: a cone of the decomposition is full-dimensional");
    }
    bool split = false;
    if (index > Integer(kSmallIndex)) {
      // A short vector of the lattice G^-1 Z^d: LLL on the rows index * G^-1[:, k], which are the rows of
      // (index / den) * scaled, integers since den divides det G; with the transformation.
      FlintMatrix basis(d, d);
      fmpz_mat_scalar_mul_fmpz(basis.get(), scaled.get(), divexact(index, den).raw());
      FlintMatrix transform(d, d);
      fmpz_mat_one(transform.get());
      fmpz_lll_t context;
      fmpz_lll_context_init_default(context);
      fmpz_lll(basis.get(), transform.get(), context);
      MARBLE_RETURN_IF_ERROR(meter.spend(d * d * d, "a cone's decomposition"));
      std::size_t best = 0; // the reduced row of smallest largest entry: lambda = row / index
      Integer best_norm;
      for (std::size_t k = 0; k < d; ++k) {
        Integer norm(0);
        for (std::size_t j = 0; j < d; ++j) {
          norm = std::max(norm, abs(basis.entry(k, j)));
        }
        if (k == 0 || norm < best_norm) {
          best = k;
          best_norm = norm;
        }
      }
      if (best_norm < index) { // every |lambda_i| < 1: the indices fall
        split = true;
        std::vector<Integer> z(d);
        for (std::size_t j = 0; j < d; ++j) {
          z[j] = transform.entry(best, j);
        }
        for (std::size_t i = 0; i < d; ++i) {
          const Integer lambda = basis.entry(best, i); // index * lambda_i
          if (lambda.is_zero()) {
            continue;
          }
          Pending child{.sign = cone.sign * lambda.sign(), .generators = cone.generators};
          child.generators[i] = z;
          stack.push_back(std::move(child));
        }
      }
    }
    if (split) {
      continue;
    }
    // Half-open by the generic vector: facet j is open when (G^-1 y)_j < 0, ties broken in order.
    std::vector<bool> open(d);
    for (std::size_t j = 0; j < d; ++j) {
      Integer dot(0); // den * (G^-1 y0)_j
      for (std::size_t k = 0; k < d; ++k) {
        dot += scaled.entry(k, j) * generic[k];
      }
      int s = dot.sign();
      for (std::size_t k = 0; k < d && s == 0; ++k) {
        s = scaled.entry(k, j).sign(); // den * (G^-1 e_k)_j: G^-1's row j is not 0
      }
      open[j] = s * den.sign() < 0;
    }
    RatMatrix inverse(d, std::vector<Rational>(d)); // G^-1, once for the cone's points
    for (std::size_t j = 0; j < d; ++j) {
      for (std::size_t k = 0; k < d; ++k) {
        inverse[j][k] = *Rational::fraction(scaled.entry(k, j), den);
      }
    }
    ConeTerm term{.sign = cone.sign, .generators = std::move(cone.generators)};
    MARBLE_ASSIGN_OR_RETURN(term.points, parallelepiped(term.generators, rows, inverse, open, vertex, meter));
    out.push_back(std::move(term));
  }
  return out;
}

} // namespace marble::math::detail
