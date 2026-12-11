// Barvinok's method for the sum of a polynomial over a polytope's integer points (Polytope.h): the vertices of the
// perturbed polytope, the signed half-open decomposition of each vertex cone, and the constant term of the cones'
// series on one direction that no generator is orthogonal to.

#include <algorithm>
#include <iterator>

#include "Polytope.h"

namespace marble::math::detail {

std::expected<Rational, Error> weighted_sum(const Polytope &polytope, const OpenPoly &weight, Meter &meter) {
  MARBLE_TRY(corners, vertices(polytope, meter));
  if (corners.empty()) {
    return Rational(0);
  }
  if (polytope.dims == 0) { // one point, inside: the weight is a constant
    return weight.constant().value_or(Rational(0));
  }
  std::vector<ConeTerm> cones;
  for (const Vertex &vertex : corners) {
    std::vector<ConeTerm> terms;
    MARBLE_ASSIGN_OR_RETURN(terms, decompose(polytope, vertex, meter));
    cones.insert(cones.end(), std::make_move_iterator(terms.begin()), std::make_move_iterator(terms.end()));
  }
  // l = (1, M, M^2, ...) with M above twice every generator entry: <l, g> != 0 for every generator g (base M digits).
  Integer largest(0);
  for (const ConeTerm &cone : cones) {
    for (const std::vector<Integer> &g : cone.generators) {
      for (const Integer &x : g) {
        largest = std::max(largest, abs(x));
      }
    }
  }
  const Integer base = largest * Integer(2) + Integer(1);
  std::vector<Integer> direction{Integer(1)};
  while (direction.size() < polytope.dims) {
    direction.push_back(direction.back() * base);
  }
  MARBLE_TRY(numbers, bernoulli(2 * (polytope.dims + weight.degree()) + 3, meter)); // once for every cone
  Rational out;
  for (const ConeTerm &cone : cones) {
    MARBLE_TRY(share, cone_contribution(cone, weight, direction, numbers, meter));
    out += share;
  }
  return out;
}

} // namespace marble::math::detail
