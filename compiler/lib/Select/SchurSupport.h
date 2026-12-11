#pragma once

// The Schur test's linear algebra over Q (Schur.h): the pattern's connected components (U's norm is the largest of
// theirs, so each is certified alone), vectors rounded to dyadic rationals, and the Perron vector of a Gram matrix
// whose top eigenvalue is a rational square.

#include <optional>
#include <span>
#include <vector>

#include "marble/math/Rational.h"

namespace marble::select {

using RVec = std::vector<math::Rational>;
using RMat = std::vector<RVec>;

// One connected component of the pairs' bipartite graph (rows and columns as nodes, a pair an edge): its row and
// column levels, and the pairs in it.
struct SchurComponent {
  std::vector<unsigned> rows;
  std::vector<unsigned> cols;
  std::vector<std::size_t> pairs;
};
std::vector<SchurComponent> schurComponents(unsigned levels, std::span<const unsigned> rows,
                                            std::span<const unsigned> cols);

// v rounded down to a multiple of 2^−bits, and at least that: positive stays positive.
math::Rational roundedDown(const math::Rational &v, std::uint64_t bits);
// v scaled to a largest entry of 1, entries rounded down to 2^−bits.
RVec normalizedTo(const RVec &v, std::uint64_t bits);

// The null vector of m − σ²·I, scaled to be positive; nullopt where its null space is not one line, or the line is not
// positive.
std::optional<RVec> perronVector(RMat m, const math::Rational &square);

} // namespace marble::select
