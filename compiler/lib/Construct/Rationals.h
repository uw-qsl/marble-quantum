#pragma once

// Exact linear algebra over Q on the small vectors that compression and symmetry compute with (Compression.h,
// Symmetry.h), the values of a parameter-free register: an orthogonal list built by Gram–Schmidt without square roots,
// each vector kept unnormalized beside its squared norm. The elimination is fraction-free, on integer vectors with one
// gcd per vector per step, so its numbers grow with the minors of the input rather than with the ratios of its Gram
// determinants.

#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Rational.h"

namespace marble::construct {

using RVector = std::vector<math::Rational>;
using RMatrix = std::vector<RVector>;
using IVector = std::vector<math::Integer>;

// a·v, its zero entries skipped.
RVector multiply(const RMatrix &a, const RVector &v);
// The most bits of an entry, its numerator's and denominator's (at least 1).
std::uint64_t bitsOf(const RVector &v);

// Mutually orthogonal nonzero vectors and their squared norms.
struct Orthogonal {
  std::vector<RVector> g;
  std::vector<math::Rational> norm2;
  // g[k] = rho·p, p the primitive integer vector in its direction and q = ⟨p, p⟩: what the elimination reads, filled
  // on demand for the vectors appended to `g` without it (the lists merged by a caller).
  struct Primitive {
    IVector p;
    math::Rational rho;
    math::Integer q;
    std::uint64_t bits = 0; // of p's largest entry
  };
  mutable std::vector<Primitive> primitive;
};

// v against o's vectors: its coefficients μ_k = ⟨v, g_k⟩/⟨g_k, g_k⟩ and the residual v − Σ μ_k g_k, as the vector
// ρ·p (p primitive) when nonzero.
struct Reduction {
  RVector mu;
  bool dependent = true; // the residual is 0
  Orthogonal::Primitive residual;
};
// Each step's work is charged to `ctx`'s meter in force before it runs, at the step's own sizes: scaling v in (L gcds
// for its denominators' lcm, L products, L gcds for its content), then for each of o's vectors the inner product (by
// math::inner_product, which charges its products by their sizes) and, where the residual changes, the update's 2L
// products, its content's L gcds and L exact divisions, and the residual's norm (math::inner_product). nullopt where
// the meter refuses a step, before its arithmetic.
std::optional<Reduction> reduce(const Orthogonal &o, const RVector &v, const math::Context &ctx,
                                std::string_view what = {});
// The residual appended to o; false where the meter refuses the primitives o's merged vectors lack (o's vectors as
// they were).
bool append(Orthogonal &o, Reduction &&r, const math::Context &ctx, std::string_view what = {});

enum class Extended : std::uint8_t { added, dependent, refused };
// v less its projections on o's vectors, appended to o when nonzero. `span` is the dimension of the space v lies in
// (its sector's): once o holds that many, v is dependent at no work (a full sector, or a matrix of full rank, takes no
// further elimination). Charged as reduce: refused where the meter refuses a step.
Extended extend(Orthogonal &o, const RVector &v, const math::Context &ctx,
                std::size_t span = std::numeric_limits<std::size_t>::max(), std::string_view what = {});

} // namespace marble::construct
