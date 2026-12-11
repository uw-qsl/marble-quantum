#pragma once

// A vector on a matrix's columns, pushed through products of matrices:
// a product pushes x through its right child: a sum of pieces, each a tensor product over the shape's
// components of an interval profile (a large component: taper(i)·e^(2πi·turn·i) for lower ≤ i < upper) or a basis
// vector (a small component of constant extent: all of the vector at one value). The product of two matrices of a
// finite element's assembly, G·D·Gᵀ, pushes the stripe through Gᵀ (four pieces, one per corner), D (the element's
// stiffness on the corners) and G (the pieces sum on the nodes).

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "Certify/EntryExpand.h"
#include "Certify/PolySums.h"
#include "Certify/Thresholds.h"
#include "marble/math/ExactExpr.h"

namespace marble::certify {

// The components of constant extent up to this are small: their values are enumerated, each a separate reading (a
// finite element's four or eight corners). The witness enters a push a tuple of its small components' values at a
// time where those tuples number at most this too: each is read against every tuple of a factor's rows (a
// Range 10 × Range 9 would read 90 × 90 a vector).
inline constexpr std::int64_t kSmallExtent = 16;

// The values of some components (small ones), by (is a row variable, component).
using Fixed = std::map<VarKey, std::int64_t>;

// Each component's extent where it is small (constant, from 1 to kSmallExtent), else 0.
std::vector<std::int64_t> smallComponents(const math::Context &ctx, const std::vector<math::PolyId> &extents);

struct Support {
  math::Rational turn;
  IndexPoly taper; // in the index
  math::PolyId lower;
  math::PolyId upper;
};

// One large component of a row profile out of a column's, through one factor of a term (CertifierApply.cpp).
struct Through {
  std::optional<Support> support; // none: the interval it lives on is empty and the term is 0
  math::XId factor;               // multiplies the piece's coefficient
};

struct Piece {
  math::XId coefficient;
  std::vector<std::optional<Support>> large; // by component; none for a small one
  std::vector<std::int64_t> small;           // by component; the value of a small one (−1 for a large one)
};

struct Vector {
  std::vector<Piece> pieces;
  // From where every decision made on the way (an end the greatest of two, a shift that does not wrap, a character
  // that is periodic on the modulus) holds.
  Thresholds from;
};

// The same piece's identity, for merging like pieces.
std::string key(const Piece &p);
// The same vector's identity: its pieces' with their coefficients, and its thresholds.
std::string key(const Vector &v);

// Pieces of one identity added (their coefficients summed), in the order of their first appearance.
void merge(math::ExactExprs &x, Vector &v);

} // namespace marble::certify
