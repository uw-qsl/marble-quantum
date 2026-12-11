#pragma once

// The polynomials a comprehension's brackets canonicalize to (EntryTerms.cpp): affine in the rows' and
// columns' variables, and with the index tables' entries at literal indices folded in.

#include <map>

#include "Certify/EntryExpand.h"
#include "Certify/Failures.h"

namespace marble::certify {

// A polynomial linear in the rows' and columns' variables: Σ coefficient·variable + rest, rest reading none.
struct Affine {
  std::map<VarKey, math::Rational> coefficients;
  math::PolyId rest;
};

// p as such, none of the variables under an operation or in a product with another symbol; none otherwise.
std::optional<Affine> affine(math::Context &ctx, Failures &failures, const normalize::Term &comp, math::PolyId p);

// p with each lookup of an index table at literal indices (a finite element's corner read through its table) replaced
// by its entry.
math::PolyId foldLookups(math::Context &ctx, Failures &failures, math::PolyId p);

} // namespace marble::certify
