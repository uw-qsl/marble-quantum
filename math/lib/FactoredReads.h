#pragma once

// Which free variables a sum of products of sums reads, proved by degrees without expanding it (Reads.cpp's first
// question): ($y + ($x + N + 1) * ... * ($x + N + k)) reads x and y, in work linear in k.

#include "marble/math/Canonical.h"

namespace marble::math::detail {

class Canonicalizer;

// The free variables proved read, in no particular order, and whether one of them is read to a degree above one;
// none where the argument cannot decide (a written form it does not read, a factor outside an ordinary polynomial
// ring, or tied leading terms that cancel exactly), which the caller then reads from the canonical form.
struct FactoredAxes {
  std::vector<SymbolId> variables;
  bool readsAboveDegreeOne = false;
};
std::expected<std::optional<FactoredAxes>, Error> factored_reads(const Context &ctx, const Formulas &formulas,
                                                                 Canonicalizer &canonicalizer, ExprId expression);

// The free variables a sum of products reads, read off the factors its summands share, in work linear in them, where
// factored_reads does not apply (a factor that is no ordinary polynomial: a bracket, a sign, a phase, a power of a
// Value): [$row == 0] * (n + 17) * ... * (n + k + 16) + [$column == 1] * (n + 17) * ... * (n + k + 16) reads row and
// column, read off its 2 k + 2 factors, where its canonical form would be the expansion, about k^2 products. The sum
// is G R: G the product of the ordinary polynomials every summand has (with their multiplicities), R the sum of what
// is left of the summands, canonicalized on its own (small where G is most of each summand). It reads the free
// variables of R and those G reads, nothing where it is 0. None where no summand shares an ordinary factor with every
// other, or where a symbol of R can meet a symbol of G in a monomial (a power of a parameter G reads, an inverse of a
// symbol G reads); the caller then reads the canonical form.
struct SharedFactorReads {
  bool zero = false;
  PolyId rest;                     // R
  std::vector<SymbolId> variables; // the free variables G reads
};
std::expected<std::optional<SharedFactorReads>, Error>
shared_factor_reads(Context &ctx, const Formulas &formulas, Canonicalizer &canonicalizer, ExprId expression);

// A product read off groups of its factors that share nothing a product could rewrite, where no other reading applies
// (Reads.cpp's question before the canonical form, and canonical_zero's): ([$i == 0] + ... + [$i == k - 1]) * ([$j ==
// 0] + ... + [$j == k - 1]) reads i and j and is not zero, read off its two factors' 2 k terms, where its canonical
// form would be the expansion, k^2 terms. The factors' canonical forms are grouped by what a product of them could
// rewrite (FactoredReads.cpp says what, and why that is exact), each group multiplied out on its own: the work is the
// sum over the groups of their products' sizes, where the canonical form's is the product of every factor's size. The
// product is zero where a group's product is, else it reads exactly what the groups' products read. None where fewer
// than two groups read a symbol (the product is then one group's); the caller then reads the canonical form.
struct IndependentFactors {
  bool zero = false;
  std::vector<PolyId> groups; // each group's product, none of them zero
};
std::expected<std::optional<IndependentFactors>, Error>
independent_factors(Context &ctx, const Formulas &formulas, Canonicalizer &canonicalizer, ExprId expression);

} // namespace marble::math::detail
