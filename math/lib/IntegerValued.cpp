// Whether a sum f of terms over integer atoms is an integer at every integer value of its atoms (IntegerTerms.h).
// With D the coefficients' common denominator, D·f has integer coefficients, and f is integer-valued exactly when D·f
// is 0 mod D. Two exact tests check this, each with numbers of D's size; the cheaper is charged and run:
// - residues: D·f(x) mod D depends on x mod D only, so it is checked at each of the D^k residues of its k atoms;
// - the binomial basis: x^e is the sum over j of S(e, j) j! C(x, j) (S the Stirling numbers of the second kind), and f
//   is integer-valued exactly when its coefficients in the basis C(x1, j1) ... C(xk, jk) are integers: D times each is
//   0 mod D. Its rows cost e^2 products, and each term's entries a product per atom and a lookup of their key.
// All arithmetic is mod D, so every number stays at D's size, as the charges assume.

#include <algorithm>
#include <bit>
#include <limits>
#include <map>
#include <string_view>
#include <utility>
#include <vector>

#include "IntegerTerms.h"
#include "Metered.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {
namespace {

// S(e, j) j! mod d for j = 0, ..., e: the surjections of e onto j, by surj(e, j) = j (surj(e - 1, j) + surj(e - 1, j -
// 1)).
std::expected<std::vector<Integer>, Error> surjections(std::uint32_t e, const Integer &d, Meter &meter) {
  std::vector<Integer> row = {Integer(1)}; // e = 0
  for (std::uint32_t n = 1; n <= e; ++n) {
    std::vector<Integer> next(n + 1, Integer(0));
    for (std::uint32_t j = 1; j <= n; ++j) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      next[j] = Integer(static_cast<std::int64_t>(j)) * ((j < row.size() ? row[j] : Integer(0)) + row[j - 1]);
      fmpz_mod(next[j].raw(), next[j].raw(), d.raw());
    }
    row = std::move(next);
  }
  return row;
}

// D^k residues, each a pass over the terms with a modular power per atom: two products mod D a bit of the exponent.
SaturatingCount residue_ops(std::span<const IntegerTerm> terms, const Shape &shape) {
  SaturatingCount points(1);
  for (std::uint32_t i = 0; i < shape.unknowns; ++i) {
    points = points * count_of(shape.denominator);
  }
  SaturatingCount pass(0);
  for (const IntegerTerm &term : terms) {
    pass = pass + shape.product;
    for (const auto &[unknown, exponent] : term.unknowns) {
      pass = pass + (shape.product * (std::uint64_t{2} * std::bit_width(exponent)));
    }
  }
  return points * pass;
}

// The rows of each exponent once, e passes of e entries, each a product by j and a sum mod D; and each term's basis
// entries, each a product mod D per atom and its key found among the entries.
SaturatingCount binomial_ops(std::span<const IntegerTerm> terms, const Shape &shape) {
  ankerl::unordered_dense::set<std::uint32_t> rows;
  SaturatingCount ops(0);
  for (const IntegerTerm &term : terms) {
    SaturatingCount count(1);
    for (const auto &[unknown, exponent] : term.unknowns) {
      count = count * exponent;
      if (rows.insert(exponent).second) {
        ops = ops + (SaturatingCount(exponent) * exponent * shape.product);
      }
    }
    const SaturatingCount entry =
        (SaturatingCount(term.unknowns.size()) * (shape.product + kIdInsertOps)) + kTermPairOps;
    ops = ops + (count * entry);
  }
  return ops;
}

std::expected<bool, Error> residues_integral(std::span<const IntegerTerm> terms, const Shape &shape, Meter &meter) {
  const Integer &d = shape.denominator;
  std::vector<Integer> numerators; // D times each coefficient
  numerators.reserve(terms.size());
  for (const IntegerTerm &term : terms) {
    numerators.push_back(term.coefficient.numerator() * divexact(d, term.coefficient.denominator()));
  }
  std::vector<Integer> x(shape.unknowns, Integer(0));
  Integer sum;
  Integer value;
  Integer power;
  while (true) {
    sum = Integer(0);
    for (std::size_t t = 0; t < terms.size(); ++t) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      value = numerators[t];
      for (const auto &[unknown, exponent] : terms[t].unknowns) {
        MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
        fmpz_powm_ui(power.raw(), x[unknown].raw(), exponent, d.raw());
        fmpz_mul(value.raw(), value.raw(), power.raw());
        fmpz_mod(value.raw(), value.raw(), d.raw());
      }
      sum += value;
    }
    if (!divides(d, sum)) {
      return false;
    }
    std::size_t i = 0;
    for (; i < x.size() && (x[i] += Integer(1)) == d; ++i) {
      x[i] = Integer(0);
    }
    if (i == x.size()) {
      return true;
    }
  }
}

std::expected<bool, Error> binomial_integral(std::span<const IntegerTerm> terms, const Shape &shape, Meter &meter) {
  const Integer &d = shape.denominator;
  std::map<std::uint32_t, std::vector<Integer>> rows; // by exponent, each computed once; a node never moves
  ankerl::unordered_dense::map<std::vector<std::uint32_t>, Integer, KeyHash> basis; // D times each, mod D
  std::vector<std::pair<std::uint32_t, const std::vector<Integer> *>> factors;
  std::vector<std::uint32_t> j;
  std::vector<std::uint32_t> key;
  Integer entry;
  for (const IntegerTerm &term : terms) {
    factors.clear();
    for (const auto &[unknown, exponent] : term.unknowns) {
      auto [row, added] = rows.try_emplace(exponent);
      if (added) {
        MARBLE_ASSIGN_OR_RETURN(row->second, surjections(exponent, d, meter));
      }
      factors.emplace_back(unknown, &row->second);
    }
    marble::sort(factors); // by atom: one key whatever the order of the term's atoms
    const Integer numerator = term.coefficient.numerator() * divexact(d, term.coefficient.denominator());
    j.assign(factors.size(), 1); // C(x, 0) has no part in x^e for e >= 1
    key.assign(2 * factors.size(), 0);
    for (std::size_t i = 0; i < factors.size(); ++i) {
      key[2 * i] = factors[i].first;
    }
    while (true) {
      entry = numerator;
      for (std::size_t i = 0; i < factors.size(); ++i) {
        fmpz_mul(entry.raw(), entry.raw(), (*factors[i].second)[j[i]].raw());
        MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
        fmpz_mod(entry.raw(), entry.raw(), d.raw());
        key[2 * i + 1] = j[i];
      }
      Integer &sum = basis[key];
      sum += entry;
      fmpz_mod(sum.raw(), sum.raw(), d.raw());
      std::size_t i = 0;
      for (; i < factors.size() && ++j[i] >= factors[i].second->size(); ++i) {
        j[i] = 1;
      }
      if (i == factors.size()) {
        break;
      }
    }
  }
  return std::ranges::all_of(basis, [](const auto &at) { return at.second.is_zero(); });
}

} // namespace

Shape shape_of(std::span<const IntegerTerm> terms) {
  Shape out;
  for (const IntegerTerm &term : terms) {
    out.denominator = lcm(out.denominator, term.coefficient.denominator());
    for (const auto &[unknown, exponent] : term.unknowns) {
      out.unknowns = std::max(out.unknowns, unknown + 1);
    }
  }
  const std::uint64_t width = limbs(out.denominator.bits());
  out.product = product_ops(width, width) + (SaturatingCount(width) * kBuiltLimbOps);
  return out;
}

std::expected<bool, Error> exactly(std::span<const IntegerTerm> terms, const Shape &shape, Meter &meter) {
  const SaturatingCount residues = residue_ops(terms, shape);
  const SaturatingCount binomial = binomial_ops(terms, shape);
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(lesser(residues, binomial), "deciding an integer"));
  return residues.exceeds(binomial) ? binomial_integral(terms, shape, meter) : residues_integral(terms, shape, meter);
}

} // namespace marble::math::detail
