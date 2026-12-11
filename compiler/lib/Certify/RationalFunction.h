#pragma once

// Exact expressions that are quotients of polynomials in one parameter, read as such: α and the
// bounds of the rational-function certificates (Tight.cpp, Ritz.cpp). A value is num/den with polynomials of the
// parameter (and of a power of 2 of it); the signs the reading used (a denominator positive, an absolute value's
// argument of one sign) are obligations the caller has decided on the box it claims.

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "Certify/Failures.h"
#include "Certify/Ring.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::certify {

// How fast a monomial grows in the one parameter: the exponent of 2 it carries, then the parameter's degree.
struct Weight {
  math::Rational power; // exact: a verdict of equal growth is never a rounding
  std::uint64_t degree = 0;
  friend bool operator==(const Weight &, const Weight &) = default;
  friend std::strong_ordering operator<=>(const Weight &a, const Weight &b) {
    if (!(a.power == b.power)) {
      return a.power < b.power ? std::strong_ordering::less : std::strong_ordering::greater;
    }
    return a.degree <=> b.degree;
  }
};

struct Fraction {
  math::PolyId num;
  math::PolyId den;        // positive where the obligations hold
  bool needsProof = false; // a denominator or modulus used a sign obligation
};

class FractionReader {
public:
  // A factored product is expanded only once across verdicts, when its reading needed no local sign obligations.
  using Products = llvm::DenseMap<std::uint32_t, Fraction>;

  FractionReader(math::ExactExprs &x, Failures &failures, Products *products = nullptr)
      : x_(x), ring_(x.context(), failures), ctx_(x.context()), products_(products) {}

  // e as a quotient of polynomials: numbers, sizes, sums, products, quotients, integer powers, and absolute values
  // (the sign of the dominant term), the consts already put in (ExactExprs::with_consts); none for another value. A
  // scalar with_consts left open reads a size (a table's entry 3 − 2n at w[0]: ExactExprs::fixed_formula), so it has
  // no one value and is none here; its value at a size is the math library's (ExactExprs::at), at that size only.
  // Each node is read once by a reader, whatever its parents (an expression is a DAG: ExactExprs hash-conses it), and
  // the reading is charged as it goes (readStep, charge), so that a search with an allowance stops where it is spent.
  std::optional<Fraction> read(math::XId e);
  // Whether reading either value needs sign questions before their polynomials are available.
  // A value outside the reader's vocabulary returns no answer. Read shared operands once.
  [[nodiscard]] std::optional<bool> signRequired(math::XId top, math::XId bottom) const;
  // read's step on the shared frames: exact expressions nested at any depth; a node read before, its reading.
  Traversal<std::optional<Fraction>> readStep(math::XId e);

  // The sign of p's dominant monomial, and that monomial: the one of greatest weight, where it is the only one of that
  // weight and every monomial reads one parameter.
  std::optional<int> eventualSign(math::PolyId p) const;
  std::optional<math::Term> dominant(math::PolyId p) const;
  std::optional<Weight> weight(const math::Term &t) const;

  [[nodiscard]] const std::string &param() const { return param_; }
  // The polynomials that must be ≥ 0 and > 0 for the reading to be the value (absolute values, quotients' divisors).
  [[nodiscard]] const std::vector<math::PolyId> &nonnegative() const { return nonnegative_; }
  [[nodiscard]] std::vector<math::PolyId> &positive() { return positive_; }
  [[nodiscard]] const std::vector<math::PolyId> &positive() const { return positive_; }

private:
  // readStep's reading of a node not read before
  Traversal<std::optional<Fraction>> readNodeStep(math::XId e);
  // The walk the Context makes of two operands before it multiplies or adds them, or before its memo answers (their
  // degrees, their embedding, the memo's key), charged as a look-up a term: the memo's answer charges nothing there.
  // False where the meter refuses it.
  [[nodiscard]] bool charge(math::PolyId a, math::PolyId b) const;
  std::optional<Fraction> multiplied(const Fraction &a, const Fraction &b);
  std::optional<Fraction> raised(const Fraction &base, std::uint32_t exponent);
  std::optional<Fraction> added(const Fraction &a, const Fraction &b);
  // a / b with b's numerator positive (both negated where its sign is negative), required > 0
  std::optional<Fraction> divided(const Fraction &a, const Fraction &b);

  math::ExactExprs &x_;
  Ring ring_;
  math::Context &ctx_;
  Products *products_;
  mutable std::string param_; // the one parameter the polynomials read, found by weight()
  std::unordered_map<std::uint32_t, std::optional<Fraction>> read_; // each node's reading, by its id
  std::vector<math::PolyId> nonnegative_;
  std::vector<math::PolyId> positive_;
};

// e at this compilation's consts as a polynomial in the parameters (a quotient whose denominator is a number); none
// for another value.
std::optional<math::PolyId> polynomialOf(math::ExactExprs &x, Failures &failures, math::XId e,
                                         const math::Names &names);

} // namespace marble::certify
