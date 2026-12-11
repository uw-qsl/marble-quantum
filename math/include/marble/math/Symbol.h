#pragma once

// Symbols, the variables of polynomials, and the parts of a polynomial: factors and terms.
// All are value types with one field list each.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

#include "marble/math/Ids.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"
#include "marble/math/Sort.h"

namespace marble::math {

// The order of the enumerators is the canonical order of kinds: param < var < power < opaque.
enum class SymbolKind : std::uint8_t { param, var, power, opaque };

// The operations of opaque symbols. Their canonical order is that of their names, not of the enumerators. The
// index operations come first, floor(s) among them (the integer floor(Re s) of a number that is no fraction over a
// constant); the scalar ones are the atoms of scalar formulas' canonical forms (Canonical.h), which are never folded
// or evaluated here: value[a]() a const, im(), pi(), exp, log, sqrt, conj,
// inv (1/s, with 1/0 = 0), eq(d) the bracket [d = 0], lt(d) the bracket [Re d < 0], slookup[t] a scalar table, and
// spow(s, e) the power s^e, principal where e is no integer.
enum class OpaqueOp : std::uint8_t {
  mod,
  div,
  xor_,
  and_,
  shr,
  shl,
  parity,
  floor,
  lookup,
  isum,
  iprod,
  pow,
  value,
  im,
  pi,
  exp,
  log,
  sqrt,
  conj,
  inv,
  eq,
  lt,
  slookup,
  spow,
};
// isum and iprod bind a variable (args = {extent..., body}), over an index or a scalar body.
constexpr bool is_binder(OpaqueOp op) { return op == OpaqueOp::isum || op == OpaqueOp::iprod; }
constexpr bool is_scalar(OpaqueOp op) { return op >= OpaqueOp::value; }
// lookup, slookup and value name a table or a const.
constexpr bool is_named(OpaqueOp op) {
  return op == OpaqueOp::lookup || op == OpaqueOp::slookup || op == OpaqueOp::value;
}
// The sort of an operation's i-th argument: index for an index operation but floor and for a scalar table's indices
// (integers by their sort); scalar for floor's, a bracket's difference, spow's exponent (numbers, read as integers
// where they are) and the rest of the scalar operations. The reader reads an argument in it, and Context::opaque
// requires an index one.
constexpr Sort argument_sort(OpaqueOp op, std::size_t i) {
  (void)i;
  const bool scalar = op == OpaqueOp::floor || (is_scalar(op) && op != OpaqueOp::slookup);
  return scalar ? Sort::scalar : Sort::index;
}

// The operation's name in the text form: "mod", "div", "xor", "and", "shr", "shl", "parity", "lookup", "isum",
// "iprod", "pow", and the scalar ones' as above.
std::string_view name(OpaqueOp op);
std::optional<OpaqueOp> opaque_op(std::string_view name);

// A symbol. Which fields are used depends on the kind; the others keep their defaults.
//   param:  name.
//   var:    name and path (1-based component indices). A name that is a decimal, such as "1", is a bound variable:
//           the de Bruijn index of the isum or iprod that binds it, 1 for the innermost.
//   power:  a prime base in `prime`, or a parameter base named in `name`; args = {exponent}, a polynomial in
//           parameters.
//   opaque: op, and args. A lookup names its table in `name`; isum and iprod have args = {extent..., body}.
struct Symbol {
  SymbolKind kind = SymbolKind::param;
  std::string name;
  std::vector<std::uint32_t> path;
  Integer prime;
  OpaqueOp op = OpaqueOp::mod;
  std::vector<PolyId> args;

  [[nodiscard]] auto fields() const { return std::tie(kind, name, path, prime, op, args); }
  friend bool operator==(const Symbol &a, const Symbol &b) { return a.fields() == b.fields(); }
};

// One factor of a monomial: symbol^exponent, exponent >= 1.
struct Factor {
  SymbolId symbol;
  std::uint32_t exponent = 1;

  [[nodiscard]] auto fields() const { return std::tie(symbol, exponent); }
  friend bool operator==(const Factor &a, const Factor &b) { return a.fields() == b.fields(); }
};

// One term of a polynomial: a nonzero coefficient times a monomial.
struct Term {
  Rational coefficient;
  MonomialId monomial;

  [[nodiscard]] auto fields() const { return std::tie(coefficient, monomial); }
  friend bool operator==(const Term &a, const Term &b) { return a.fields() == b.fields(); }
};

// The base of a power symbol: an integer literal c >= 1, or a parameter.
using PowerBase = std::variant<Integer, SymbolId>;

} // namespace marble::math
