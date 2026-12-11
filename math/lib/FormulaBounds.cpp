// Upper bounds on what a formula's canonical form builds (FormulaBounds.h). Each operation is bounded by what
// Canonicalizer::compute makes of it, so no operation the canonical form opens up (a shift, div, conj, or a sum's
// binder) is mistaken for a single term.

#include "FormulaBounds.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "Cost.h"
#include "FormulaArena.h"
#include "Store.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math::detail {
namespace {

constexpr std::uint64_t kWordBits = 64;

// At one node: its value's terms, the bits of a number in it, the degree of a monomial (counts, exact below 2^128 and
// past every budget beyond, Budget.h), the nesting of its symbols (at most the formula's nodes), and whether it is a
// number (no variable, parameter, const or call in it).
struct Bound {
  SaturatingCount terms{1};
  SaturatingCount bits{1};
  SaturatingCount degree{0};
  std::uint64_t depth = 0;
  bool constant = false;
};

// b^k: 0^0 = 1, and past 2^128 within 128 products where b >= 2.
SaturatingCount to_the(SaturatingCount b, SaturatingCount k) {
  if (!b.exceeds(1)) {
    return !b.exceeds(0) && k.exceeds(0) ? SaturatingCount(0) : SaturatingCount(1);
  }
  SaturatingCount out(1);
  for (std::uint64_t i = 0; k.exceeds(i) && i < 2 * kWordBits; ++i) {
    out = out * b;
  }
  return out;
}
// The largest value a number of `bits` bits has: an exponent's or a shift's, 2^bits − 1.
SaturatingCount most(const Bound &b) {
  const std::optional<std::uint64_t> bits = b.bits.atMost(2 * kWordBits);
  if (!bits.has_value()) {
    return SaturatingCount::pastAnyBudget();
  }
  const auto ones = [](std::uint64_t n) { return n == kWordBits ? ~std::uint64_t{0} : (std::uint64_t{1} << n) - 1; };
  if (*bits <= kWordBits) {
    return SaturatingCount(ones(*bits));
  }
  constexpr std::uint64_t kHalfWord = std::uint64_t{1} << 32U;
  return (SaturatingCount(ones(*bits - kWordBits)) * kHalfWord * kHalfWord) + ones(kWordBits);
}
// A symbol over the arguments: one term of degree 1, nested one deeper.
Bound symbol(std::uint64_t depth) {
  return Bound{
      .terms = SaturatingCount(1), .bits = SaturatingCount(1), .degree = SaturatingCount(1), .depth = depth + 1};
}

class Bounds {
public:
  explicit Bounds(const Formulas &formulas) : formulas_(formulas) {}
  Bound largest(ExprId e) {
    of(e);
    return largest_;
  }

private:
  Bound of(ExprId e) {
    using Frame = TraversalFrame<ExprId, Bound>;
    return Frame::run(e, [this](ExprId value) -> Frame {
      if (const auto found = memo_.find(value.value()); found != memo_.end()) {
        co_return found->second;
      }
      const Formula &f = formulas_.arena().at(value).formula; // the arena never moves what it holds
      std::vector<Bound> args;
      args.reserve(f.args.size());
      for (const ExprId a : f.args) {
        args.push_back(co_await a);
      }
      std::vector<Bound> shape;
      shape.reserve(f.shape.size());
      for (const ExprId extent : f.shape) {
        shape.push_back(co_await extent);
      }
      const Bound out = bound(f, args, shape);
      largest_ = Bound{.terms = greater(largest_.terms, out.terms),
                       .bits = greater(largest_.bits, out.bits),
                       .degree = greater(largest_.degree, out.degree),
                       .depth = std::max(largest_.depth, out.depth)};
      co_return memo_.try_emplace(value.value(), out).first->second;
    });
  }

  // k of a power: a literal's magnitude exactly, a number's at most, none for an exponent that reads a variable (an
  // atom pow(b, e), a Laurent power, or (−1)^e split by e's terms: one term each).
  [[nodiscard]] std::optional<SaturatingCount> exponent(ExprId e, const Bound &b) const {
    const Formula &literal = formulas_.arena().at(e).formula;
    if (literal.op == FormulaOp::integer) {
      return count_of(literal.number.numerator());
    }
    return b.constant ? std::optional(most(b)) : std::nullopt;
  }

  [[nodiscard]] Bound bound(const Formula &f, std::span<const Bound> args, std::span<const Bound> shape) const {
    std::uint64_t depth = 0;
    for (const Bound &a : args) {
      depth = std::max(depth, a.depth);
    }
    const bool constant = !args.empty() && std::ranges::all_of(args, &Bound::constant);
    const auto widest = [&](SaturatingCount (*field)(const Bound &)) {
      SaturatingCount out(0);
      for (const Bound &a : args) {
        out = greater(out, field(a));
      }
      return out;
    };
    const SaturatingCount bits = widest([](const Bound &a) { return a.bits; });
    const SaturatingCount degree = widest([](const Bound &a) { return a.degree; });
    switch (f.op) {
    case FormulaOp::integer:
    case FormulaOp::rational:
      return Bound{.bits = SaturatingCount(f.number.numerator_bits() + f.number.denominator_bits() - 1), // in memory
                   .constant = true};
    case FormulaOp::variable:
    case FormulaOp::param:
    case FormulaOp::constant:
    case FormulaOp::im:
    case FormulaOp::pi:
      return Bound{.degree = SaturatingCount(1)};
    case FormulaOp::add:
    case FormulaOp::sub:
    case FormulaOp::neg: { // the terms add; a sum of n numbers has at most bit_width(n) more bits
      SaturatingCount terms(0);
      for (const Bound &a : args) {
        terms = terms + a.terms;
      }
      return Bound{.terms = terms,
                   .bits = bits + std::bit_width(args.size()),
                   .degree = degree,
                   .depth = depth,
                   .constant = constant};
    }
    case FormulaOp::mul: {
      Bound out{.bits = SaturatingCount(0), .depth = depth, .constant = constant};
      for (const Bound &a : args) {
        out.terms = out.terms * a.terms;
        out.bits = out.bits + a.bits;
        out.degree = out.degree + a.degree;
      }
      return out;
    }
    case FormulaOp::quotient: // a times the inverse of b: one term, a number's inverse or an atom
      return Bound{.terms = args[0].terms,
                   .bits = args[0].bits + args[1].bits,
                   .degree = args[0].degree + (args[1].constant ? 0 : 1),
                   .depth = args[1].constant ? depth : depth + 1,
                   .constant = constant};
    case FormulaOp::div:
    case FormulaOp::shr: // an exact quotient keeps the dividend's terms, c / m their coefficients; else an atom
      return Bound{.terms = args[0].terms,
                   .bits = args[0].bits + (f.op == FormulaOp::div ? args[1].bits
                                           : args[1].constant     ? most(args[1])
                                                                  : SaturatingCount(1)),
                   .degree = greater(degree, SaturatingCount(1)),
                   .depth = depth + 1,
                   .constant = constant};
    case FormulaOp::shl: // x · 2^k: a constant k adds its value's bits, a variable one a Laurent factor
      return Bound{.terms = args[0].terms,
                   .bits = args[0].bits + (args[1].constant ? most(args[1]) : SaturatingCount(1)),
                   .degree = args[0].degree + (args[1].constant ? 0 : 1),
                   .depth = depth + 1,
                   .constant = constant};
    case FormulaOp::bit_and:
    case FormulaOp::parity: // an atom, or a number no wider than its arguments
      return Bound{.bits = bits, .degree = SaturatingCount(1), .depth = depth + 1, .constant = constant};
    case FormulaOp::mod: // a − b·(a div b)
      return Bound{.terms = args[0].terms + (args[1].terms * args[0].terms),
                   .bits = args[0].bits + args[1].bits + 1,
                   .degree = args[0].degree + args[1].degree,
                   .depth = depth + 1,
                   .constant = constant};
    case FormulaOp::bit_xor: // a + b − 2·(a & b)
      return Bound{.terms = args[0].terms + args[1].terms + 1,
                   .bits = bits + 2,
                   .degree = degree,
                   .depth = depth + 1,
                   .constant = constant};
    case FormulaOp::pow: {
      const std::optional<SaturatingCount> k = exponent(f.args[1], args[1]);
      if (!k.has_value()) {
        return symbol(depth);
      }
      return Bound{.terms = to_the(args[0].terms, *k),
                   .bits = args[0].bits * *k,
                   .degree = args[0].degree * *k,
                   .depth = depth,
                   .constant = args[0].constant};
    }
    case FormulaOp::conj: // term by term
      return Bound{.terms = args[0].terms, .bits = args[0].bits, .degree = args[0].degree, .depth = depth + 1};
    case FormulaOp::exp:
    case FormulaOp::phase: { // of a sum, the product of each term's: one term of as many factors
      Bound out = symbol(depth);
      out.degree = greater(SaturatingCount(1), args[0].terms);
      return out;
    }
    case FormulaOp::log:
    case FormulaOp::sqrt:
    case FormulaOp::lookup:
    case FormulaOp::scalar_lookup:
    case FormulaOp::eq: // on tuples, the product of the components' brackets: one term
    case FormulaOp::lt:
      return symbol(depth);
    case FormulaOp::le:
    case FormulaOp::ne:
    case FormulaOp::gt:
    case FormulaOp::ge: { // 1 − [the converse]
      Bound out = symbol(depth);
      out.terms = SaturatingCount(2);
      return out;
    }
    case FormulaOp::logical_not: { // 1 − [a]
      Bound out = symbol(depth);
      out.terms = args[0].terms + 1;
      return out;
    }
    case FormulaOp::logical_and: { // [a]·[b]
      Bound out = symbol(depth);
      out.terms = args[0].terms * args[1].terms;
      out.degree = args[0].degree + args[1].degree;
      return out;
    }
    case FormulaOp::logical_or: { // [a] + [b] − [a]·[b]
      Bound out = symbol(depth);
      out.terms = args[0].terms + args[1].terms + (args[0].terms * args[1].terms);
      out.degree = args[0].degree + args[1].degree;
      return out;
    }
    case FormulaOp::conditional: // [c]·x + y − [c]·y
      return Bound{.terms = (args[0].terms * args[1].terms) + ((args[0].terms + 1) * args[2].terms),
                   .bits = bits + 2,
                   .degree = degree + args[0].degree,
                   .depth = depth + 1};
    case FormulaOp::tuple: // read by its components
      return Bound{.terms = widest([](const Bound &a) { return a.terms; }),
                   .bits = bits,
                   .degree = degree,
                   .depth = depth,
                   .constant = constant};
    case FormulaOp::project:
      return args[0];
    case FormulaOp::sum: { // linear in its body: each term summed, a term free of the binder times the extent
      Bound out{.terms = args[0].terms, .bits = args[0].bits, .degree = args[0].degree, .depth = depth + 1};
      for (const Bound &e : shape) {
        out.bits = out.bits + e.bits;
        out.degree = out.degree + e.degree;
      }
      return out;
    }
    case FormulaOp::prod: { // an atom, or a number: a constant body to the extent's power
      Bound out = symbol(depth);
      if (args[0].constant && std::ranges::all_of(shape, &Bound::constant)) {
        SaturatingCount count(1);
        for (const Bound &e : shape) {
          count = count * most(e);
        }
        out = Bound{.bits = args[0].bits * count, .constant = true};
      }
      return out;
    }
    }
    return symbol(depth); // NOLINT: every operation is handled above (-Wswitch-enum); the compilers want a return
  }

  const Formulas &formulas_;
  ankerl::unordered_dense::map<std::uint32_t, Bound> memo_;
  Bound largest_;
};

} // namespace

bool canonical_within(const Formulas &formulas, ExprId e, SaturatingCount nodes, const Budget &budget) {
  const Bound b = Bounds(formulas).largest(e);
  return !b.terms.exceeds(lesser(nodes, SaturatingCount(budget.value_size))) &&
         !b.bits.exceeds(lesser(nodes * kWordBits, SaturatingCount(budget.number_bits))) &&
         !b.degree.exceeds(kMaxExponent) && b.depth <= kMaxDepth;
}

} // namespace marble::math::detail
