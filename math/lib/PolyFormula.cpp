// A polynomial as a formula (Canonical.h, formula_of): canonical's converse, for a value the rules build from an
// answer, such as a range's end that becomes a shape's size in index-map extraction.

#include "marble/math/TraversalFrame.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "FormulaArena.h"
#include "Predicates.h"
#include "Store.h"
#include "marble/math/Canonical.h"

namespace marble::math {
namespace {

// The formula operation of each opaque atom, the binders' and the named ones' aside.
std::optional<FormulaOp> operation(OpaqueOp op) {
  switch (op) {
  case OpaqueOp::mod:
    return FormulaOp::mod;
  case OpaqueOp::div:
    return FormulaOp::div;
  case OpaqueOp::xor_:
    return FormulaOp::bit_xor;
  case OpaqueOp::and_:
    return FormulaOp::bit_and;
  case OpaqueOp::shr:
    return FormulaOp::shr;
  case OpaqueOp::shl:
    return FormulaOp::shl;
  case OpaqueOp::parity:
    return FormulaOp::parity;
  case OpaqueOp::pow:
  case OpaqueOp::spow:
    return FormulaOp::pow;
  case OpaqueOp::im:
    return FormulaOp::im;
  case OpaqueOp::pi:
    return FormulaOp::pi;
  case OpaqueOp::exp:
    return FormulaOp::exp;
  case OpaqueOp::log:
    return FormulaOp::log;
  case OpaqueOp::sqrt:
    return FormulaOp::sqrt;
  case OpaqueOp::conj:
    return FormulaOp::conj;
  case OpaqueOp::eq:
    return FormulaOp::eq;
  case OpaqueOp::lt:
    return FormulaOp::lt;
  case OpaqueOp::lookup:
    return FormulaOp::lookup;
  case OpaqueOp::slookup:
    return FormulaOp::scalar_lookup;
  case OpaqueOp::value:
    return FormulaOp::constant;
  case OpaqueOp::isum:
    return FormulaOp::sum;
  case OpaqueOp::iprod:
    return FormulaOp::prod;
  case OpaqueOp::inv:
  case OpaqueOp::floor:
    return std::nullopt; // 1 / a, a div 1
  }
  return std::nullopt; // a value outside the enumerators
}

class Writer {
public:
  Writer(const Context &ctx, Formulas &formulas, const Budget &budget)
      : ctx_(ctx), formulas_(formulas), budget_(budget) {}

  // Whether a polynomial's formula must have its sort: a scalar power's base and the formula written, but not a number
  // operand (exp's, sqrt's, 1/x's), whose sort decides nothing.
  enum class Sorted : bool { no, yes };
  // How a polynomial's first coefficient is written: as it comes, or as a decimal (2.0 * N, the scalar 2N).
  enum class First : bool { asItComes, decimal };

  // p as a formula, of p's sort where `sorted`. A scalar polynomial whose terms are all index-sorted (the scalar 2N)
  // then writes its first coefficient as a decimal, 2.0 * N, since 2 * N is an index and N^(-1) is then not 1/N.
  // Where p is a number operand (exp's, sqrt's, 1/x's) the sort decides nothing, and it is written as it comes.
  std::expected<ExprId, Error> poly(PolyId p, Sorted sorted = Sorted::yes) {
    return Traversal<std::expected<ExprId, Error>>::run([&] { return polyFrame(p, sorted); });
  }

  Traversal<std::expected<ExprId, Error>> polyFrame(PolyId p, Sorted sorted = Sorted::yes) {
    const std::uint64_t key = (std::uint64_t{p.value()} << 1U) | std::uint64_t{sorted == Sorted::yes};
    if (const auto found = polys_.find(key); found != polys_.end()) {
      co_return ExprId(found->second);
    }
    std::expected<ExprId, Error> out = (co_await visit(&Writer::writtenFrame, this, p, First::asItComes));
    if (sorted == Sorted::yes && out.has_value() && ctx_.sort(p) == Sort::scalar &&
        sort(formulas_, *out) == Sort::index) {
      out = (co_await visit(&Writer::writtenFrame, this, p, First::decimal));
    }
    if (out.has_value()) {
      polys_.emplace(key, out->value());
    }
    co_return out;
  }

private:
  Traversal<std::expected<ExprId, Error>> writtenFrame(PolyId p, First first) {
    const bool decimal = first == First::decimal;
    const bool index = ctx_.sort(p) == Sort::index;
    const Integer d = index ? ctx_.content(p).denominator() : Integer(1); // integer-valued: an exact div by d
    std::vector<ExprId> summands;
    // The terms of a negative coefficient subtracted where another is positive, p - t rather than p + -1 * t, as the
    // front end reads a size (an extent index-map extraction writes, d^L + d^(L - 1) - d). All of them at once,
    // p - (t1 + t2), since a subtraction for each would nest as deep as there are terms.
    std::vector<ExprId> subtracted;
    const bool positive = std::ranges::any_of(ctx_.terms(p), [](const Term &t) { return t.coefficient.sign() > 0; });
    for (const Term &term : ctx_.terms(p)) {
      std::vector<ExprId> factors;
      const Rational c = term.coefficient * Rational(d);
      const bool negative = positive && c.sign() < 0;
      const Rational magnitude = negative ? -c : c;
      if (decimal && &term == &ctx_.terms(p).front()) {
        MARBLE_CO_TRY(number, make(Formula{.op = FormulaOp::rational, .number = magnitude}));
        factors.push_back(number);
      } else if (magnitude != Rational(1) || ctx_.factors(term.monomial).empty()) {
        MARBLE_CO_TRY(number, constant(magnitude));
        factors.push_back(number);
      }
      for (const Factor &f : ctx_.factors(term.monomial)) {
        MARBLE_CO_TRY(base, index ? (co_await visit(&Writer::symbolFrame, this, f.symbol))
                                  : (co_await visit(&Writer::scalarSymbolFrame, this, f.symbol)));
        if (f.exponent == 1) {
          factors.push_back(base);
          continue;
        }
        MARBLE_CO_TRY(k, make(Formula{.op = FormulaOp::integer, .number = Rational(Integer(f.exponent))}));
        MARBLE_CO_TRY(power, make(Formula{.op = FormulaOp::pow, .args = {base, k}}));
        factors.push_back(power);
      }
      MARBLE_CO_TRY(product, joined(FormulaOp::mul, std::move(factors)));
      (negative ? subtracted : summands).push_back(product);
    }
    if (summands.empty()) { // 0, the scalar 0.0
      MARBLE_CO_ASSIGN_OR_RETURN(summands.emplace_back(),
                                 make(Formula{.op = decimal ? FormulaOp::rational : FormulaOp::integer}));
    }
    MARBLE_CO_TRY(added, joined(FormulaOp::add, std::move(summands)));
    ExprId out = added;
    if (!subtracted.empty()) {
      MARBLE_CO_TRY(taken, joined(FormulaOp::add, std::move(subtracted)));
      MARBLE_CO_ASSIGN_OR_RETURN(out, make(Formula{.op = FormulaOp::sub, .args = {added, taken}}));
    }
    if (d != Integer(1)) {
      MARBLE_CO_TRY(divisor, make(Formula{.op = FormulaOp::integer, .number = Rational(d)}));
      MARBLE_CO_ASSIGN_OR_RETURN(out, make(Formula{.op = FormulaOp::div, .args = {out, divisor}}));
    }
    co_return out;
  }

  std::expected<ExprId, Error> make(Formula f) { return formula(formulas_, std::move(f), budget_); }

  std::expected<ExprId, Error> joined(FormulaOp op, std::vector<ExprId> args) {
    return args.size() == 1 ? std::expected<ExprId, Error>(args.front())
                            : make(Formula{.op = op, .args = std::move(args)});
  }

  // An integer literal, or a quotient of two for a fraction (a decimal literal needs a finite expansion).
  std::expected<ExprId, Error> constant(const Rational &c) {
    if (c.is_integer()) {
      return make(Formula{.op = FormulaOp::integer, .number = c});
    }
    MARBLE_TRY(num, make(Formula{.op = FormulaOp::integer, .number = Rational(c.numerator())}));
    MARBLE_TRY(den, make(Formula{.op = FormulaOp::integer, .number = Rational(c.denominator())}));
    return make(Formula{.op = FormulaOp::quotient, .args = {num, den}});
  }

  // A symbol of a scalar polynomial. A power symbol is the Laurent power, which the index power ^ is only where its
  // exponent is >= 0 (below 0 it is a fraction, the number power's); else it is the scalar power of a
  // scalar base, 2.0 ^ (-1 * N) for 2^-N and (1.0 * d) ^ e.
  Traversal<std::expected<ExprId, Error>> scalarSymbolFrame(SymbolId s) {
    const Symbol &data = ctx_.data(s);
    if (data.kind != SymbolKind::power || detail::trivially_nonneg(ctx_, data.args.front())) {
      co_return (co_await visit(&Writer::symbolFrame, this, s));
    }
    if (const auto found = laurents_.find(s.value()); found != laurents_.end()) {
      co_return ExprId(found->second);
    }
    const auto scalar_base = [&]() -> std::expected<ExprId, Error> {
      if (data.name.empty()) {
        return make(Formula{.op = FormulaOp::rational, .number = Rational(data.prime)});
      }
      MARBLE_TRY(one, make(Formula{.op = FormulaOp::rational, .number = Rational(1)}));
      MARBLE_TRY(name, make(Formula{.op = FormulaOp::param, .name = data.name}));
      return make(Formula{.op = FormulaOp::mul, .args = {one, name}});
    };
    MARBLE_CO_TRY(base, scalar_base());
    MARBLE_CO_TRY(exponent, (co_await visit(&Writer::polyFrame, this, data.args.front(), Sorted::yes)));
    MARBLE_CO_TRY(out, make(Formula{.op = FormulaOp::pow, .args = {base, exponent}}));
    laurents_.emplace(s.value(), out.value());
    co_return out;
  }

  Traversal<std::expected<ExprId, Error>> symbolFrame(SymbolId s) {
    if (const auto found = symbols_.find(s.value()); found != symbols_.end()) {
      co_return ExprId(found->second);
    }
    MARBLE_CO_TRY(out, (co_await visit(&Writer::buildFrame, this, ctx_.data(s))));
    symbols_.emplace(s.value(), out.value());
    co_return out;
  }

  Traversal<std::expected<ExprId, Error>> buildFrame(const Symbol &data) {
    switch (data.kind) {
    case SymbolKind::param:
      co_return make(Formula{.op = FormulaOp::param, .name = data.name});
    case SymbolKind::var: { // a bound one named by its de Bruijn index (Canonicalizer::variable)
      std::uint32_t bound = 0;
      const bool digits =
          !data.name.empty() && std::ranges::all_of(data.name, [](char c) { return c >= '0' && c <= '9'; });
      if (digits) {
        std::from_chars(data.name.data(), data.name.data() + data.name.size(), bound);
      }
      co_return make(Formula{
          .op = FormulaOp::variable, .name = digits ? std::string() : data.name, .bound = bound, .path = data.path});
    }
    case SymbolKind::power: {
      MARBLE_CO_TRY(base, data.name.empty() ? make(Formula{.op = FormulaOp::integer, .number = Rational(data.prime)})
                                            : make(Formula{.op = FormulaOp::param, .name = data.name}));
      MARBLE_CO_TRY(exponent, (co_await visit(&Writer::polyFrame, this, data.args.front(), Sorted::yes)));
      co_return make(Formula{.op = FormulaOp::pow, .args = {base, exponent}});
    }
    case SymbolKind::opaque:
      break;
    }
    std::vector<ExprId> args;
    for (std::size_t i = 0; i < data.args.size(); ++i) { // a scalar power's base keeps its sort; the rest are numbers
      MARBLE_CO_TRY(a, (co_await visit(&Writer::polyFrame, this, data.args[i],
                                       data.op == OpaqueOp::spow && i == 0 ? Sorted::yes : Sorted::no)));
      args.push_back(a);
    }
    const std::optional<FormulaOp> op = operation(data.op);
    if (!op.has_value()) { // inv: 1 / a; floor: a div 1
      MARBLE_CO_TRY(one, make(Formula{.op = FormulaOp::integer, .number = Rational(1)}));
      co_return data.op == OpaqueOp::floor ? make(Formula{.op = FormulaOp::div, .args = {args.front(), one}})
                                           : make(Formula{.op = FormulaOp::quotient, .args = {one, args.front()}});
    }
    Formula f{.op = *op};
    if (data.op == OpaqueOp::eq || data.op == OpaqueOp::lt) { // [a = 0], [a < 0]
      MARBLE_CO_TRY(zero, make(Formula{.op = FormulaOp::integer, .number = Rational(0)}));
      args.push_back(zero);
    }
    if (is_binder(data.op)) { // its extents, then its body
      f.args = {args.back()};
      f.shape.assign(args.begin(), args.end() - 1);
    } else {
      f.args = std::move(args);
      f.name = is_named(data.op) ? data.name : std::string();
    }
    co_return make(std::move(f));
  }

  const Context &ctx_;
  Formulas &formulas_;
  const Budget &budget_;
  ankerl::unordered_dense::map<std::uint64_t, std::uint32_t> polys_; // by polynomial and poly()'s `sorted`
  ankerl::unordered_dense::map<std::uint32_t, std::uint32_t> symbols_;
  ankerl::unordered_dense::map<std::uint32_t, std::uint32_t> laurents_; // scalarSymbol's scalar powers
};

} // namespace

std::expected<ExprId, Error> formula_of(const Context &ctx, Formulas &formulas, PolyId p, const Budget &budget) {
  return Writer(ctx, formulas, budget).poly(p);
}

} // namespace marble::math
