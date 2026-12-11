// isum as a sum over a polytope (Polytope.h), for evaluate. A nest of binders whose extents are affine in the variables
// outside them, with a body built from polynomials and from mod, div and shifts of affine forms by constants, is a sum
// of polynomial weights over the integer points of polytopes:
// - each component x of a binder over Range(E) is a variable with 0 <= x <= E - 1 (an empty range is an empty
//   polytope, so no extent needs to be proven nonnegative);
// - each floor t = div(a, m) of an affine form a by a constant m != 0 is a variable with 0 <= a - m t <= m - 1 (for
//   m > 0; m + 1 <= a - m t <= 0 for m < 0), and mod(a, m) = a - m t; a shift by a constant c is a product with, or a
//   div by, 2^c;
// - a term of the body is a product, so its pieces are the products of its factors' pieces (a binder raised to a power
//   is that many independent copies), and a sum's pieces are its terms'.
// Anything else (a bitwise operation, pow or lookup of a variable, a floor of a non-affine form, a non-affine extent)
// is not in the class: nullopt, and the caller iterates. So is a polytope of more than kMaxDimensions dimensions: its
// vertices are found among the C(m, d) >= C(2d, d) sets of d of its m constraints, past every default budget beyond
// about d = 10. A piece's dimension is checked as it grows, so a lowering stops there: binders raised to powers inside
// one another would otherwise multiply its pieces' variables level by level before any polytope is summed.

#include <algorithm>
#include <format>
#include <limits>
#include <utility>

#include "Evaluator.h"
#include "Polytope.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {
namespace {

constexpr std::size_t kMaxDimensions = 12;

// p has integer coefficients and degree at most 1.
bool affine(const OpenPoly &p) {
  return p.degree() <= 1 && std::ranges::all_of(p.terms(), [](const auto &t) { return t.second.is_integer(); });
}

// A piece's dimension: two ranges per binder component, one variable per floor.
bool too_large(const std::vector<Lowered> &pieces) {
  return std::ranges::any_of(pieces,
                             [](const Lowered &p) { return p.ranges.size() / 2 + p.floors.size() > kMaxDimensions; });
}

std::vector<Lowered> one(Lowered piece) {
  std::vector<Lowered> out;
  out.push_back(std::move(piece));
  return out;
}

// Pieces over the same ranges are one piece, with the sum of their weights and all their floors' definitions: a sum
// of terms lowers to one piece whenever its terms range over no variable of their own (an affine argument of a floor,
// an extent).
std::vector<Lowered> merged(std::vector<Lowered> pieces) {
  std::vector<Lowered> out;
  for (Lowered &piece : pieces) {
    const auto same = std::ranges::find(out, piece.ranges, &Lowered::ranges);
    if (same == out.end()) {
      out.push_back(std::move(piece));
      continue;
    }
    same->weight += piece.weight;
    same->floors.insert(piece.floors.begin(), piece.floors.end());
  }
  return out;
}

// The one piece an affine argument or extent lowers to (no ranges of its own; floors allowed); nullopt otherwise.
std::optional<Lowered> single_affine(const std::optional<std::vector<Lowered>> &pieces) {
  if (!pieces.has_value() || pieces->size() != 1 || !pieces->front().ranges.empty() ||
      !affine(pieces->front().weight)) {
    return std::nullopt;
  }
  return pieces->front();
}

// p with the slot used[k] renamed k, for every slot p mentions.
OpenPoly renamed(const OpenPoly &p, const std::vector<std::size_t> &used) {
  OpenPoly out;
  for (const auto &[exponents, coefficient] : p.terms()) {
    OpenPoly::Exponents to(used.size());
    for (std::size_t k = 0; k < exponents.size(); ++k) {
      if (exponents[k] != 0) {
        to[static_cast<std::size_t>(std::ranges::lower_bound(used, k) - used.begin())] = exponents[k];
      }
    }
    out.add(std::move(to), coefficient);
  }
  return out;
}

} // namespace

std::expected<std::vector<Lowered>, Error> Evaluator::products(const std::vector<Lowered> &left,
                                                               const std::vector<Lowered> &right) {
  std::vector<Lowered> out;
  for (const Lowered &a : left) {
    for (const Lowered &b : right) {
      MARBLE_RETURN_IF_ERROR(meter_.spend(1 + a.ranges.size() + b.ranges.size(), "a sum's lowering"));
      MARBLE_TRY(weight, multiply(a.weight, b.weight, meter_));
      Lowered piece{.ranges = a.ranges, .floors = a.floors, .weight = weight};
      piece.ranges.insert(piece.ranges.end(), b.ranges.begin(), b.ranges.end());
      piece.floors.insert(b.floors.begin(), b.floors.end());
      out.push_back(std::move(piece));
    }
  }
  return out;
}

Traversal<std::expected<std::optional<std::vector<Lowered>>, Error>> Evaluator::lowerFrame(PolyId p) {
  if (!(co_await visit(&Evaluator::readsOpenPolyFrame, this, p, 0))) {
    MARBLE_CO_TRY(value, (co_await visit(&Evaluator::polyFrame, this, p)));
    co_return one(Lowered{.weight = OpenPoly(value)});
  }
  std::vector<Lowered> out;
  for (const Term &term : ctx_.terms(p)) {
    std::vector<Lowered> pieces{Lowered{.weight = OpenPoly(term.coefficient)}};
    for (const Factor &factor : ctx_.factors(term.monomial)) {
      if (!(co_await visit(&Evaluator::readsOpenSymbolFrame, this, factor.symbol, 0))) {
        MARBLE_CO_TRY(value, (co_await visit(&Evaluator::symbolFrame, this, factor.symbol)));
        MARBLE_CO_TRY(power, recorded_on(meter_, pow(value, factor.exponent, meter_.budget())));
        for (Lowered &piece : pieces) {
          piece.weight = piece.weight.scaled(power);
        }
        continue;
      }
      // A binder raised to a power is that many independent copies; any other factor is one value, raised.
      const Symbol &data = ctx_.data(factor.symbol);
      const bool binder = data.kind == SymbolKind::opaque && is_binder(data.op);
      for (std::uint32_t copy = 0; copy < (binder ? factor.exponent : 1); ++copy) {
        MARBLE_CO_TRY(lowered, (co_await visit(&Evaluator::lowerSymbolFrame, this, factor.symbol)));
        if (!lowered.has_value()) {
          co_return std::nullopt;
        }
        std::vector<Lowered> factor_pieces = *lowered;
        if (!binder && factor.exponent > 1) {
          for (Lowered &piece : factor_pieces) {
            MARBLE_CO_ASSIGN_OR_RETURN(piece.weight, raise(piece.weight, factor.exponent, meter_));
          }
        }
        MARBLE_CO_ASSIGN_OR_RETURN(pieces, products(pieces, factor_pieces));
        if (too_large(pieces)) {
          co_return std::nullopt;
        }
      }
    }
    out.insert(out.end(), pieces.begin(), pieces.end());
  }
  std::vector<Lowered> pieces = merged(std::move(out)); // merging unions the floors
  if (too_large(pieces)) {
    co_return std::nullopt;
  }
  co_return pieces;
}

Traversal<std::expected<std::optional<std::vector<Lowered>>, Error>> Evaluator::lowerSymbolFrame(SymbolId s) {
  const Symbol &data = ctx_.data(s);
  if (data.kind == SymbolKind::var) {
    MARBLE_CO_TRY(slot, (co_await visit(&Evaluator::openSymbolFrame, this, s))); // a component's slot
    if (!slot.has_value()) {
      co_return std::nullopt;
    }
    co_return one(Lowered{.weight = *slot});
  }
  if (data.kind != SymbolKind::opaque) {
    co_return internal_error("lower: only variables and opaque symbols read a summed variable");
  }
  switch (data.op) {
  case OpaqueOp::isum:
    co_return (co_await visit(&Evaluator::lowerBinderFrame, this, data));
  case OpaqueOp::mod:
  case OpaqueOp::div:
  case OpaqueOp::shr:
  case OpaqueOp::shl:
    break;
  case OpaqueOp::xor_:
  case OpaqueOp::and_:
  case OpaqueOp::parity:
  case OpaqueOp::floor:
  case OpaqueOp::pow:
  case OpaqueOp::lookup:
  case OpaqueOp::iprod:
  case OpaqueOp::value:
  case OpaqueOp::im:
  case OpaqueOp::pi:
  case OpaqueOp::exp:
  case OpaqueOp::log:
  case OpaqueOp::sqrt:
  case OpaqueOp::conj:
  case OpaqueOp::inv:
  case OpaqueOp::eq:
  case OpaqueOp::lt:
  case OpaqueOp::slookup:
  case OpaqueOp::spow:
    co_return std::nullopt;
  }
  // mod, div, shr or shl: an affine first argument, a constant second one.
  if ((co_await visit(&Evaluator::readsOpenPolyFrame, this, data.args[1], 0))) {
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(lowered_argument, (co_await visit(&Evaluator::lowerFrame, this, data.args[0])));
  std::optional<Lowered> piece = single_affine(lowered_argument); // with the constraints of the floors inside
  if (!piece.has_value()) {
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(amount, (co_await visit(&Evaluator::integerFrame, this, data.args[1])));
  Integer modulus = amount;
  if (data.op == OpaqueOp::shl || data.op == OpaqueOp::shr) {
    const bool left = (data.op == OpaqueOp::shl) == (amount.sign() >= 0);
    const std::optional<std::uint64_t> bits = abs(amount).as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
    if (!bits.has_value()) {
      co_return meter_.over("math.shift", "shift count", std::nullopt, std::numeric_limits<std::uint64_t>::max(),
                            std::format("a shift by {} exceeds the fixed shift count limit", amount.text()),
                            std::nullopt,
                            BudgetRemedy{.kind = BudgetRemedy::Kind::fixed,
                                         .limit = "shift count",
                                         .need = abs(amount).text(),
                                         .maximum = std::numeric_limits<std::uint64_t>::max()});
    }
    MARBLE_CO_TRY(power, recorded_on(meter_, pow(Integer(2), *bits, meter_.budget())));
    if (left) {
      piece->weight = piece->weight.scaled(Rational(power));
      co_return one(*std::move(piece));
    }
    modulus = power;
  }
  const bool quotient = data.op != OpaqueOp::mod;
  if (modulus.is_zero()) { // a div 0 = 0, a mod 0 = a
    if (quotient) {
      piece->weight = OpenPoly();
    }
    co_return one(*std::move(piece));
  }
  const std::size_t slot = next_slot_++;
  const OpenPoly t = OpenPoly::slot(slot);
  OpenPoly remainder = piece->weight; // a - m t
  remainder -= t.scaled(Rational(modulus));
  std::vector<OpenPoly> &definition = piece->floors[slot];
  if (modulus.sign() > 0) { // 0 <= a - m t <= m - 1
    definition.push_back(remainder.scaled(Rational(-1)));
    definition.push_back(remainder);
    definition.back() += OpenPoly(Rational(Integer(1) - modulus));
  } else { // m + 1 <= a - m t <= 0
    definition.push_back(remainder);
    definition.push_back(remainder.scaled(Rational(-1)));
    definition.back() += OpenPoly(Rational(modulus + Integer(1)));
  }
  piece->weight = quotient ? t : remainder;
  co_return one(*std::move(piece));
}

Traversal<std::expected<std::optional<std::vector<Lowered>>, Error>> Evaluator::lowerBinderFrame(const Symbol &data) {
  const std::size_t width = data.args.size() - 1;
  std::vector<Lowered> extents;
  for (std::size_t i = 0; i < width; ++i) {
    MARBLE_CO_TRY(extent, (co_await visit(&Evaluator::lowerFrame, this, data.args[i])));
    std::optional<Lowered> piece = single_affine(extent);
    if (!piece.has_value()) {
      co_return std::nullopt; // a non-affine extent: not a polytope
    }
    extents.push_back(*std::move(piece));
  }
  const std::size_t first = std::exchange(next_slot_, next_slot_ + width);
  binders_.push_back(Level{.first_slot = first, .width = width});
  std::expected<std::optional<std::vector<Lowered>>, Error> body =
      (co_await visit(&Evaluator::lowerFrame, this, data.args.back()));
  binders_.pop_back();
  if (!body.has_value() || !body->has_value()) {
    co_return body;
  }
  std::vector<Lowered> pieces = **std::move(body);
  for (Lowered &piece : pieces) {
    for (std::size_t i = 0; i < width; ++i) {
      const OpenPoly x = OpenPoly::slot(first + i);
      piece.floors.insert(extents[i].floors.begin(), extents[i].floors.end()); // the extent's floors
      piece.ranges.push_back(x.scaled(Rational(-1)));                          // -x <= 0
      OpenPoly below = x;                                                      // x - E + 1 <= 0
      below -= extents[i].weight;
      below += OpenPoly(Rational(1));
      piece.ranges.push_back(std::move(below));
    }
  }
  if (too_large(pieces)) {
    co_return std::nullopt;
  }
  co_return pieces;
}

// The sum of an isum at a numeric point as sums over polytopes; nullopt when it is not in the class.
Traversal<std::expected<std::optional<Rational>, Error>> Evaluator::polytopeSumFrame(const Symbol &data) {
  // A lowering numbers its slots from 0. A closed isum met on the way is evaluated, and may lower in its turn: the
  // counter is restored after it, so the two never share a slot.
  const std::size_t outer = std::exchange(next_slot_, 0);
  std::expected<std::optional<std::vector<Lowered>>, Error> lowering =
      (co_await visit(&Evaluator::lowerBinderFrame, this, data));
  next_slot_ = outer;
  MARBLE_CO_TRY(pieces, std::move(lowering));
  if (!pieces.has_value()) {
    co_return std::nullopt;
  }
  Rational out;
  for (const Lowered &piece : *pieces) {
    std::vector<OpenPoly> constraints = piece.ranges; // with the floors' definitions, as one set
    for (const auto &[slot, definition] : piece.floors) {
      constraints.insert(constraints.end(), definition.begin(), definition.end());
    }
    // The piece's own variables, numbered from 0: those its constraints or its weight mention.
    std::vector<std::size_t> used;
    const auto use = [&](const OpenPoly &p) {
      for (const auto &[exponents, coefficient] : p.terms()) {
        for (std::size_t k = 0; k < exponents.size(); ++k) {
          if (exponents[k] != 0) {
            used.push_back(k);
          }
        }
      }
    };
    std::ranges::for_each(constraints, use);
    use(piece.weight);
    marble::sort(used);
    used.erase(std::ranges::unique(used).begin(), used.end()); // at most kMaxDimensions: checked while lowering
    Polytope polytope{.dims = used.size()};
    for (const OpenPoly &constraint : constraints) { // f <= 0 is row . x <= -(f's constant)
      std::vector<Integer> row(used.size(), Integer(0));
      Integer bound(0);
      for (const auto &[exponents, coefficient] : renamed(constraint, used).terms()) {
        if (exponents.empty()) {
          bound = -coefficient.numerator();
        } else {
          row[exponents.size() - 1] = coefficient.numerator(); // degree 1, trimmed: its slot is its last
        }
      }
      polytope.rows.push_back(std::move(row));
      polytope.bounds.push_back(std::move(bound));
    }
    MARBLE_CO_TRY(sum, weighted_sum(polytope, renamed(piece.weight, used), meter_));
    out += sum;
  }
  co_return out;
}

} // namespace marble::math::detail
