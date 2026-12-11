// Reading the small register's part (DiagonalRegister.h). The reads of v, x's component over a parametric extent, must
// each be a bit of v at a closed place (bitOf, any spelling), v under a literal mask (v & m: the bits at m's places,
// read together, as parity(v & 12) reads bits 2 and 3) or a residue (a·v + b) mod M (M a closed integer, a and b
// integers, by v's canonical linear form; e & (2^m − 1) is e mod 2^m), with every other read of v inside one of them.
// The part is then those bits alone, decided distinct and inside v's register; or v's low m bits, for residues mod
// powers of 2 (with bits at numeric places below them); or, for one residue mod M not a power of 2, a computed
// register with no bit beside it.

#include "Construct/BitFactors.h"
#include "Construct/Diagonal.h"
#include "Construct/DiagonalRegister.h"
#include "Construct/Registers.h"
#include "marble/Support/Check.h"
#include "marble/math/Canonical.h"
#include "marble/math/Denotation.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

#include "llvm/ADT/DenseMap.h"

namespace marble::construct {
namespace {

using math::ExprId;
using math::FormulaOp;
using math::Integer;
using math::PolyId;
using math::Rational;

struct Residue {
  Integer a;
  Integer b;
  Integer m;
  friend bool operator==(const Residue &, const Residue &) = default;
};

// A weight's reads of x: its bit atoms (the formula and its place, canonical) and its residue atoms.
class Reads {
public:
  Reads(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, std::string v)
      : cx_(cx), comp_(comp), env_(env), fs_(cx.queries.formulas()), v_(std::move(v)) {}

  // Whether e reads x only through bits and residues, those collected.
  mlir::FailureOr<bool> through(ExprId e);
  // through's step on the shared frames: formulas nested at any depth.
  Traversal<mlir::FailureOr<bool>> throughStep(ExprId e);

  std::vector<std::pair<ExprId, PolyId>> bits;
  std::vector<std::pair<ExprId, Integer>> masks; // v & m, with m
  std::vector<std::pair<ExprId, Residue>> residues;

private:
  // m where e is v & m (either order) for a literal m > 0; nullopt otherwise.
  [[nodiscard]] std::optional<Integer> maskOf(ExprId e) const;
  // (a·x + b) mod M where e is that, or e & (2^m − 1) with M = 2^m; nullopt otherwise.
  mlir::FailureOr<std::optional<Residue>> residueOf(ExprId e);

  MatchContext &cx_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
  math::Formulas &fs_;
  std::string v_;
};

mlir::FailureOr<std::optional<Residue>> Reads::residueOf(ExprId e) {
  using Out = std::optional<Residue>;
  const math::Formula node = math::node(fs_, e);
  const auto literal = [&](ExprId a) -> std::optional<Integer> {
    const math::Formula &f = math::node(fs_, a);
    return f.op == FormulaOp::integer ? std::optional(f.number.numerator()) : std::nullopt;
  };
  std::optional<Integer> m;
  std::optional<ExprId> inner;
  if (node.op == FormulaOp::mod && node.args.size() == 2) {
    m = literal(node.args[1]);
    inner = node.args[0];
  } else if (node.op == FormulaOp::bit_and && node.args.size() == 2) {
    for (std::size_t k = 0; k < 2 && !m; ++k) {
      if (const std::optional<Integer> mask = literal(node.args[k]);
          mask && mask->sign() > 0 && math::popcount(*mask + Integer(1)) == 1) {
        m = *mask + Integer(1);
        inner = node.args[1 - k];
      }
    }
  }
  if (!m || *m < Integer(2) || math::free_bound(fs_, *inner) != 0 ||
      math::free_variables(fs_, *inner) != std::vector<std::string>{v_}) {
    return Out();
  }
  math::Context &ctx = cx_.queries.context();
  mlir::FailureOr<PolyId> p = cx_.queries.canonicalIn(comp_, env_, *inner);
  std::optional<math::SymbolId> symbol = cx_.queries.answered(ctx.var(v_));
  if (mlir::failed(p) || !symbol) {
    return mlir::failure();
  }
  std::optional<std::optional<Linear>> parts = cx_.queries.answered(linear(ctx, *p, *symbol));
  if (!parts) {
    return mlir::failure();
  }
  if (!parts->has_value()) {
    return Out();
  }
  const std::optional<Rational> a = ctx.constant_value((*parts)->a);
  const std::optional<Rational> b = ctx.constant_value((*parts)->b);
  if (!a || !b || !a->is_integer() || !b->is_integer() || a->is_zero()) {
    return Out();
  }
  return Out(
      Residue{.a = math::denotation::mod(a->numerator(), *m), .b = math::denotation::mod(b->numerator(), *m), .m = *m});
}

std::optional<Integer> Reads::maskOf(ExprId e) const {
  const math::Formula &node = math::node(fs_, e);
  if (node.op != FormulaOp::bit_and || node.args.size() != 2) {
    return std::nullopt;
  }
  for (std::size_t k = 0; k < 2; ++k) {
    const math::Formula &literal = math::node(fs_, node.args[k]);
    if (literal.op == FormulaOp::integer && literal.number.sign() > 0 &&
        math::is_free_variable(fs_, node.args[1 - k], v_)) {
      return literal.number.numerator();
    }
  }
  return std::nullopt;
}

mlir::FailureOr<bool> Reads::through(ExprId e) {
  return Traversal<mlir::FailureOr<bool>>::run(marble::visit(&Reads::throughStep, this, e));
}

Traversal<mlir::FailureOr<bool>> Reads::throughStep(ExprId e) {
  if (!llvm::is_contained(math::free_variables(fs_, e), v_)) {
    co_return true;
  }
  MARBLE_CO_CHECK(place, bitOf(cx_, e, v_));
  if (place->has_value() && math::free_variables(fs_, **place).empty() && math::free_bound(fs_, **place) == 0) {
    MARBLE_CO_CHECK(k, cx_.queries.canonicalIn(comp_, env_, **place));
    bits.emplace_back(e, *k);
    co_return true;
  }
  MARBLE_CO_CHECK(residue, residueOf(e));
  if (residue->has_value()) {
    residues.emplace_back(e, **residue);
    co_return true;
  }
  if (std::optional<Integer> mask = maskOf(e)) {
    masks.emplace_back(e, std::move(*mask));
    co_return true;
  }
  const math::Formula node = math::node(fs_, e); // a copy: the arena grows as the queries ask
  if (node.args.empty() || node.op == FormulaOp::sum || node.op == FormulaOp::prod) {
    co_return false; // x itself, or under a binder of its own
  }
  for (const ExprId a : node.args) {
    mlir::FailureOr<bool> ok = (co_await marble::visit(&Reads::throughStep, this, a));
    if (mlir::failed(ok) || !*ok) {
      co_return ok;
    }
  }
  co_return true;
}

// p > q at every size, decided.
mlir::FailureOr<bool> above(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, PolyId p,
                            PolyId q) {
  math::Context &ctx = cx.queries.context();
  std::optional<PolyId> d = cx.queries.answered(ctx.sub(p, q));
  std::optional<PolyId> gap = d ? cx.queries.answered(ctx.sub(*d, ctx.constant(Rational(1)))) : std::optional<PolyId>();
  return !gap ? mlir::FailureOr<bool>(mlir::failure()) : cx.queries.decidedNonnegative(comp, env, *gap);
}

// Bit k is the register's at every size, 0 ≤ k and 2^k < N, decided.
mlir::FailureOr<bool> insideRegister(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, PolyId k,
                                     PolyId n) {
  math::Context &ctx = cx.queries.context();
  const std::vector<PolyId> shifted{ctx.constant(Rational(1)), k};
  std::optional<PolyId> power = cx.queries.answered(ctx.opaque(math::OpaqueOp::shl, shifted));
  if (!power) {
    return mlir::failure();
  }
  mlir::FailureOr<bool> inside = above(cx, comp, env, n, *power);
  mlir::FailureOr<bool> natural = cx.queries.decidedNonnegative(comp, env, k);
  if (mlir::failed(inside) || mlir::failed(natural)) {
    return mlir::failure();
  }
  return *inside && *natural;
}

// Places p and q differ at every size, decided. Two numbers differ by their values (one at least the other plus 1, as
// the decider finds of the constant difference), so the places a weight reads at numbers are told apart without a
// decision each.
mlir::FailureOr<bool> apart(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, PolyId p,
                            PolyId q) {
  const math::Context &ctx = cx.queries.context();
  if (const std::optional<Rational> a = ctx.constant_value(p), b = ctx.constant_value(q); a && b) {
    return Rational(1) <= *a - *b || Rational(1) <= *b - *a;
  }
  for (const auto &[from, to] : {std::pair(p, q), std::pair(q, p)}) {
    mlir::FailureOr<bool> over = above(cx, comp, env, from, to);
    if (mlir::failed(over) || *over) {
      return over;
    }
  }
  return false;
}

} // namespace

mlir::FailureOr<std::optional<Integer>> partOf(MatchContext &cx, const normalize::Term &comp,
                                               const normalize::Env &scope, ExprId t, const std::string &v,
                                               PolyId extent, ExprId pv, RegisterRead &out,
                                               std::vector<std::pair<ExprId, ExprId>> &replaced) {
  using Out = std::optional<Integer>;
  math::Context &ctx = cx.queries.context();
  Reads reads(cx, comp, scope, v);
  mlir::FailureOr<bool> ok = reads.through(t);
  if (mlir::failed(ok) || !*ok) {
    return mlir::failed(ok) ? mlir::FailureOr<Out>(mlir::failure()) : Out();
  }
  std::vector<PolyId> places; // the part's bits, in order
  llvm::SmallDenseMap<std::uint32_t, std::size_t, 32> placeIndices;
  const auto addPlace = [&](PolyId k) {
    if (placeIndices.try_emplace(k.value(), places.size()).second) {
      places.push_back(k);
    }
  };
  std::uint64_t low = 0; // the residues' powers of 2: the part x mod 2^low
  for (const auto &[e, r] : reads.residues) {
    if (math::popcount(r.m) == 1) {
      low = std::max<std::uint64_t>(low, math::trailing_zeros(r.m));
    } else if (out.reg.modulus.is_zero() ||
               (r == Residue{.a = out.reg.coefficient, .b = out.reg.offset, .m = out.reg.modulus})) {
      out.reg.coefficient = r.a;
      out.reg.offset = r.b;
      out.reg.modulus = r.m;
    } else {
      return Out(); // two residues mod numbers past powers of 2: two registers
    }
  }
  if (!out.reg.modulus.is_zero() && (low > 0 || !reads.bits.empty() || !reads.masks.empty())) {
    return Out(); // a computed residue beside x's own bits
  }
  // The places of a mask's bits, the lowest first.
  const auto placesOf = [&](const Integer &mask) {
    std::vector<PolyId> at;
    for (std::uint64_t k = math::trailing_zeros(mask); k < mask.bits(); ++k) {
      if (math::bit(mask, k)) {
        at.push_back(ctx.constant(Rational(static_cast<std::int64_t>(k))));
      }
    }
    return at;
  };
  if (low > 0) { // x's low bits, every bit read at a numeric place below them
    for (const auto &[e, k] : reads.bits) {
      const std::optional<Rational> at = ctx.constant_value(k);
      if (!at || !at->is_integer() || at->sign() < 0 || at->numerator() >= Integer(static_cast<std::int64_t>(low))) {
        return Out();
      }
    }
    for (const auto &[e, mask] : reads.masks) {
      if (mask.bits() > low) {
        return Out();
      }
    }
    out.detail = "low bits";
  } else if (out.reg.modulus.is_zero()) {
    for (const auto &[e, k] : reads.bits) {
      addPlace(k);
    }
    for (const auto &[e, mask] : reads.masks) {
      std::ranges::for_each(placesOf(mask), addPlace);
    }
  } else {
    out.detail = "mod " + out.reg.modulus.text();
  }
  if (out.reg.modulus.is_zero() && low == 0 && places.empty()) {
    return Out(); // the part read whole: no register a few bits of it
  }
  if (low > 0) {
    // The contiguous low bits are distinct. A proof for the highest one covers the whole range.
    const auto highest = ctx.constant(Rational(Integer::from_natural(low - 1)));
    MARBLE_CHECK(inside, insideRegister(cx, comp, scope, highest, extent));
    if (!*inside) {
      return Out();
    }
    out.reg.lowBits = low;
  }
  const Integer values =
      out.reg.modulus.is_zero() ? math::power2(std::max<std::uint64_t>(low, places.size())) : out.reg.modulus;
  llvm::SmallVector<PolyId> placesToCompare;
  std::optional<Integer> highest;
  for (const auto [i, place] : llvm::enumerate(places)) {
    const auto exact = ctx.constant_value(place);
    const bool integer = exact && exact->is_integer();
    if (integer) {
      if (exact->sign() < 0) {
        return Out();
      }
      if (!highest || *highest < exact->numerator()) {
        highest = exact->numerator();
      }
    } else {
      MARBLE_CHECK(inside, insideRegister(cx, comp, scope, place, extent));
      if (!*inside) {
        return Out();
      }
    }
    // Equal integer constants already have one canonical id. Only a pair with an unknown value needs a proof.
    const auto earlier = integer ? llvm::ArrayRef<PolyId>(placesToCompare) : llvm::ArrayRef(places).take_front(i);
    for (const PolyId prior : earlier) {
      MARBLE_CHECK(distinct, apart(cx, comp, scope, place, prior));
      if (!*distinct) {
        return Out();
      }
    }
    if (!integer) {
      placesToCompare.push_back(place);
    }
    out.reg.places.push_back(cx.exact.size(place));
  }
  if (highest) {
    // The whole set of literal bit positions fits exactly when its highest nonnegative position fits.
    MARBLE_CHECK(inside, insideRegister(cx, comp, scope, ctx.constant(Rational(*highest)), extent));
    if (!*inside) {
      return Out();
    }
  }
  // Rewrite each read on the part pv: the bit at places[i] as pv's bit i, a residue mod 2^m as that residue of pv
  // (pv ≡ x mod 2^low), the computed residue as pv itself.
  MARBLE_CHECK(one, cx.build.integer(1));
  // pv's bit for x's bit at the place k: (pv >> i) & 1, i the place's position in the part.
  const auto partBit = [&](PolyId k) -> mlir::FailureOr<ExprId> {
    const Integer i =
        low > 0 ? ctx.constant_value(k)->numerator() : Integer::from_natural(placeIndices.lookup(k.value()));
    MARBLE_CHECK(at, cx.build.integer(i));
    MARBLE_CHECK(shifted, cx.build.formula({.op = FormulaOp::shr, .args = {pv, *at}}));
    return cx.build.formula({.op = FormulaOp::bit_and, .args = {*shifted, *one}});
  };
  for (const auto &[e, k] : reads.bits) {
    MARBLE_CHECK(bit, partBit(k));
    replaced.emplace_back(e, *bit);
  }
  for (const auto &[e, mask] : reads.masks) { // each of its bits back at its own place: Σ (pv's bit) << k
    std::vector<ExprId> terms;
    for (const PolyId k : placesOf(mask)) {
      MARBLE_CHECK(bit, partBit(k));
      MARBLE_CHECK(place, cx.build.integer(ctx.constant_value(k)->numerator()));
      MARBLE_CHECK(term, cx.build.formula({.op = FormulaOp::shl, .args = {*bit, *place}}));
      terms.push_back(*term);
    }
    MARBLE_CHECK(read, terms.size() == 1 ? mlir::FailureOr<ExprId>(terms.front())
                                         : cx.build.formula({.op = FormulaOp::add, .args = terms}));
    replaced.emplace_back(e, *read);
  }
  for (const auto &[e, r] : reads.residues) {
    if (!out.reg.modulus.is_zero()) {
      replaced.emplace_back(e, pv);
      continue;
    }
    const std::vector<math::Substitution> by{math::Substitution{.name = v, .path = {}, .image = pv}};
    std::optional<ExprId> read =
        cx.queries.answered(math::substitute(cx.queries.formulas(), e, by, cx.queries.dialect().getBudget()));
    if (!read) {
      return mlir::failure();
    }
    replaced.emplace_back(e, *read);
  }
  return Out(values);
}

} // namespace marble::construct
