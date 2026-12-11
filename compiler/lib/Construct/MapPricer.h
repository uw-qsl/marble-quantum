#pragma once

// What pricing a map's steps asks of range analysis and the decider (MapWidth.cpp, MapRegister.cpp).

#include "Construct/MapSteps.h"

namespace marble::construct {

class Pricer {
public:
  Pricer(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env)
      : cx_(cx), x_(cx.exact), comp_(comp), env_(env) {}

  [[nodiscard]] MatchContext &cx() const { return cx_; }
  [[nodiscard]] const normalize::Term &comp() const { return comp_; }
  [[nodiscard]] const normalize::Env &env() const { return env_; }

  mlir::FailureOr<math::PolyId> canonical(math::ExprId e) { return cx_.queries.canonicalIn(comp_, env_, e); }
  mlir::FailureOr<bool> natural(math::PolyId p) { return cx_.queries.decidedNonnegative(comp_, env_, p); }
  // a − b ≥ 0, decided.
  mlir::FailureOr<bool> atLeast(math::PolyId a, math::PolyId b) {
    std::optional<math::PolyId> d = cx_.queries.answered(cx_.queries.context().sub(a, b));
    return !d ? mlir::FailureOr<bool>(mlir::failure()) : natural(*d);
  }
  // e's range over comp's scope, its ends as expressions; nullopt where unknown.
  mlir::FailureOr<std::optional<std::pair<math::XId, math::XId>>> range(math::ExprId e) {
    std::optional<std::optional<math::Interval>> r = cx_.queries.range(comp_, env_, e);
    if (!r || !r->has_value()) {
      return !r ? mlir::FailureOr<std::optional<std::pair<math::XId, math::XId>>>(mlir::failure())
                : std::optional<std::pair<math::XId, math::XId>>();
    }
    return std::optional(std::pair(x_.size((*r)->lo), x_.size((*r)->hi)));
  }
  // w(max(1, n)): the bits for n values.
  math::XId bits(math::XId n) { return x_.width(x_.max(x_.number(math::Rational(1)), n)); }

private:
  MatchContext &cx_;
  math::ExactExprs &x_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
};

// e mod M as an exact expression, for an e that the decider proves within two moduli of 0, −2M ≤ e < 2M: e −
// M·([e ≥ M] − [e < 0] − [e < −M]), the indicators positive(count) of integer counts. It holds for every size the
// polynomials hold for, which a t chosen from proofs at one size would not (1 mod 2^n at n = 0 and n ≥ 1); M is a power
// of 2 for the adder that takes it, any M for the expression. nullopt where the bounds are not proved.
mlir::FailureOr<std::optional<math::XId>> residue(Pricer &p, math::PolyId e, math::PolyId modulus);

// A table entry as a register step adds it, before W is known: its magnitude and sign (the adder takes 2^bits − the
// magnitude for a negative one).
struct Addend {
  math::XId magnitude;
  bool negative = false;
};

// A register step's operand priced (MapRegister.cpp): its component's extent, a constant, and its function's values
// over [0, extent) (a table's entries). Under a modulus M each value is e mod M, an exact expression for a value that
// the decider proves within two moduli of 0 (the modular register adder's addend where M is no power of 2 by its form);
// else each value's sign is decided and `widths` takes the bits of its magnitude, or of a plain register. nullopt
// where the extent or the table is not known, or a sign or a reduction is not decided.
struct PricedRegister {
  PricedOperand operand;
  std::vector<Addend> addends;
  std::optional<math::XId> exponent; // m of a modulus 2^m
};
mlir::FailureOr<std::optional<PricedRegister>> pricedRegister(Pricer &p, const Step &step,
                                                              std::vector<math::XId> &widths);

} // namespace marble::construct
