// An index formula's residue at a point (ExactEval.h, Denoter::residueStep): e mod m through the ring operations, so
// that a power's residue is made by modular exponentiation and no number of the power's size is built: [2^K mod 3 == 1]
// costs steps in the bits of K, not in K.

#include "marble/math/ExactEval.h"

#include "ExactEvalRequests.h"

#include "FormulaArena.h"
#include "Residues.h"
#include "marble/math/Denotation.h"

namespace marble::math {

Denoter::Step<Integer> Denoter::residueStep(ExprId e, const Integer &m, Frame &frame) {
  const Formula &f = node(exprs_.formulas(), e);
  const Integer modulus = abs(m);
  const auto reduced = [&](const Integer &v) { return denotation::mod(v, modulus); };
  if (f.op == FormulaOp::integer) {
    co_return reduced(f.number.numerator());
  }
  if (f.op == FormulaOp::add || f.op == FormulaOp::mul) {
    Integer out(f.op == FormulaOp::add ? 0 : 1);
    for (const ExprId a : f.args) {
      MARBLE_CO_TRY(r, (co_await visit(&Denoter::residueStep, this, a, m, frame)));
      out = reduced(f.op == FormulaOp::add ? out + r : out * r);
    }
    co_return out;
  }
  if (f.op == FormulaOp::sub || f.op == FormulaOp::neg) {
    MARBLE_CO_TRY(a, (co_await visit(&Denoter::residueStep, this, f.args[0], m, frame)));
    if (f.op == FormulaOp::neg) {
      co_return reduced(-a);
    }
    MARBLE_CO_TRY(b, (co_await visit(&Denoter::residueStep, this, f.args[1], m, frame)));
    co_return reduced(a - b);
  }
  if (f.op == FormulaOp::pow) {
    MARBLE_CO_TRY(k, (co_await integer(f.args[1], frame)));
    if (k.sign() >= 0) { // below 0 its value, below: an integer for the bases 0, 1 and -1 alone
      MARBLE_CO_TRY(base, (co_await visit(&Denoter::residueStep, this, f.args[0], m, frame)));
      co_return detail::power_residue(base, k, m, detail::meter_of(exprs_.context()));
    }
  }
  if (f.op == FormulaOp::prod && Integer(1) < modulus) { // 0 where a factor is a multiple of m (ExactBinders.cpp)
    MARBLE_CO_TRY(zero, (co_await visit(&Denoter::productResidueStep, this, e, modulus, frame)));
    if (zero.has_value()) {
      co_return *zero;
    }
  }
  MARBLE_CO_TRY(integerValue, (co_await integer(e, frame)));
  co_return reduced(integerValue);
}

} // namespace marble::math
