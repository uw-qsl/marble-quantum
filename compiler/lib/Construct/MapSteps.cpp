#include "Construct/MapSteps.h"
#include "marble/Support/Check.h"

#include <array>

#include "Construct/MapStepReader.h"
#include "Construct/Registers.h"
#include "marble/math/Canonical.h"
#include "marble/math/Decide.h"
#include "marble/math/TraversalFrame.h"
#include "marble/math/Views.h"

namespace marble::construct {

using math::ExprId;
using math::FormulaOp;

// Peels one step off e per node and recurses into its operand, so the steps are appended in the order they apply.
mlir::FailureOr<bool> StepReader::steps(ExprId e, ExprId variable, std::vector<Step> &out) {
  return Traversal<mlir::FailureOr<bool>>::run(marble::visit(&StepReader::stepsStep, this, e, variable, out));
}

Traversal<mlir::FailureOr<bool>> StepReader::stepsStep(ExprId e, ExprId variable, std::vector<Step> &out) {
  if (e == variable) {
    co_return true;
  }
  const math::Formula f = math::node(formulas_, e);
  std::optional<std::optional<Split>> split = open(f.args);
  if (!split) {
    co_return mlir::failure();
  }
  if (!split->has_value()) {
    co_return false;
  }
  const auto &[operand, closed, reg] = **split;
  if (f.op == FormulaOp::mod && closed.size() == 1 && f.args[1] == closed[0] && !reg) {
    co_return (co_await marble::visit(&StepReader::modularStep, this, e, operand, closed[0], variable, out));
  }
  std::optional<std::vector<Step>> read = reg ? withRegister(f, e, **split) : withConstants(f, e, **split);
  if (!read) {
    co_return mlir::failure();
  }
  if (read->empty()) {
    co_return false;
  }
  std::optional<bool> before = (co_await marble::visit(&StepReader::stepsStep, this, operand, variable, out));
  if (!before) {
    co_return mlir::failure();
  }
  if (*before) {
    out.insert(out.end(), read->begin(), read->end());
  }
  co_return *before;
}

namespace {
std::vector<Step> one(Step s) { return {std::move(s)}; }

} // namespace

// The step that node f (with value e) makes when its other arguments are closed constants; empty where f is no step.
mlir::FailureOr<std::vector<Step>> StepReader::withConstants(const math::Formula &f, ExprId e, const Split &split) {
  const auto &[operand, closed, reg] = split;
  if (f.op == FormulaOp::bit_xor && closed.size() == 1) {
    return one(Step{.kind = StepKind::exclusive, .k = closed[0], .modulus = {}, .operand = operand, .result = e});
  }
  if (f.op == FormulaOp::add) {
    std::optional<ExprId> k = closed.size() == 1 ? mlir::FailureOr<ExprId>(closed[0]) : cx_.build.sum(closed);
    if (!k) {
      return mlir::failure();
    }
    return one(Step{.kind = StepKind::add, .k = *k, .modulus = {}, .operand = operand, .result = e});
  }
  if (f.op == FormulaOp::sub && closed.size() == 1) {
    const bool reflect = f.args[0] == closed[0];
    return one(Step{.kind = reflect ? StepKind::reflect : StepKind::subtract,
                    .k = closed[0],
                    .modulus = {},
                    .operand = operand,
                    .result = e});
  }
  if (f.op == FormulaOp::neg) {
    std::optional<ExprId> zero = cx_.build.integer(0);
    if (!zero) {
      return mlir::failure();
    }
    return one(Step{.kind = StepKind::reflect, .k = *zero, .modulus = {}, .operand = operand, .result = e});
  }
  if (f.op == FormulaOp::shl && closed.size() == 1 && f.args[1] == closed[0]) {
    return one(Step{.kind = StepKind::shift, .k = closed[0], .modulus = {}, .operand = operand, .result = e});
  }
  if (f.op == FormulaOp::mul) {
    std::optional<std::optional<ExprId>> k = exponentOf2(closed);
    if (!k) {
      return mlir::failure();
    }
    if (k->has_value()) {
      return one(Step{.kind = StepKind::shift, .k = **k, .modulus = {}, .operand = operand, .result = e});
    }
    return product(closed, operand, e);
  }
  return std::vector<Step>{};
}

// y·c for the literal factors' product c = ±2^s·u, u odd, as ·u, a shift by s, then 0 − y where c < 0. Multiplying
// by an odd u is one-to-one mod 2^W, so it runs in place. Empty where a factor is no integer literal, c = 0, or c is a
// positive power of 2 (a plain shift, read by exponentOf2).
mlir::FailureOr<std::vector<Step>> StepReader::product(llvm::ArrayRef<ExprId> factors, ExprId operand, ExprId e) {
  math::Integer c(1);
  for (const ExprId f : factors) {
    const math::Formula &n = math::node(formulas_, f);
    if (n.op != FormulaOp::integer) {
      return std::vector<Step>{};
    }
    c *= n.number.numerator();
  }
  const math::Integer magnitude = math::abs(c);
  if (c.is_zero() || (math::popcount(magnitude) == 1 && c.sign() > 0)) {
    return std::vector<Step>{};
  }
  const std::uint64_t s = math::trailing_zeros(magnitude);
  const math::Integer u = math::divexact(magnitude, math::power2(s));
  std::vector<Step> out;
  const auto then = [&](StepKind kind, const math::Integer &k, ExprId result) -> mlir::LogicalResult {
    MARBLE_CHECK(literal, cx_.build.formula(math::Formula{.number = math::Rational(k)}));
    out.push_back(Step{.kind = kind,
                       .k = *literal,
                       .modulus = {},
                       .operand = out.empty() ? operand : out.back().result,
                       .result = result});
    return mlir::success();
  };
  const auto times = [&](const math::Integer &k) -> mlir::FailureOr<ExprId> {
    mlir::FailureOr<ExprId> literal = cx_.build.formula(math::Formula{.number = math::Rational(k)});
    return mlir::failed(literal) ? literal : cx_.build.product({*literal, operand});
  };
  const bool shifted = s > 0;
  const bool negated = c.sign() < 0;
  if (u != math::Integer(1)) {
    mlir::FailureOr<ExprId> r = shifted || negated ? times(u) : mlir::FailureOr<ExprId>(e);
    if (mlir::failed(r) || mlir::failed(then(StepKind::multiply, u, *r))) {
      return mlir::failure();
    }
  }
  if (shifted) {
    mlir::FailureOr<ExprId> r = negated ? times(magnitude) : mlir::FailureOr<ExprId>(e);
    if (mlir::failed(r) || mlir::failed(then(StepKind::shift, math::Integer(static_cast<std::int64_t>(s)), *r))) {
      return mlir::failure();
    }
  }
  if (negated && mlir::failed(then(StepKind::reflect, math::Integer(0), e))) {
    return mlir::failure();
  }
  return out;
}

// y ⊕ R, y + R, y − R, and y + R + k as two steps (the constant first, then the register), R a register.
mlir::FailureOr<std::vector<Step>> StepReader::withRegister(const math::Formula &f, ExprId e, const Split &split) {
  std::optional<ExprId> zero = cx_.build.integer(0);
  if (!zero) {
    return mlir::failure();
  }
  Operand reg = *split.reg;
  if (f.op == FormulaOp::bit_xor) { // y ⊕ R: a plain register's CNOTs
    if (!split.closed.empty() || reg.read) {
      return std::vector<Step>{};
    }
    return one(Step{
        .kind = StepKind::exclusive, .k = *zero, .modulus = {}, .operand = split.operand, .result = e, .reg = reg});
  }
  const bool sub = f.op == FormulaOp::sub && f.args[0] == split.operand;
  if (f.op != FormulaOp::add && !sub) {
    return std::vector<Step>{};
  }
  reg.negative = sub;
  if (split.closed.empty()) {
    return one(
        Step{.kind = StepKind::add, .k = *zero, .modulus = {}, .operand = split.operand, .result = e, .reg = reg});
  }
  if (sub) {
    return std::vector<Step>{}; // y − R − k and k − y − R are not read
  }
  std::optional<ExprId> k =
      split.closed.size() == 1 ? mlir::FailureOr<ExprId>(split.closed[0]) : cx_.build.sum(split.closed);
  std::optional<ExprId> moved = k ? cx_.build.sum({split.operand, *k}) : mlir::FailureOr<ExprId>(mlir::failure());
  if (!moved) {
    return mlir::failure();
  }
  return std::vector<Step>{
      Step{.kind = StepKind::add, .k = *k, .modulus = {}, .operand = split.operand, .result = *moved},
      Step{.kind = StepKind::add, .k = *zero, .modulus = {}, .operand = *moved, .result = e, .reg = reg}};
}

// (a + k) mod M, a mod M (k = 0), (a ± R) mod M, or (a + k ± R) mod M as two steps. The sum is read through its
// distributed summands, so its spelling does not matter: (j + N) − 1, N − 1 + j and −1 + j + N are all the one step
// + (N − 1) mod M, and ((j + 1)·3 + 2) mod M is (3·j + 5) mod M. Exactly one term lies on the track's path (the
// operand a); the others are closed constants summed into k, plus at most one register. A track term c·a goes by its
// coefficient: −a is a reflection; an odd c ≠ ±1, where M is a power of 2 by its form, is (a·|c|) mod M first, which
// is one-to-one on [0, M); any other c is read in the ring as the term's own steps, its value then checked in [0, M).
Traversal<mlir::FailureOr<bool>> StepReader::modularStep(ExprId e, ExprId inner, ExprId modulus, ExprId variable,
                                                         std::vector<Step> &out) {
  mlir::FailureOr<std::vector<ExprId>> terms = cx_.queries.distributedSummands(inner);
  std::optional<math::PolyId> m = cx_.queries.canonicalIn(comp_, env_, modulus);
  if (mlir::failed(terms) || !m) {
    co_return mlir::failure();
  }
  const bool power = powerOf2(cx_.exact, cx_.queries.context(), *m).has_value();
  std::optional<ExprId> operand;
  bool reflected = false;  // the track's term negated
  math::Integer factor(1); // its odd multiplier mod 2^m
  std::optional<Operand> reg;
  std::vector<ExprId> closed;
  for (const ExprId a : *terms) {
    const auto [c, rest] = math::coefficient(formulas_, a);
    std::optional<std::optional<Split>> split = open(std::array{rest});
    if (!split) {
      co_return mlir::failure();
    }
    if (split->has_value() && (*split)->closed.empty() && !(*split)->reg) { // on the track's path
      if (operand.has_value()) {
        co_return false; // the track read twice
      }
      const math::Integer magnitude = math::abs(c.numerator());
      if (c.is_integer() && (magnitude == math::Integer(1) || (power && math::bit(magnitude, 0)))) {
        operand = rest;
        reflected = c.sign() < 0;
        factor = magnitude;
      } else {
        operand = a; // c·a read in the ring by product(), its value checked to lie below M
      }
      continue;
    }
    std::optional<std::vector<math::Axis>> axes = cx_.queries.reads(comp_, env_, a);
    if (!axes) {
      co_return mlir::failure();
    }
    if (axes->empty()) {
      closed.push_back(a);
      continue;
    }
    const bool unit = c == math::Rational(1) || c == math::Rational(-1); // ±R, else c·R read as a function of R
    std::optional<std::optional<Operand>> r = operandOf(unit ? rest : a);
    if (!r) {
      co_return mlir::failure();
    }
    if (!r->has_value() || reg.has_value()) {
      co_return false;
    }
    reg = **r;
    reg->negative = unit && c.sign() < 0;
  }
  if (!operand.has_value() || (reg.has_value() && reflected)) {
    co_return false; // (R − y) mod M is not read
  }
  // (k − y) mod M = ((M − 1 − y) + k + 1) mod M. The reflection M − 1 − y maps [0, M) onto itself, so the modular
  // step that follows still gets an operand in [0, M), as it checks.
  std::optional<ExprId> last;
  if (reflected) {
    mlir::FailureOr<ExprId> one = cx_.build.integer(1);
    mlir::FailureOr<ExprId> minusOne = cx_.build.integer(-1);
    if (mlir::failed(one) || mlir::failed(minusOne)) {
      co_return mlir::failure();
    }
    MARBLE_CO_CHECK(before, cx_.build.sum({modulus, *minusOne}));
    last = *before;
    closed.push_back(*one);
  }
  MARBLE_CO_CHECK(k, closed.empty()       ? cx_.build.integer(0)
                     : closed.size() == 1 ? mlir::FailureOr<ExprId>(closed[0])
                                          : cx_.build.sum(closed));
  std::optional<bool> before = (co_await marble::visit(&StepReader::stepsStep, this, *operand, variable, out));
  if (!before) {
    co_return mlir::failure();
  }
  if (!*before) {
    co_return false;
  }
  ExprId into = *operand;
  if (factor != math::Integer(1)) { // (y·u) mod 2^m, before the reflection and the sum
    mlir::FailureOr<ExprId> u = cx_.build.formula(math::Formula{.number = math::Rational(factor)});
    mlir::FailureOr<ExprId> times = mlir::failed(u) ? u : cx_.build.product({*u, into});
    mlir::FailureOr<ExprId> reduced =
        mlir::failed(times) ? times : cx_.build.formula(math::Formula{.op = FormulaOp::mod, .args = {*times, modulus}});
    MARBLE_CO_CHECK_OK(reduced);
    if (closed.empty() && !reg && !last) { // (u·y) mod M alone: the product is the image
      out.push_back(Step{.kind = StepKind::multiply, .k = *u, .modulus = modulus, .operand = into, .result = e});
      co_return true;
    }
    out.push_back(Step{.kind = StepKind::multiply, .k = *u, .modulus = modulus, .operand = into, .result = *reduced});
    into = *reduced;
  }
  if (last.has_value()) {
    MARBLE_CO_CHECK(mirrored, cx_.build.formula(math::Formula{.op = FormulaOp::sub, .args = {*last, into}}));
    out.push_back(Step{.kind = StepKind::reflect, .k = *last, .modulus = {}, .operand = into, .result = *mirrored});
    into = *mirrored;
  }
  if (reg.has_value() && !closed.empty()) { // (y + k + R) mod M as (y + k) mod M, then (· + R) mod M,
    // since each modular step needs its operands in [0, M), which MapWidth.cpp checks
    mlir::FailureOr<ExprId> zero = cx_.build.integer(0);
    mlir::FailureOr<ExprId> sum = cx_.build.sum({into, *k});
    mlir::FailureOr<ExprId> first =
        mlir::succeeded(sum) ? cx_.build.formula(math::Formula{.op = FormulaOp::mod, .args = {*sum, modulus}}) : sum;
    if (mlir::failed(zero) || mlir::failed(first)) {
      co_return mlir::failure();
    }
    out.push_back(Step{.kind = StepKind::modular, .k = *k, .modulus = modulus, .operand = into, .result = *first});
    out.push_back(
        Step{.kind = StepKind::modular, .k = *zero, .modulus = modulus, .operand = *first, .result = e, .reg = reg});
    co_return true;
  }
  out.push_back(Step{.kind = StepKind::modular, .k = *k, .modulus = modulus, .operand = into, .result = e, .reg = reg});
  co_return true;
}

// j where the literal factors multiply to 2^j, j ≥ 1; nullopt for any other product.
mlir::FailureOr<std::optional<ExprId>> StepReader::exponentOf2(llvm::ArrayRef<ExprId> factors) {
  math::Integer product(1);
  for (const ExprId c : factors) {
    const math::Formula &f = math::node(formulas_, c);
    if (f.op != FormulaOp::integer) {
      return std::optional<ExprId>();
    }
    product = product * f.number.numerator();
  }
  if (product.sign() <= 0 || math::popcount(product) != 1 || product == math::Integer(1)) {
    return std::optional<ExprId>();
  }
  const std::optional<ExprId> j = cx_.build.integer(static_cast<std::int64_t>(math::trailing_zeros(product)));
  return !j ? mlir::FailureOr<std::optional<ExprId>>(mlir::failure()) : j;
}

mlir::FailureOr<std::optional<std::vector<Step>>> stepsOf(MatchContext &cx, const normalize::Term &comp,
                                                          const normalize::Env &env, ExprId image, ExprId variable) {
  std::optional<std::vector<math::Axis>> axes = cx.queries.reads(comp, env, variable);
  if (!axes) {
    return mlir::failure();
  }
  if (axes->size() != 1) {
    return std::optional<std::vector<Step>>();
  }
  std::vector<Step> out;
  std::optional<bool> read = StepReader(cx, comp, env, axes->front()).steps(image, variable, out);
  if (!read) {
    return mlir::failure();
  }
  return *read ? std::optional(out) : std::nullopt;
}

} // namespace marble::construct
