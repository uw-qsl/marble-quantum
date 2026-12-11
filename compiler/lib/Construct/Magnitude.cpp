#include "Construct/Magnitude.h"

#include "Construct/Diagonal.h"

#include <algorithm>

#include <ankerl/unordered_dense.h>

#include "Construct/Bounder.h"
#include "marble/math/Canonical.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {

using math::FormulaOp;
using math::XId;
using Bound = Bounder::Bound;

namespace {

// Whether a scalar table's entries are real by their forms (literals, 1 / 2): its lookup is an entry or 0.
using RealTable = std::function<bool(std::string_view)>;
RealTable realTables(const MatchContext &cx) {
  return [&cx](std::string_view name) {
    const auto table = cx.fixed.tables.find(std::string(name));
    return table != cx.fixed.tables.end() && std::ranges::all_of(table->second.entries, [&](math::ExprId entry) {
             return math::real_by_form(cx.queries.formulas(), entry);
           });
  };
}

// im times a real number by its form (math::real_by_form): im, a product of one such factor (an odd number) and real
// ones, a quotient of such and a real one either way, a negation, or a sum of such. exp of one has modulus 1. Each node
// once (`memo`): a shared formula is exponential as a tree.
bool imaginaryByForm(const math::Formulas &formulas, math::ExprId root, const RealTable &realTable) {
  ankerl::unordered_dense::map<std::uint32_t, bool> memo;
  using Frame = TraversalFrame<math::ExprId, bool>; // formulas nested at any depth, each node once
  return Frame::run(root, [&](math::ExprId e) -> Frame {
    if (const auto found = memo.find(e.value()); found != memo.end()) {
      co_return found->second;
    }
    const math::Formula &f = math::node(formulas, e);
    bool out = false;
    if (f.op == FormulaOp::im) {
      out = true;
    } else if (f.op == FormulaOp::neg || f.op == FormulaOp::add || f.op == FormulaOp::sub) {
      out = true;
      for (const math::ExprId a : f.args) {
        if (!co_await a) {
          out = false;
          break;
        }
      }
    } else if (f.op == FormulaOp::mul || f.op == FormulaOp::quotient) {
      std::size_t imaginary = 0;
      bool real = true;
      for (const math::ExprId a : f.args) {
        if (co_await a) {
          ++imaginary;
        } else if (!math::real_by_form(formulas, a, realTable)) {
          real = false;
          break;
        }
      }
      out = real && imaginary % 2 == 1;
    }
    memo.emplace(e.value(), out);
    co_return out;
  });
}

} // namespace

mlir::FailureOr<Bound> Bounder::of(math::ExprId e, const normalize::Env &env) {
  return Traversal<mlir::FailureOr<Bound>>::run(marble::visit(&Bounder::ofStep, this, e, env));
}

Traversal<mlir::FailureOr<Bound>> Bounder::ofStep(math::ExprId e, const normalize::Env &env) {
  math::Formulas &formulas = cx_.queries.formulas();
  const math::Formula &f = math::node(formulas, e);
  const FormulaOp op = f.op;
  // A cast index, its conjugates kept (conj(i) − conj(j), whose parts bounded apart give twice its range): the larger
  // end of its range. Where range analysis does not know it, an Index by its structure as below, a
  // conjugated one as a scalar is.
  // A product is bounded by its factors' bounds multiplied (below): the larger end in modulus of an interval product is
  // the product of its factors' larger ends, so for a product of Index factors that is the bound its range gives, read
  // from k small ranges where the product's range would multiply k sums out.
  const bool index = math::sort(formulas, e) == math::Sort::index;
  if ((index || math::index_up_to_conj(formulas, e)) && op != FormulaOp::mul) {
    const bool boundedBase = op == FormulaOp::pow && math::node(formulas, f.args[1]).op == FormulaOp::integer &&
                             math::node(formulas, f.args[1]).number.sign() >= 0;
    if (!boundedBase) {
      std::optional<std::optional<IndexRange>> r = indexRange(e, env);
      if (!r || r->has_value()) {
        co_return !r ? mlir::FailureOr<Bound>(mlir::failure()) : Bound(x_.max(x_.abs(lo(**r)), x_.abs(hi(**r))));
      }
    }
  }
  if (index) {
    if (op == FormulaOp::sum || op == FormulaOp::prod) { // where range analysis does not know it, by its structure
      co_return (co_await marble::visit(&Bounder::binderStep, this, e, f, env));
    }
    if (op != FormulaOp::pow && op != FormulaOp::mul) {
      co_return Bound();
    }
  }
  if (index && op == FormulaOp::pow) {
    std::optional<Bound> base = (co_await marble::visit(&Bounder::ofStep, this, f.args[0], env));
    if (!base) {
      co_return mlir::failure();
    }
    if (!base->has_value()) {
      co_return Bound();
    }
    co_return power(f, env, *base);
  }
  // |phase(e, m)| = 1 where e / m is real (a phase of a complex number has no unit modulus: phase(-im, 1) is e^(2π))
  if (math::is_bracket(op) || op == FormulaOp::im ||
      (op == FormulaOp::phase && math::real_by_form(formulas, f.args[0], realTables(cx_)) &&
       math::real_by_form(formulas, f.args[1], realTables(cx_)))) {
    co_return Bound(x_.number(math::Rational(1)));
  }
  if (closed(e) && written(e)) { // its modulus at each target size: literals, consts, 1 − p
    co_return Bound(x_.abs(x_.scalar(e)));
  }
  if (math::as_guard_support(formulas, e)) {
    co_return Bound(x_.number(math::Rational(1)));
  }
  if (op == FormulaOp::scalar_lookup) {
    co_return (co_await marble::visit(&Bounder::tableStep, this, f.name, env));
  }
  if (op == FormulaOp::sum || op == FormulaOp::prod) {
    co_return (co_await marble::visit(&Bounder::binderStep, this, e, f, env));
  }
  if (op == FormulaOp::exp) { // |exp(s)| = exp(Re s): 1 where s is imaginary by its form (exp(2πi·x·y / N), the
                              // Fourier kernel), exp of s's upper end where s is real, else exp(|s|)
    if (imaginaryByForm(formulas, f.args[0], realTables(cx_))) {
      co_return Bound(x_.number(math::Rational(1)));
    }
    std::optional<std::optional<RealRange>> real = range(f.args[0], env);
    if (!real) {
      co_return mlir::failure();
    }
    if (real->has_value()) {
      co_return Bound(x_.exp((*real)->hi));
    }
  }
  if (op == FormulaOp::log) {
    co_return log(f, env);
  }
  if (op == FormulaOp::pow && closed(f.args[0]) && written(f.args[0])) {
    co_return power(f, env, std::nullopt);
  }
  const Assumed assumed(*this); // a product's brackets, while its other factors are bounded
  if (op == FormulaOp::mul && mlir::failed(assumeFactors(e, env))) {
    co_return mlir::failure();
  }
  std::vector<XId> args;
  for (std::size_t k = 0; k < f.args.size(); ++k) {
    const Assumed branch(*this); // a conditional's branch, under its condition or the negation
    if (op == FormulaOp::conditional && k > 0 && mlir::failed(assume(f.args[0], env, k == 1))) {
      co_return mlir::failure();
    }
    std::optional<Bound> b = (co_await marble::visit(&Bounder::ofStep, this, f.args[k], env));
    if (!b) {
      co_return mlir::failure();
    }
    if (!b->has_value()) {
      co_return Bound();
    }
    args.push_back(**b);
  }
  if (op == FormulaOp::add || op == FormulaOp::sub) {
    co_return Bound(x_.add(args));
  }
  if (op == FormulaOp::mul) {
    co_return Bound(x_.mul(args));
  }
  if (op == FormulaOp::neg || op == FormulaOp::conj) {
    co_return Bound(args[0]);
  }
  if (op == FormulaOp::sqrt) {
    co_return Bound(x_.sqrt(args[0]));
  }
  if (op == FormulaOp::exp) {
    co_return Bound(x_.exp(args[0]));
  }
  if (op == FormulaOp::conditional) {
    co_return Bound(x_.max(args[1], args[2]));
  }
  if (op == FormulaOp::quotient) {
    if (closed(f.args[1]) && written(f.args[1])) {
      co_return Bound(x_.quotient(args[0], x_.abs(x_.scalar(f.args[1]))));
    }
    // A varying integer divisor has modulus at least one wherever it is nonzero, and s / 0 = 0.
    co_return math::sort(formulas, f.args[1]) == math::Sort::index ? Bound(args[0]) : Bound();
  }
  co_return op == FormulaOp::pow ? power(f, env, args[0]) : mlir::FailureOr<Bound>(Bound());
}

// s^k, k an index (s multiplied k times for k ≥ 0, 1 / s^(−k) for k < 0, with 1 / 0 = 0; for an index s the
// integer part). A natural literal k: B^k. A fixed s: |s|^k is monotone in k, so the larger of its ends, or 1 where s
// may be 0 (0^0 = 1, 0^k = 0 else). Any other s: |s|^k ≤ max(1, B)^max(0, hi), for k ≥ 0, and for k < 0 too where s
// is an index (0 or at least 1 in modulus, so |s^k| ≤ 1).
mlir::FailureOr<Bound> Bounder::power(const math::Formula &f, const normalize::Env &env, std::optional<XId> base) {
  const math::Formulas &formulas = cx_.queries.formulas();
  const math::Formula &k = math::node(formulas, f.args[1]);
  if (base.has_value() && k.op == FormulaOp::integer && k.number.sign() >= 0) {
    return Bound(x_.pow(*base, x_.number(k.number)));
  }
  std::optional<std::optional<IndexRange>> r = indexRange(f.args[1], env);
  if (!r || !r->has_value()) {
    return !r ? mlir::FailureOr<Bound>(mlir::failure()) : Bound();
  }
  const XId one = x_.number(math::Rational(1));
  if (!base.has_value()) {
    const XId s = x_.abs(x_.scalar(f.args[0]));
    std::vector<XId> ends{x_.pow(s, lo(**r)), x_.pow(s, hi(**r))};
    if (x_.is_zero(s) != math::Truth::no) {
      ends.push_back(one);
    }
    return Bound(x_.max(ends));
  }
  if (math::sort(formulas, f.args[0]) != math::Sort::index) {
    std::optional<bool> natural = atLeast(env, **r, 0);
    if (!natural || !*natural) {
      return !natural ? mlir::FailureOr<Bound>(mlir::failure()) : Bound();
    }
  }
  return Bound(x_.pow(x_.max(one, *base), x_.max(x_.number(math::Rational(0)), hi(**r))));
}

// log s of an index s: 0 at s = 0, else |log s| ≤ ln|s| + |arg s| ≤ ln max(1, B), plus π where s may be
// negative. Near 0 another value's logarithm has no bound.
mlir::FailureOr<Bound> Bounder::log(const math::Formula &f, const normalize::Env &env) {
  if (math::sort(cx_.queries.formulas(), f.args[0]) != math::Sort::index) {
    return Bound();
  }
  std::optional<std::optional<IndexRange>> r = indexRange(f.args[0], env);
  if (!r || !r->has_value()) {
    return !r ? mlir::FailureOr<Bound>(mlir::failure()) : Bound();
  }
  std::optional<bool> natural = atLeast(env, **r, 0);
  if (!natural) {
    return mlir::failure();
  }
  const XId modulus = x_.log(x_.max(std::vector<XId>{x_.number(math::Rational(1)), x_.abs(lo(**r)), x_.abs(hi(**r))}));
  return Bound(*natural ? modulus : x_.add(modulus, x_.pi()));
}

// Σ over a shape: its size times the body's bound; Π: the body's bound to the size.
Traversal<mlir::FailureOr<Bound>> Bounder::binderStep(math::ExprId e, const math::Formula &f,
                                                      const normalize::Env &env) {
  std::optional<normalize::Queries::Opened> opened = cx_.queries.opened(e, env);
  if (!opened) {
    co_return mlir::failure();
  }
  std::optional<Bound> body = (co_await marble::visit(&Bounder::ofStep, this, opened->body, opened->env));
  if (!body) {
    co_return mlir::failure();
  }
  if (!body->has_value()) {
    co_return Bound();
  }
  std::vector<XId> sizes;
  for (const math::ExprId extent : f.shape) {
    std::optional<math::PolyId> p =
        cx_.queries.answered(math::canonical(cx_.queries.context(), cx_.queries.formulas(), extent));
    if (!p) {
      co_return mlir::failure();
    }
    sizes.push_back(x_.size(*p));
  }
  const XId size = x_.mul(sizes);
  co_return Bound(f.op == FormulaOp::sum ? x_.mul(size, **body) : x_.pow(**body, size));
}

// A table's largest entry, by the program's literals.
Traversal<mlir::FailureOr<Bound>> Bounder::tableStep(llvm::StringRef name, const normalize::Env &env) {
  const llvm::ArrayRef<math::ExprId> entries = entriesOf(name);
  if (entries.empty()) {
    co_return Bound();
  }
  std::vector<XId> bounds;
  for (const math::ExprId entry : entries) {
    std::optional<Bound> b = (co_await marble::visit(&Bounder::ofStep, this, entry, env));
    if (!b) {
      co_return mlir::failure();
    }
    if (!b->has_value()) {
      co_return Bound();
    }
    bounds.push_back(**b);
  }
  co_return Bound(x_.max(bounds));
}

// A table's entries, from matching's fixed data (none for a name no table has).
llvm::ArrayRef<math::ExprId> Bounder::entriesOf(llvm::StringRef name) const {
  const auto found = cx_.fixed.tables.find(name);
  return found == cx_.fixed.tables.end() ? llvm::ArrayRef<math::ExprId>() : llvm::ArrayRef(found->second.entries);
}

bool Bounder::closed(math::ExprId e) const {
  return !math::reads_free(cx_.queries.formulas(), e) && math::free_bound(cx_.queries.formulas(), e) == 0;
}

bool Bounder::written(math::ExprId root) {
  if (const auto found = written_.find(root.value()); found != written_.end()) {
    return found->second;
  }
  using Frame = TraversalFrame<math::ExprId, bool>; // formulas nested at any depth, each node once
  return Frame::run(root, [&](math::ExprId e) -> Frame {
    if (const auto found = written_.find(e.value()); found != written_.end()) {
      co_return found->second;
    }
    const math::Formula &f = math::node(cx_.queries.formulas(), e);
    bool out = f.op != FormulaOp::sum && f.op != FormulaOp::prod;
    for (std::size_t k = 0; out && k < f.args.size(); ++k) {
      out = co_await f.args[k];
    }
    written_[e.value()] = out;
    co_return out;
  });
}

// Read once for a formula of a comprehension under its environment (as diagonalOf: only an answered, decided read is
// kept, and none while a dev check's questions run).
mlir::FailureOr<std::optional<math::XId>> magnitudeBound(MatchContext &cx, const normalize::Term &comp,
                                                         const normalize::Env &env, math::ExprId e) {
  const math::Context &ctx = cx.queries.context();
  const bool keeps = !math::development_check_running();
  std::pair<DiagonalReads::Key, std::uint32_t> key;
  if (keeps) {
    if (!cx.diagonalReads)
      cx.diagonalReads = std::make_shared<DiagonalReads>();
    key = {{comp.formula.value(), comp.type.getAsOpaquePointer(), comp.row, comp.col, cx.queries.environmentKey(env)},
           e.value()};
    if (const auto known = cx.diagonalReads->bounds.find(key); known != cx.diagonalReads->bounds.end())
      return known->second;
  }
  const std::uint64_t undecided = ctx.undecided();
  auto bound = Bounder(cx, comp).of(e, env);
  if (mlir::succeeded(bound) && keeps && !ctx.meter_refused() && ctx.undecided() == undecided)
    cx.diagonalReads->bounds.try_emplace(std::move(key), *bound);
  return bound;
}

mlir::FailureOr<bool> mayBeComplex(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                   math::ExprId e) {
  const math::Context &ctx = cx.queries.context();
  const bool keeps = !math::development_check_running();
  std::pair<DiagonalReads::Key, std::uint32_t> key;
  if (keeps) {
    if (!cx.diagonalReads)
      cx.diagonalReads = std::make_shared<DiagonalReads>();
    key = {{comp.formula.value(), comp.type.getAsOpaquePointer(), comp.row, comp.col, cx.queries.environmentKey(env)},
           e.value()};
    if (const auto known = cx.diagonalReads->complex.find(key); known != cx.diagonalReads->complex.end())
      return known->second;
  }
  const std::uint64_t undecided = ctx.undecided();
  auto complex = Bounder(cx, comp).complex(e, env);
  if (mlir::succeeded(complex) && keeps && !ctx.meter_refused() && ctx.undecided() == undecided)
    cx.diagonalReads->complex.try_emplace(std::move(key), *complex);
  return complex;
}

mlir::FailureOr<bool> closedReal(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                 math::ExprId e) {
  std::optional<std::vector<math::Axis>> axes = cx.queries.reads(comp, env, e);
  std::optional<bool> complex = mayBeComplex(cx, comp, env, e);
  if (!axes || !complex) {
    return mlir::failure();
  }
  return axes->empty() && !*complex && math::free_bound(cx.queries.formulas(), e) == 0;
}

} // namespace marble::construct
