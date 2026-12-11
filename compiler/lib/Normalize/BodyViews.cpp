// How the termination measure reads a body: each node's view, a formula's size under the views, and the mixed weight.

#include "BodyViews.h"
#include "Ordinal.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

#include <algorithm>
#include <array>
#include <format>

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/ErrorHandling.h"

#include "marble/math/CompactViews.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {

View viewOf(const math::Formulas &formulas, math::ExprId e) {
  const math::Formula &f = math::node(formulas, e);
  using enum math::FormulaOp;
  // The summands view's sums are one list (math::reads_as_sum), a conditional with no branch 0 among them, as every
  // rule reads it ((if c then a else 0) + (if c then 0 else b)), so that a rule's sum is the order's too.
  if (math::reads_as_sum(formulas, e)) {
    return View::sum;
  }
  if (f.op == quotient && math::is_one(formulas, f.args[0])) {
    return View::inverse;
  }
  // The factors view's products are one list (math::reads_as_product), a conditional with a branch 0 among them, as
  // every rule reads it ([c]·a), so that a rule's product is the order's too. Read as no product, such a conditional
  // would keep its branch off the spine, and distributing it could raise the weight.
  return math::reads_as_product(formulas, e) ? View::product : View::none;
}

namespace {

// The operands the views read e by: a sum's summands, a product's factors, 1/t's t, any other node's arguments.
mlir::FailureOr<std::vector<math::ExprId>> operandsOf(Queries &queries, math::ExprId e, View view) {
  const math::Formulas &formulas = queries.formulas();
  switch (view) {
  case View::sum:
    return queries.summands(e);
  case View::product:
    return queries.writtenFactors(e);
  case View::inverse:
    return std::vector{math::node(formulas, e).args[1]};
  case View::none:
    return math::node(formulas, e).args;
  }
  // Both callers take the view from viewOf, which returns only the four enumerators handled above.
  llvm_unreachable("a view of each kind");
}

// viewSize's step on the shared frames: formulas nest at any depth.
Traversal<mlir::FailureOr<math::Integer>> sizeOfStep(Queries &queries, math::ExprId e,
                                                     llvm::DenseMap<std::uint32_t, math::Integer> &memo) {
  if (const auto found = memo.find(e.value()); found != memo.end()) {
    co_return found->second;
  }
  const math::Formulas &formulas = queries.formulas();
  const View view = viewOf(formulas, e);
  MARBLE_CO_CHECK(operands, operandsOf(queries, e, view));
  const math::Formula &f = math::node(formulas, e); // the arena is a deque: the views' interning moves nothing
  math::Integer out(math::is_one(formulas, e) ? 0 : 1);
  if (view == View::sum || view == View::product) {
    // each operand past the first, a factor written 1 among them (the factors view leaves it out)
    const auto one = [&](math::ExprId a) { return math::is_one(formulas, a); };
    out = math::Integer(static_cast<std::int64_t>(operands->size() - 1 +
                                                  (f.op == math::FormulaOp::mul ? llvm::count_if(f.args, one) : 0)));
  }
  for (const math::ExprId operand : *operands) {
    MARBLE_CO_CHECK(size, co_await visit(sizeOfStep, queries, operand, memo));
    out += *size;
  }
  co_return memo.try_emplace(e.value(), out).first->second;
}

} // namespace

mlir::FailureOr<math::Integer> viewSize(Queries &queries, math::ExprId e) {
  llvm::DenseMap<std::uint32_t, math::Integer> memo;
  return Traversal<mlir::FailureOr<math::Integer>>::run(visit(sizeOfStep, queries, e, memo));
}

namespace {

enum : std::uint8_t { kRows = 1, kCols = 2 };
const math::Integer kLeaf(2); // a subformula naming one side, or neither

class Weigher {
public:
  Weigher(Queries &queries, const Term &comp) : queries_(queries), comp_(comp) {}

  // e's weight, `spine` where e is the body or a summand or factor of a sum or product on the spine: the sums that
  // entry sum and distribution split, whose summands each count; a sum below any other operation has its one-sided
  // summands together, each side's one item with the closed ones, as index-map extraction's k + lo flattens into it.
  mlir::FailureOr<math::Integer> weight(math::ExprId e, bool spine) {
    return Traversal<mlir::FailureOr<math::Integer>>::run(visit(&Weigher::weightStep, this, e, spine));
  }

private:
  // weight's step on the shared frames: formulas nest at any depth.
  Traversal<mlir::FailureOr<math::Integer>> weightStep(math::ExprId e, bool spine) {
    const std::uint64_t key = (std::uint64_t{e.value()} << 1U) | static_cast<std::uint64_t>(spine);
    if (const auto found = weights_.find(key); found != weights_.end()) {
      co_return found->second;
    }
    const math::Formulas &formulas = queries_.formulas();
    if (sides(e) != (kRows | kCols) || structuralPin(e)) {
      co_return weights_.try_emplace(key, kLeaf).first->second;
    }
    const View view = viewOf(formulas, e);
    MARBLE_CO_CHECK(items, operandsOf(queries_, e, view));
    const math::Formula &f = math::node(formulas, e);
    const bool inSpine = spine && (view == View::sum || view == View::product);
    std::vector<math::Integer> mixed; // the weights of the items read alone: those naming both sides, a pin's aside
    std::uint8_t oneSided = 0;
    bool closed = false;
    bool pins = false;
    for (const math::ExprId item : *items) {
      const std::uint8_t itsSides = sides(item);
      const bool together = view == View::product || (view == View::sum && !spine);
      if (together && itsSides != (kRows | kCols)) {
        oneSided |= itsSides;
        closed = closed || itsSides == 0;
        continue;
      }
      if (view == View::product && structuralPin(item)) {
        pins = true;
        continue;
      }
      MARBLE_CO_CHECK(w, co_await visit(&Weigher::weightStep, this, item, inSpine));
      mixed.push_back(*w);
    }
    math::Integer out;
    switch (view) {
    case View::sum: { // off the spine: each side's one item, the closed ones with them, or one where none is
      const auto leaves = static_cast<std::uint64_t>(
          llvm::count(std::array{(oneSided & kRows) != 0, (oneSided & kCols) != 0, closed && oneSided == 0}, true));
      out = math::Integer(static_cast<std::int64_t>(mixed.size() + leaves - 1)) +
            math::Integer(static_cast<std::int64_t>(leaves)) * kLeaf;
      for (const math::Integer &w : mixed) {
        out += w;
      }
      break;
    }
    case View::product: { // each side's factors one item, the closed ones one where no side has any, the pins one
      const auto groups = static_cast<std::uint64_t>(llvm::count(
          std::array{(oneSided & kRows) != 0, (oneSided & kCols) != 0, closed && oneSided == 0, pins}, true));
      out = math::Integer(
          static_cast<std::int64_t>(1U << std::max<std::uint64_t>(groups, mixed.empty() ? 1 : 0))); // groups <= 4
      for (const math::Integer &w : mixed) {
        out *= w;
      }
      break;
    }
    case View::inverse:
      out = mixed.front() + math::Integer(1);
      break;
    case View::none:
      if (f.op == math::FormulaOp::exp || f.op == math::FormulaOp::pow) {
        MARBLE_CO_CHECK(exponent, co_await visit(&Weigher::weightStep, this, f.args.back(), false));
        MARBLE_CO_CHECK(power, twoTo(*exponent));
        out = *std::move(power);
        break;
      }
      out = math::Integer(1);
      for (const math::Integer &w : mixed) {
        out += w;
      }
      break;
    }
    co_return weights_.try_emplace(key, out).first->second;
  }

  // 2^w, the weight of exp(e) and c^e, exact, and refused only past the larger of the default budget's bits and the
  // compilation's: a number of 2^24 bits is a weight no program has, and the dev check then stops with an internal
  // error. The check uses its own capacity, not the compilation's budget alone, since a smaller budget set by a
  // caller is no reason for the check to fail.
  mlir::FailureOr<math::Integer> twoTo(const math::Integer &w) {
    math::Budget capacity;
    capacity.number_bits = kDevelopmentCheckNumberBits;
    const std::optional<std::uint64_t> k = w.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
    std::expected<math::Integer, math::Error> power =
        k.has_value() ? math::pow(math::Integer(2), *k, capacity) : std::unexpected(math::Error{});
    if (!power.has_value()) {
      return reportInternalError(
          queries_.terms().here(), "checking the termination order",
          math::internal_error(std::format("A weight of the termination order, 2 to the power {}, is past the "
                                           "development check's fixed limit of {} bits",
                                           w.text(), capacity.number_bits))
              .error());
    }
    return *std::move(power);
  }

  // The sides e names, as written: kRows for comp's row variable, kCols for its column variable. Mixed is named, not
  // read: the rules split and distribute formulas as written.
  std::uint8_t sides(math::ExprId root) {
    if (const auto found = sides_.find(root.value()); found != sides_.end()) {
      return found->second;
    }
    using Frame = TraversalFrame<math::ExprId, std::uint8_t>; // formulas nested at any depth
    return Frame::run(root, [&](math::ExprId e) -> Frame {
      if (const auto found = sides_.find(e.value()); found != sides_.end()) {
        co_return found->second;
      }
      const math::Formula &f = math::node(queries_.formulas(), e);
      std::uint8_t out = 0;
      if (f.op == math::FormulaOp::variable && f.bound == 0) {
        out = f.name == comp_.row ? kRows : f.name == comp_.col ? kCols : 0;
      }
      for (const math::ExprId arg : f.args) {
        out |= co_await arg;
      }
      co_return sides_.try_emplace(e.value(), out).first->second;
    });
  }
  // [v = e], either way round, v an axis of one side's variable and e naming the other side only.
  bool structuralPin(math::ExprId e) {
    const math::Formula &f = math::node(queries_.formulas(), e);
    if (f.op != math::FormulaOp::eq) {
      return false;
    }
    for (const auto &[v, other] : {std::pair{f.args[0], f.args[1]}, std::pair{f.args[1], f.args[0]}}) {
      const math::Formula &x = math::node(queries_.formulas(), v);
      if (x.op != math::FormulaOp::variable || x.bound != 0) {
        continue;
      }
      const std::uint8_t side = x.name == comp_.row ? kRows : x.name == comp_.col ? kCols : 0;
      if (side != 0 && sides(other) == (side == kRows ? kCols : kRows)) {
        return true;
      }
    }
    return false;
  }

  Queries &queries_;
  const Term &comp_;
  llvm::DenseMap<std::uint64_t, math::Integer> weights_;
  llvm::DenseMap<std::uint32_t, std::uint8_t> sides_;
};

} // namespace

mlir::FailureOr<math::Integer> mixedWeight(Queries &queries, const Term &comp) {
  return Weigher(queries, comp).weight(comp.formula, true);
}

} // namespace marble::normalize
