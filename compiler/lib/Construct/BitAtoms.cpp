// The bit view (BitFactors.h's bitOf), and a formula read through bit k of x and of y (bitBodies; binderBits, a
// binder's body, its bound k a free probe): each subformula that reads x, y or k must be bit k of x or of y, as the
// language writes a bit or by formula equality in the scope, or read them only through its parts. Those atoms are then
// given the literals a and b (math::replace: an atom reads no bound variable), and each of the four bodies must be
// closed.

#include "Construct/BitFactors.h"
#include "marble/Support/Check.h"

#include <bit>

#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {
namespace {

using math::ExprId;
using math::FormulaOp;

// The atoms of one opened body: bit k of x (found[0]) and of y (found[1]).
class BitReads {
public:
  BitReads(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, ExprId k,
           std::array<ExprId, 2> refs, std::array<std::string, 3> names)
      : cx_(cx), comp_(comp), env_(env), fs_(cx.queries.formulas()), k_(k), refs_(refs), names_(std::move(names)) {}

  // Whether e reads x, y and k only through the atoms, those collected.
  mlir::FailureOr<bool> through(ExprId e);
  // through's step on the shared frames: formulas nested at any depth.
  Traversal<mlir::FailureOr<bool>> throughStep(ExprId e);

  std::array<std::vector<ExprId>, 2> found;

private:
  // The side (0 the row, 1 the column) whose bit k e is, or nullopt: as the language writes a bit (bitOf) at a place
  // equal to k, or equal to (v >> k) & 1.
  mlir::FailureOr<std::optional<std::size_t>> sideOf(ExprId e);

  MatchContext &cx_;
  const normalize::Term &comp_;
  const normalize::Env &env_; // the opened binder's
  math::Formulas &fs_;
  ExprId k_;
  std::array<ExprId, 2> refs_;       // (x >> k) & 1, (y >> k) & 1
  std::array<std::string, 3> names_; // x, y, k
};

mlir::FailureOr<std::optional<std::size_t>> BitReads::sideOf(ExprId e) {
  using Out = std::optional<std::size_t>;
  if (math::free_bound(fs_, e) != 0 || math::sort(fs_, e) != math::Sort::index) {
    return Out();
  }
  for (std::size_t side = 0; side < 2; ++side) {
    MARBLE_CHECK(place, bitOf(cx_, e, names_[side]));
    if (place->has_value()) {
      MARBLE_CHECK(at, cx_.queries.equal(comp_, env_, **place, k_));
      return *at ? Out(side) : Out();
    }
  }
  for (std::size_t side = 0; side < 2; ++side) {
    MARBLE_CHECK(same, cx_.queries.equal(comp_, env_, e, refs_[side]));
    if (*same) {
      return Out(side);
    }
  }
  return Out();
}

mlir::FailureOr<bool> BitReads::through(ExprId e) {
  return Traversal<mlir::FailureOr<bool>>::run(marble::visit(&BitReads::throughStep, this, e));
}

Traversal<mlir::FailureOr<bool>> BitReads::throughStep(ExprId e) {
  const std::vector<std::string> read = math::free_variables(fs_, e);
  if (std::ranges::none_of(read, [&](const std::string &v) { return llvm::is_contained(names_, v); })) {
    co_return true;
  }
  MARBLE_CO_CHECK(side, sideOf(e));
  if (side->has_value()) {
    if (!llvm::is_contained(found[**side], e)) {
      found[**side].push_back(e);
    }
    co_return true;
  }
  const math::Formula node = math::node(fs_, e); // a copy: the arena grows as equal() asks
  if (node.args.empty() || node.op == FormulaOp::sum || node.op == FormulaOp::prod) {
    co_return false; // x, y or k itself, or under a binder of its own
  }
  for (const ExprId a : node.args) {
    mlir::FailureOr<bool> ok = (co_await marble::visit(&BitReads::throughStep, this, a));
    if (mlir::failed(ok) || !*ok) {
      co_return ok;
    }
  }
  co_return true;
}

} // namespace

mlir::FailureOr<std::optional<ExprId>> shiftOf(MatchContext &cx, ExprId e, const std::string &v) {
  using Out = std::optional<ExprId>;
  const math::Formulas &fs = cx.queries.formulas();
  if (math::is_free_variable(fs, e, v)) {
    return cx.build.integer(0); // v itself: v >> 0
  }
  const math::Formula &f = math::node(fs, e);
  if (f.args.size() != 2 || !math::is_free_variable(fs, f.args[0], v)) {
    return Out();
  }
  if (f.op == FormulaOp::shr) {
    return Out(f.args[1]);
  }
  if (f.op != FormulaOp::div) {
    return Out();
  }
  const math::Formula &by = math::node(fs, f.args[1]);
  if (by.op == FormulaOp::pow && by.args.size() == 2 && math::node(fs, by.args[0]).op == FormulaOp::integer &&
      math::node(fs, by.args[0]).number == math::Rational(2)) {
    // an index power, its exponent an integer: x div 2^(1/2) is no shift
    return math::sort(fs, by.args[1]) == math::Sort::index ? Out(by.args[1]) : Out();
  }
  const std::optional<std::uint64_t> n =
      by.op == FormulaOp::integer ? by.number.numerator().as_natural_at_most(std::numeric_limits<std::uint64_t>::max())
                                  : std::nullopt;
  if (!n || !std::has_single_bit(*n)) {
    return Out();
  }
  return cx.build.integer(std::countr_zero(*n)); // v div 2^m, 2^m a literal
}

mlir::FailureOr<std::optional<ExprId>> bitOf(MatchContext &cx, ExprId e, const std::string &v) {
  const math::Formulas &fs = cx.queries.formulas();
  const auto literal = [&](ExprId a, std::int64_t n) {
    const math::Formula &f = math::node(fs, a);
    return f.op == FormulaOp::integer && f.number == math::Rational(n);
  };
  const math::Formula &top = math::node(fs, e);
  std::optional<ExprId> shifted; // v >> k or v div 2^k, or v itself
  if (top.op == FormulaOp::bit_and && top.args.size() == 2) {
    shifted = literal(top.args[1], 1) ? top.args[0] : literal(top.args[0], 1) ? top.args[1] : std::optional<ExprId>();
  } else if (top.op == FormulaOp::mod && top.args.size() == 2 && literal(top.args[1], 2)) {
    shifted = top.args[0];
  }
  return shifted ? shiftOf(cx, *shifted, v) : mlir::FailureOr<std::optional<ExprId>>(std::optional<ExprId>());
}

namespace {

// e read through bit k of x and of y, x and y the comprehension's row and column and k a formula (a binder's probe
// named `kName`, or closed, `kName` empty): e at the four bit pairs, closed formulas in BitTable's order; nullopt where
// e reads x, y or k otherwise (each subformula that reads them bit k of one, by bitOf or by formula equality, or
// reading them only through its parts) or reads any other variable.
mlir::FailureOr<std::optional<std::array<ExprId, 4>>> bitBodies(MatchContext &cx, const normalize::Term &comp,
                                                                const normalize::Env &env, ExprId e, ExprId k,
                                                                const std::string &kName) {
  using Out = std::optional<std::array<ExprId, 4>>;
  math::Formulas &fs = cx.queries.formulas();
  MARBLE_CHECK(one, cx.build.integer(1));
  std::array<ExprId, 2> refs{};
  std::array<ExprId, 2> literals{}; // 0 and 1
  for (std::size_t side = 0; side < 2; ++side) {
    mlir::FailureOr<ExprId> v = cx.build.variable(side == 0 ? comp.row : comp.col);
    mlir::FailureOr<ExprId> shifted = mlir::failed(v)
                                          ? mlir::FailureOr<ExprId>(mlir::failure())
                                          : cx.build.formula(math::Formula{.op = FormulaOp::shr, .args = {*v, k}});
    mlir::FailureOr<ExprId> bit =
        mlir::failed(shifted) ? mlir::FailureOr<ExprId>(mlir::failure())
                              : cx.build.formula(math::Formula{.op = FormulaOp::bit_and, .args = {*shifted, *one}});
    mlir::FailureOr<ExprId> literal = cx.build.integer(static_cast<std::int64_t>(side));
    if (mlir::failed(bit) || mlir::failed(literal)) {
      return mlir::failure();
    }
    refs[side] = *bit;
    literals[side] = *literal;
  }
  BitReads reads(cx, comp, env, k, refs, {comp.row, comp.col, kName});
  mlir::FailureOr<bool> ok = reads.through(e);
  if (mlir::failed(ok) || !*ok) {
    return mlir::failed(ok) ? mlir::FailureOr<Out>(mlir::failure()) : Out();
  }
  std::array<ExprId, 4> out{};
  for (std::size_t i = 0; i < kBitPairs.size(); ++i) {
    std::vector<std::pair<ExprId, ExprId>> images;
    for (std::size_t side = 0; side < 2; ++side) {
      const std::int64_t bit = side == 0 ? kBitPairs[i].first : kBitPairs[i].second;
      for (const ExprId read : reads.found[side]) {
        images.emplace_back(read, literals[bit]);
      }
    }
    MARBLE_CHECK(body, cx.queries.answered(math::replace(fs, e, images)));
    if (math::free_bound(fs, *body) != 0 || !math::free_variables(fs, *body).empty()) {
      return Out(); // a family's index, or a variable no atom held
    }
    out[i] = *body;
  }
  return Out(out);
}

} // namespace

mlir::FailureOr<std::optional<BinderBits>> binderBits(MatchContext &cx, const normalize::Term &comp,
                                                      const normalize::Env &env, ExprId binder) {
  using Out = std::optional<BinderBits>;
  const math::Formula node = math::node(cx.queries.formulas(), binder);
  if ((node.op != FormulaOp::sum && node.op != FormulaOp::prod) || node.shape.size() != 1 || node.args.size() != 1) {
    return Out();
  }
  mlir::FailureOr<math::PolyId> extent = cx.queries.canonicalIn(comp, env, node.shape.front());
  mlir::FailureOr<normalize::Queries::Opened> opened = cx.queries.opened(binder, env);
  if (mlir::failed(extent) || mlir::failed(opened)) {
    return mlir::failure();
  }
  const std::string probe = opened->probe();
  mlir::FailureOr<ExprId> k = cx.build.variable(probe);
  mlir::FailureOr<std::optional<std::array<ExprId, 4>>> bodies =
      mlir::failed(k) ? mlir::FailureOr<std::optional<std::array<ExprId, 4>>>(mlir::failure())
                      : bitBodies(cx, comp, opened->env, opened->body, *k, probe);
  if (mlir::failed(bodies) || !bodies->has_value()) {
    return mlir::failed(bodies) ? mlir::FailureOr<Out>(mlir::failure()) : Out();
  }
  return Out(BinderBits{.bodies = **bodies, .bits = *extent});
}

} // namespace marble::construct
