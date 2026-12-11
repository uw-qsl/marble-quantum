// ≈, decided structurally: terms by kind and shape, chains flattened, summands matched in any order, bound names
// renamed, and formulas compared through their canonical forms; every verdict memoized.

#include "Equivalence.h"
#include "marble/Support/Check.h"

#include <algorithm>

#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {

void Equivalence::flattened(TermId t, Kind kind, llvm::SmallVectorImpl<TermId> &out) const {
  if (comparison_ == Comparison::upToBoundNames) { // the operands as they are: the nesting counts
    llvm::append_range(out, queries_.terms().at(t).operands);
    return;
  }
  llvm::SmallVector<TermId, 8> waiting{t}; // the operands still to flatten, the leftmost on top: in order, at any depth
  while (!waiting.empty()) {
    const TermId next = waiting.pop_back_val();
    const Term &term = queries_.terms().at(next);
    if (term.kind != kind) {
      out.push_back(next);
    } else {
      waiting.append(term.operands.rbegin(), term.operands.rend());
    }
  }
}

mlir::FailureOr<bool> Equivalence::sameShape(ShapeType a, ShapeType b) {
  if (a == b) {
    return true;
  }
  if (comparison_ == Comparison::upToBoundNames || a.getSizes().size() != b.getSizes().size()) {
    return false;
  }
  const Term unit{
      .kind = Kind::comp,
      .type = MatrixType::get(a.getContext(), ShapeType::get(a.getContext(), {}), ShapeType::get(a.getContext(), {}))};
  for (std::size_t k = 0; k < a.getSizes().size(); ++k) {
    Term scope = unit;
    scope.row = queries_.probe() + "r"; // sizes read no variable: any names do
    scope.col = queries_.probe() + "c";
    mlir::FailureOr<bool> equal = queries_.equal(scope, {}, a.getSizes()[k], b.getSizes()[k]);
    if (mlir::failed(equal) || !*equal) {
      return equal;
    }
  }
  return true;
}

mlir::FailureOr<bool> Equivalence::sameFormula(const Term &scope, const Env &env, math::ExprId a, math::ExprId b,
                                               const Renaming &names) {
  std::vector<math::Substitution> renames;
  math::Formulas &formulas = queries_.formulas();
  for (const auto &[from, to] : names) {
    if (from == to) {
      continue;
    }
    MARBLE_CHECK(image,
                 queries_.answered(math::formula(formulas, math::Formula{.op = math::FormulaOp::variable, .name = to},
                                                 queries_.dialect().getBudget())));
    renames.push_back(math::Substitution{.name = from, .image = *image});
  }
  mlir::FailureOr<math::ExprId> renamed =
      renames.empty() ? mlir::FailureOr<math::ExprId>(b)
                      : queries_.answered(math::substitute(formulas, b, renames, queries_.dialect().getBudget()));
  MARBLE_CHECK_OK(renamed);
  if (*renamed == a || comparison_ == Comparison::upToBoundNames) {
    return *renamed == a;
  }
  return queries_.equal(scope, env, a, *renamed);
}

std::uint32_t Equivalence::intern(const Renaming &names) {
  return renamings_.try_emplace(names, static_cast<std::uint32_t>(renamings_.size())).first->second;
}

namespace {

// A family against a key made of it (reach left out), as FamilyKey's order reads it.
std::strong_ordering order(const FamilyKey &k, const Family &f) {
  if (const std::strong_ordering c = k.name <=> f.name; c != 0) {
    return c;
  }
  if (const std::strong_ordering c = std::compare_three_way{}(k.shape, f.shape.getAsOpaquePointer()); c != 0) {
    return c;
  }
  return std::tie(k.sum, k.direct) <=> std::tie(f.sum, f.direct);
}

std::strong_ordering order(const std::vector<FamilyKey> &a, const Env &b) {
  for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
    if (const std::strong_ordering c = order(a[i], b[i]); c != 0) {
      return c;
    }
  }
  return a.size() <=> b.size();
}

} // namespace

bool Equivalence::EnvOrder::operator()(const std::vector<FamilyKey> &a, const Env &b) const { return order(a, b) < 0; }
bool Equivalence::EnvOrder::operator()(const Env &a, const std::vector<FamilyKey> &b) const { return order(b, a) > 0; }

std::uint32_t Equivalence::intern(const Env &env) {
  if (const auto found = envs_.find(env); found != envs_.end()) {
    return found->second;
  }
  std::vector<FamilyKey> key;
  key.reserve(env.size());
  for (const Family &f : env) {
    key.push_back(FamilyKey{.name = f.name, .shape = f.shape.getAsOpaquePointer(), .sum = f.sum, .direct = f.direct});
  }
  return envs_.emplace(std::move(key), static_cast<std::uint32_t>(envs_.size())).first->second;
}

mlir::FailureOr<bool> Equivalence::equivalent(TermId a, TermId b, const Env &env) { return same(a, b, env, {}); }

mlir::FailureOr<bool> Equivalence::same(TermId a, TermId b, const Env &env, const Renaming &names) {
  const bool renamed = std::ranges::any_of(names, [](const auto &n) { return n.first != n.second; });
  if (a == b && !renamed) {
    return true; // no walk
  }
  if (const auto found = memo_.find(std::make_tuple(a.value, b.value, intern(names), intern(env)));
      found != memo_.end()) {
    return found->second; // decided before: no walk
  }
  return Traversal<mlir::FailureOr<bool>>::run(visit(&Equivalence::sameStep, this, a, b, env, names));
}

Traversal<mlir::FailureOr<bool>> Equivalence::sameStep(TermId a, TermId b, const Env &env, const Renaming &names) {
  const bool renamed = std::ranges::any_of(names, [](const auto &n) { return n.first != n.second; });
  if (a == b && !renamed) {
    co_return true;
  }
  const auto key = std::make_tuple(a.value, b.value, intern(names), intern(env));
  if (const auto found = memo_.find(key); found != memo_.end()) {
    co_return found->second;
  }
  const auto done = [&](bool out) { return memo_.try_emplace(key, out).first->second; };
  const Term x = queries_.terms().at(a); // copies: formulas and terms grow below
  const Term y = queries_.terms().at(b);
  if (x.kind != y.kind) {
    co_return done(false);
  }
  mlir::FailureOr<bool> rows = sameShape(x.type.getRows(), y.type.getRows());
  mlir::FailureOr<bool> cols = mlir::failed(rows) ? rows : sameShape(x.type.getCols(), y.type.getCols());
  if (mlir::failed(cols) || !*rows || !*cols) {
    co_return mlir::failed(cols) ? cols : mlir::FailureOr<bool>(done(false));
  }
  switch (x.kind) {
  case Kind::comp: {
    Renaming inner = names;
    inner.emplace_back(y.row, x.row);
    inner.emplace_back(y.col, x.col);
    mlir::FailureOr<bool> out = sameFormula(x, env, x.formula, y.formula, inner);
    co_return mlir::failed(out) ? out : mlir::FailureOr<bool>(done(*out));
  }
  case Kind::scale: {
    if (unitRow_.empty()) {
      unitRow_ = queries_.fresh("w");
      unitCol_ = queries_.fresh("w");
    }
    const ShapeType unit = ShapeType::get(x.type.getContext(), {});
    const Term scope{
        .kind = Kind::comp, .type = MatrixType::get(x.type.getContext(), unit, unit), .row = unitRow_, .col = unitCol_};
    mlir::FailureOr<bool> factor = sameFormula(scope, env, x.formula, y.formula, names);
    if (mlir::failed(factor) || !*factor) {
      co_return mlir::failed(factor) ? factor : mlir::FailureOr<bool>(done(false));
    }
    mlir::FailureOr<bool> out =
        co_await visit(&Equivalence::sameStep, this, x.operands.front(), y.operands.front(), env, names);
    co_return mlir::failed(out) ? out : mlir::FailureOr<bool>(done(*out));
  }
  case Kind::sum:
  case Kind::dsum: {
    mlir::FailureOr<bool> shape = sameShape(x.shape, y.shape);
    if (mlir::failed(shape) || !*shape) {
      co_return mlir::failed(shape) ? shape : mlir::FailureOr<bool>(done(false));
    }
    Env inner = env;
    inner.push_back(Family{.name = x.var, .shape = x.shape, .sum = x.kind == Kind::sum});
    Renaming bound = names;
    bound.emplace_back(y.var, x.var);
    mlir::FailureOr<bool> out =
        co_await visit(&Equivalence::sameStep, this, x.operands.front(), y.operands.front(), inner, bound);
    co_return mlir::failed(out) ? out : mlir::FailureOr<bool>(done(*out));
  }
  case Kind::matmul:
  case Kind::kron: {
    llvm::SmallVector<TermId> p;
    llvm::SmallVector<TermId> q;
    flattened(a, x.kind, p);
    flattened(b, x.kind, q);
    if (p.size() != q.size()) {
      co_return done(false);
    }
    for (std::size_t i = 0; i < p.size(); ++i) {
      mlir::FailureOr<bool> out = co_await visit(&Equivalence::sameStep, this, p[i], q[i], env, names);
      if (mlir::failed(out) || !*out) {
        co_return mlir::failed(out) ? out : mlir::FailureOr<bool>(done(false));
      }
    }
    co_return done(true);
  }
  case Kind::add: {
    llvm::SmallVector<TermId> p;
    llvm::SmallVector<TermId> q;
    flattened(a, Kind::add, p);
    flattened(b, Kind::add, q);
    if (p.size() != q.size()) {
      co_return done(false);
    }
    if (comparison_ == Comparison::upToBoundNames) { // the summands in their order
      for (std::size_t i = 0; i < p.size(); ++i) {
        MARBLE_CO_CHECK(out, co_await visit(&Equivalence::sameStep, this, p[i], q[i], env, names));
        if (!*out) {
          co_return done(false);
        }
      }
      co_return done(true);
    }
    std::vector<bool> used(q.size(), false); // ≈ is an equivalence, so a greedy match finds one where any does
    for (const TermId s : p) {
      bool found = false;
      for (std::size_t j = 0; j < q.size() && !found; ++j) {
        if (used[j]) {
          continue;
        }
        MARBLE_CO_CHECK(out, co_await visit(&Equivalence::sameStep, this, s, q[j], env, names));
        used[j] = *out;
        found = *out;
      }
      if (!found) {
        co_return done(false);
      }
    }
    co_return done(true);
  }
  }
  co_return done(false);
}

} // namespace marble::normalize
