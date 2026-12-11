// The shapes the rules recognize in a comprehension's body (Queries.h): pins, diagonals, identities and maps; the
// components of its axes, along which the Kronecker split splits it; and a product's factors separated by the side
// they read.

#include "marble/Support/Check.h"
#include <algorithm>
#include <map>

#include "Normalize/IntervalPartitions.h"
#include "Normalize/RuleBuilds.h"
#include "Queries.h"
#include "RuleReads.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/Interval.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {
namespace {

// An axis of a variable as a formula names it: its number, or every axis (the whole variable over several).
using Slot = Queries::Slot;
using Pin = Queries::Pin;

std::optional<Slot> slotOf(const math::Formula &v, llvm::StringRef name, std::size_t axes) {
  if (v.op != math::FormulaOp::variable || v.bound != 0 || v.name != name || v.path.size() > 1) {
    return std::nullopt;
  }
  if (v.path.empty()) {
    return axes == 1 ? Slot{} : Slot{.whole = true};
  }
  if (v.path[0] < 1 || v.path[0] > axes) {
    return std::nullopt;
  }
  return Slot{.axis = v.path[0] - 1};
}

std::optional<Pin> pinOf(const math::Formulas &formulas, math::ExprId f, llvm::StringRef side, std::size_t axes) {
  const math::Formula &bracket = math::node(formulas, f);
  if (bracket.op != math::FormulaOp::eq) {
    return std::nullopt;
  }
  for (std::size_t i = 0; i < 2; ++i) {
    // A variable can equal e only where e is an integer, so a pin's image must be an integer by its form: [k = 0.5]
    // pins no k, and Σk [0.5 = k]·(−6) is 0, not −6.
    if (const std::optional<Slot> slot = slotOf(math::node(formulas, bracket.args[i]), side, axes);
        slot.has_value() && math::integral(formulas, bracket.args[1 - i])) {
      return Pin{.slot = *slot, .image = bracket.args[1 - i]};
    }
  }
  return std::nullopt;
}

// Marks the axes a slot names; false when one was already marked.
bool mark(std::vector<bool> &marked, const Slot &slot) {
  if (slot.whole) {
    const bool fresh = std::ranges::none_of(marked, [](bool m) { return m; });
    std::ranges::fill(marked, true);
    return fresh;
  }
  const bool fresh = !marked[slot.axis];
  marked[slot.axis] = true;
  return fresh;
}

} // namespace

std::optional<Queries::Pin> Queries::pinOn(math::ExprId f, llvm::StringRef name, std::size_t axes) const {
  return pinOf(formulas(), f, name, axes);
}

mlir::FailureOr<bool> Queries::isDiagonal(const Term &comp, const Env &env) {
  return diagonal(comp, env, /*weighted=*/true);
}

mlir::FailureOr<bool> Queries::isIdentity(TermId t, const Env &env) {
  if (const Term &term = terms().at(t); term.kind != Kind::kron) { // no ⊗ to walk
    return term.kind == Kind::comp ? diagonal(term, env, /*weighted=*/false) : mlir::FailureOr<bool>(false);
  }
  using Frame = TraversalFrame<TermId, mlir::FailureOr<bool>>; // ⊗s nested at any depth
  return Frame::run(t, [&](TermId current) -> Frame {
    const Term &term = terms().at(current); // safe to hold: terms never move once made
    if (term.kind == Kind::comp) {
      co_return diagonal(term, env, /*weighted=*/false);
    }
    if (term.kind != Kind::kron || compilerFault(CompilerFault::identity_one_comprehension)) {
      co_return false;
    }
    for (const TermId factor : term.operands) {
      mlir::FailureOr<bool> identity = co_await factor;
      if (mlir::failed(identity) || !*identity) {
        co_return identity;
      }
    }
    co_return true;
  });
}

mlir::FailureOr<bool> Queries::isIdentityOnSupport(TermId t, const Env &env) {
  const auto &term = terms().at(t);
  if (term.kind == Kind::comp && term.type.getRows() == term.type.getCols() &&
      math::node(formulas(), term.formula).op != math::FormulaOp::eq) {
    const auto support = math::as_guard_support(formulas(), term.formula);
    if (support && support->comparison && support->comparison->op == math::FormulaOp::eq &&
        support->comparison->compares_free_variables(formulas(), term.row, term.col)) {
      return true;
    }
  }
  return isIdentity(t, env);
}

mlir::FailureOr<bool> Queries::diagonal(const Term &comp, const Env &env, bool weighted) {
  MARBLE_CHECK(weight, diagonalWeight(comp, env));
  return weight->has_value() && (weighted || (*weight)->empty());
}

bool isComprehensionAxis(const Term &entry, const math::Axis &axis) {
  return (axis.name == entry.row && math::path_names_component(axis.path, entry.type.getRows().getSizes().size())) ||
         (axis.name == entry.col && math::path_names_component(axis.path, entry.type.getCols().getSizes().size()));
}

mlir::FailureOr<std::optional<math::IntervalPartitionProduct>>
readIntervalPartitions(Queries &queries, const Term &entry, const Env &env, llvm::ArrayRef<math::ExprId> factors,
                       bool diagonal) {
  MARBLE_CHECK(environment, queries.scopeOf(entry, env));
  const auto read = [&](llvm::ArrayRef<math::ExprId> written) {
    return queries.answered(
        math::interval_partition_product(queries.context(), queries.formulas(), *environment, written));
  };
  MARBLE_CHECK(product, read(factors));
  if (!*product && diagonal) {
    Build build(queries);
    llvm::SmallVector<math::ExprId> onRow;
    for (const auto factor : factors) {
      const auto op = math::node(queries.formulas(), factor).op;
      if (op != math::FormulaOp::add && op != math::FormulaOp::sub) {
        return std::optional<math::IntervalPartitionProduct>{};
      }
      MARBLE_CHECK(part, renamed(build, factor, entry.col, entry.row));
      onRow.push_back(*part);
    }
    product = read(onRow);
    MARBLE_CHECK_OK(product);
  }
  if (!*product || !isComprehensionAxis(entry, (*product)->axis)) {
    return std::optional<math::IntervalPartitionProduct>{};
  }
  return *std::move(product);
}

mlir::FailureOr<std::optional<std::vector<math::ExprId>>> Queries::diagonalWeight(const Term &comp, const Env &env) {
  const ComprehensionKey key{comp.formula.value(), comp.type.getAsOpaquePointer(), comp.row, comp.col,
                             environmentKey(env)};
  if (const auto found = diagonalWeights_.find(key); found != diagonalWeights_.end()) {
    return found->second;
  }
  MARBLE_CHECK(weight, diagonalWeightOf(comp, env));
  if (declarationAnswersInCheck_ == nullptr) {
    diagonalWeights_.try_emplace(key, *weight);
  }
  return *std::move(weight);
}

mlir::FailureOr<std::optional<std::vector<math::ExprId>>> Queries::diagonalWeightOf(const Term &comp, const Env &env) {
  using Out = std::optional<std::vector<math::ExprId>>;
  const llvm::ArrayRef<math::ExprId> rows = comp.type.getRows().getSizes();
  const llvm::ArrayRef<math::ExprId> cols = comp.type.getCols().getSizes();
  if (rows.size() != cols.size()) {
    return Out();
  }
  for (const auto [r, c] : llvm::zip_equal(rows, cols)) {
    MARBLE_CHECK(same, equal(comp, env, r, c));
    if (!*same) {
      return Out();
    }
  }
  MARBLE_CHECK(parts, factors(comp, env, comp.formula));
  std::vector<bool> pinned(rows.size(), false);
  std::vector<math::ExprId> weight;
  for (const math::ExprId f : *parts) {
    const std::optional<Pin> pin = pinOn(f, comp.row, rows.size());
    if (pin.has_value() && slotOf(math::node(formulas(), pin->image), comp.col, cols.size()) == pin->slot &&
        mark(pinned, pin->slot)) {
      continue;
    }
    MARBLE_CHECK(read, reading(comp, env, f));
    if (*read == math::Reading::mixed) {
      return Out();
    }
    weight.push_back(f);
  }
  return std::ranges::all_of(pinned, [](bool p) { return p; }) ? Out(std::move(weight)) : Out();
}

namespace {

mlir::FailureOr<bool> readMap(Queries &queries, const Term &comp, const Env &env, bool permitsClosedImages,
                              std::optional<bool> outputIsColumns) {
  MARBLE_CHECK(parts, queries.factors(comp, env, comp.formula));
  // A pin of each of `side`'s axes and no other factor, each image reading the other side or nothing.
  const auto pinsAll = [&](const std::string &side, std::size_t axes, math::Reading other) -> mlir::FailureOr<bool> {
    std::vector<bool> seen(axes, false);
    for (const math::ExprId f : *parts) {
      const std::optional<Pin> pin = queries.pinOn(f, side, axes);
      if (!pin.has_value() || !mark(seen, pin->slot)) {
        return false;
      }
      MARBLE_CHECK(read, queries.reading(comp, env, pin->image));
      if (*read != other && (!permitsClosedImages || *read != math::Reading::closed)) {
        return false;
      }
    }
    return std::ranges::all_of(seen, [](bool s) { return s; });
  };
  if (outputIsColumns == false) {
    return pinsAll(comp.row, comp.type.getRows().getSizes().size(), math::Reading::column_only);
  }
  mlir::FailureOr<bool> columns = pinsAll(comp.col, comp.type.getCols().getSizes().size(), math::Reading::row_only);
  if (mlir::failed(columns) || *columns || outputIsColumns == true) {
    return columns;
  }
  return pinsAll(comp.row, comp.type.getRows().getSizes().size(), math::Reading::column_only);
}

} // namespace

mlir::FailureOr<bool> strictMapTo(Queries &queries, const Term &comp, const Env &env, bool outputIsColumns) {
  return readMap(queries, comp, env, false, outputIsColumns);
}

mlir::FailureOr<bool> Queries::map(const Term &comp, const Env &env, Images images) {
  return readMap(*this, comp, env, images == Images::otherOrClosed, std::nullopt);
}

mlir::FailureOr<std::optional<Separation>> separate(Queries &queries, const Term &comp, const Env &env,
                                                    llvm::ArrayRef<math::ExprId> factors) {
  Separation out;
  for (const math::ExprId f : factors) {
    MARBLE_CHECK(read, queries.reading(comp, env, f));
    if (*read == math::Reading::mixed) {
      return std::optional<Separation>();
    }
    (*read == math::Reading::row_only ? out.row : out.column).push_back(f);
  }
  return std::optional(std::move(out));
}

} // namespace marble::normalize
