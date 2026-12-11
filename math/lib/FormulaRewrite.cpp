// Rewriting formula trees (Rewrite.h): one walk, memoized by node and binder
// depth, that rebuilds the nodes above a variable it replaces and keeps every
// node it cannot change.

#include "marble/math/Rewrite.h"

#include <algorithm>
#include <format>
#include <optional>
#include <utility>

#include <ankerl/unordered_dense.h>

#include "FormulaArena.h"
#include "marble/math/FormulaProjection.h"
#include "marble/math/FunctionRef.h"
#include "marble/math/Interval.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"

namespace marble::math {
namespace {

using Entry = Formulas::Arena::Entry;

bool binds(FormulaOp op) { return op == FormulaOp::sum || op == FormulaOp::prod; }

// What a walk does at a variable `depth` binders inside the formula it began
// at: its replacement, or nullopt to keep it.
using AtVariable = FunctionRef<std::expected<std::optional<ExprId>, Error>(ExprId variable, std::uint32_t depth)>;
// Whether a node reached at `depth` may change, from its free indices and
// whether it reads a free variable: a node that cannot is kept without a visit.
using Touches = FunctionRef<bool(const Entry &entry, std::uint32_t depth)>;

std::expected<ExprId, Error> same_sort(const Formulas &formulas, ExprId original, ExprId result) {
  if (sort(formulas, original) != sort(formulas, result)) {
    return fail(ErrorCode::misuse, std::format("replacement of {} must preserve its sort", text(formulas, original)));
  }
  return result;
}

// Prepare a scalar image in the original scope before lifting it under any
// binders. All occurrences of the same image share the integrality proof and
// the floor node, including occurrences at different binder depths.
class ReplacementImages {
public:
  ReplacementImages(Formulas &formulas, const Budget &budget) : formulas_(formulas), budget_(budget) {}

  std::expected<ExprId, Error> for_node(ExprId original, ExprId image) {
    if (sort(formulas_, original) != Sort::index || sort(formulas_, image) != Sort::scalar) {
      return same_sort(formulas_, original, image);
    }
    if (const auto found = indices_.find(image.value()); found != indices_.end()) {
      return found->second;
    }
    if (!integral(formulas_, image)) {
      return fail(ErrorCode::misuse, std::format("replacement of {} requires a provably integer image",
                                                 text(formulas_, original, budget_)));
    }
    MARBLE_TRY(one, formula(formulas_, Formula{.op = FormulaOp::integer, .number = Rational(1)}, budget_));
    MARBLE_TRY(index, formula(formulas_, Formula{.op = FormulaOp::div, .args = {image, one}}, budget_));
    indices_.emplace(image.value(), index);
    return index;
  }

private:
  Formulas &formulas_;
  const Budget &budget_;
  ankerl::unordered_dense::map<std::uint32_t, ExprId> indices_;
};

class Rewriter {
public:
  Rewriter(Formulas &formulas, const Budget &budget, AtVariable at, Touches touches, const Context *context = nullptr,
           bool readsDepth = true)
      : formulas_(formulas), budget_(budget), at_(at), touches_(touches), context_(context), readsDepth_(readsDepth) {}

  using Memo = ankerl::unordered_dense::map<std::uint64_t, std::uint32_t>;

  std::expected<ExprId, Error> walk(ExprId e, Memo &memo) {
    struct Request {
      ExprId value;
      std::uint32_t depth;
    };
    using Frame = TraversalFrame<Request, std::expected<ExprId, Error>>;
    return Frame::run(Request{.value = e, .depth = 0}, [this, &memo](Request request) -> Frame {
      const auto [value, level] = request;
      if (!touches_(formulas_.arena().at(value), level)) {
        co_return value;
      }
      const std::uint64_t key = (std::uint64_t{value.value()} << 32U) | (readsDepth_ ? level : 0U);
      if (const auto found = memo.find(key); found != memo.end()) {
        co_return ExprId(found->second);
      }
      const Formula &original = node(formulas_, value);
      if (context_ != nullptr) {
        MARBLE_CO_RETURN_IF_ERROR(
            context_->spend_ops(SaturatingCount(1 + original.args.size()), "projecting formulas"));
      }
      ExprId out = value;
      if (original.op == FormulaOp::variable) {
        MARBLE_CO_TRY(image, (at_(value, level)));
        out = image.value_or(value);
      } else {
        Formula f = original;
        const std::uint32_t inner = binds(f.op) ? level + 1 : level; // a binder's shape reads no variable
        bool changed = false;
        for (ExprId &arg : f.args) {
          MARBLE_CO_TRY(next, (co_await Request{.value = arg, .depth = inner}));
          changed = changed || next != arg;
          arg = next;
        }
        if (changed) {
          auto answer = formula(formulas_, std::move(f), budget_);
          if (!answer) {
            co_return std::unexpected(std::move(answer).error());
          }
          MARBLE_CO_ASSIGN_OR_RETURN(out, same_sort(formulas_, value, *answer));
        }
      }
      memo.emplace(key, out.value());
      co_return out;
    });
  }

private:
  Formulas &formulas_;
  const Budget &budget_;
  AtVariable at_;
  Touches touches_;
  const Context *context_;
  bool readsDepth_;
};

// Place images under additional binders. All images lifted by the same amount
// share the memo of shifted subformulas.
class LiftedImages {
public:
  LiftedImages(Formulas &formulas, const Budget &budget, const Context *context = nullptr)
      : formulas_(formulas), budget_(budget), context_(context) {}

  std::expected<ExprId, Error> at_depth(ExprId image, std::uint32_t by) {
    if (by == 0 || free_bound(formulas_, image) == 0) {
      return image;
    }
    const auto at = [&](ExprId variable, std::uint32_t depth) -> std::expected<std::optional<ExprId>, Error> {
      const Formula &v = node(formulas_, variable);
      if (v.bound <= depth) {
        return std::nullopt;
      }
      Formula moved = v;
      moved.bound += by;
      return formula(formulas_, std::move(moved), budget_);
    };
    const auto touches = [](const Entry &entry, std::uint32_t depth) { return entry.free_bound > depth; };
    return Rewriter(formulas_, budget_, at, touches, context_).walk(image, byShift_[by]);
  }

private:
  Formulas &formulas_;
  const Budget &budget_;
  const Context *context_;
  llvm::SmallDenseMap<std::uint32_t, Rewriter::Memo, 4> byShift_;
};

// The component `path` of a variable's image (Substitution): a variable's own
// component, a tuple's item, or else the projection.
std::expected<ExprId, Error> component(Formulas &formulas, ExprId image, std::span<const std::uint32_t> path,
                                       const Budget &budget) {
  if (path.empty()) {
    return image;
  }
  const Formula &f = node(formulas, image);
  if (f.op == FormulaOp::variable && f.path.empty()) {
    Formula projected = f;
    projected.path.assign(path.begin(), path.end());
    return formula(formulas, std::move(projected), budget);
  }
  if (f.op == FormulaOp::tuple && path.size() == 1 && path[0] >= 1 && path[0] <= f.args.size()) {
    return f.args[path[0] - 1];
  }
  return formula(formulas, Formula{.op = FormulaOp::project, .args = {image}, .path = {path.begin(), path.end()}},
                 budget);
}

class SubstitutionReader {
public:
  SubstitutionReader(Formulas &formulas, std::span<const Substitution> substitutions, const Budget &budget,
                     const Context *context = nullptr)
      : formulas_(formulas), substitutions_(substitutions), budget_(budget), images_(formulas, budget),
        lifted_(formulas, budget, context) {
    for (const auto [position, substitution] : llvm::enumerate(substitutions)) {
      positions_.try_emplace({substitution.name, substitution.path}, position);
      readsDepth_ |= free_bound(formulas, substitution.image) != 0;
    }
  }

  std::expected<std::optional<ExprId>, Error> operator()(ExprId original, std::uint32_t depth) {
    const Formula &variable = node(formulas_, original);
    if (variable.bound != 0) {
      return std::nullopt;
    }
    const auto whole = positions_.find({variable.name, {}});
    const auto exact = positions_.find({variable.name, variable.path});
    if (whole == positions_.end() && exact == positions_.end()) {
      return std::nullopt;
    }
    const bool byWhole = whole != positions_.end() && (exact == positions_.end() || whole->second <= exact->second);
    const auto &substitution = substitutions_[byWhole ? whole->second : exact->second];
    const auto path = byWhole ? std::span<const std::uint32_t>(variable.path) : std::span<const std::uint32_t>();
    MARBLE_TRY(part, component(formulas_, substitution.image, path, budget_));
    MARBLE_TRY(image, images_.for_node(original, part));
    return lifted_.at_depth(image, depth);
  }

  [[nodiscard]] bool readsDepth() const { return readsDepth_; }

private:
  using Key = std::pair<llvm::StringRef, llvm::ArrayRef<std::uint32_t>>;
  Formulas &formulas_;
  std::span<const Substitution> substitutions_;
  const Budget &budget_;
  ReplacementImages images_;
  LiftedImages lifted_;
  llvm::SmallDenseMap<Key, std::size_t, 4> positions_;
  bool readsDepth_ = false;
};

constexpr auto reads_free_variable = [](const Entry &entry, std::uint32_t) { return entry.reads_free; };

} // namespace

std::expected<ExprId, Error> substitute(Formulas &formulas, ExprId e, std::span<const Substitution> substitutions,
                                        const Budget &budget) {
  if (substitutions.empty() || !reads_free(formulas, e)) {
    return e;
  }
  SubstitutionReader at(formulas, substitutions, budget);
  Rewriter::Memo memo;
  return Rewriter(formulas, budget, at, reads_free_variable, nullptr, at.readsDepth()).walk(e, memo);
}

std::expected<std::vector<ExprId>, Error> substitute_formulas(const Context &ctx, Formulas &formulas,
                                                              std::span<const ExprId> roots,
                                                              std::span<const Substitution> substitutions) {
  MARBLE_RETURN_IF_ERROR(
      ctx.spend_ops(SaturatingCount(roots.size()) + SaturatingCount(substitutions.size()), "projecting formulas"));
  SubstitutionReader at(formulas, substitutions, ctx.budget(), &ctx);
  Rewriter reader(formulas, ctx.budget(), at, reads_free_variable, &ctx, at.readsDepth());
  Rewriter::Memo memo;
  std::vector<ExprId> images;
  images.reserve(roots.size());
  for (const ExprId root : roots) {
    MARBLE_TRY(image, reader.walk(root, memo));
    images.push_back(image);
  }
  return images;
}

std::expected<ExprId, Error> instantiate(Formulas &formulas, ExprId body, ExprId image, const Budget &budget) {
  ReplacementImages images(formulas, budget);
  LiftedImages lifted(formulas, budget);
  const auto at = [&](ExprId variable, std::uint32_t depth) -> std::expected<std::optional<ExprId>, Error> {
    const Formula &v = node(formulas, variable);
    if (v.bound <= depth) {
      return std::nullopt; // bound inside the body
    }
    if (v.bound == depth + 1) {
      MARBLE_TRY(part, component(formulas, image, v.path, budget));
      MARBLE_TRY(prepared, images.for_node(variable, part));
      return lifted.at_depth(prepared, depth);
    }
    Formula moved = v; // bound outside the binder, which is gone
    moved.bound -= 1;
    return formula(formulas, std::move(moved), budget);
  };
  const auto touches = [](const Entry &entry, std::uint32_t depth) { return entry.free_bound > depth; };
  Rewriter::Memo memo;
  return Rewriter(formulas, budget, at, touches).walk(body, memo);
}

std::expected<ExprId, Error> abstract(Formulas &formulas, ExprId e, std::string_view name, const Budget &budget) {
  const auto at = [&](ExprId variable, std::uint32_t depth) -> std::expected<std::optional<ExprId>, Error> {
    const Formula &v = node(formulas, variable);
    Formula moved = v;
    if (v.bound == 0 && v.name == name) {
      moved.name.clear();
      moved.bound = depth + 1;
    } else if (v.bound > depth) {
      moved.bound += 1;
    } else {
      return std::nullopt;
    }
    return formula(formulas, std::move(moved), budget);
  };
  const auto touches = [](const Entry &entry, std::uint32_t depth) {
    return entry.reads_free || entry.free_bound > depth;
  };
  Rewriter::Memo memo;
  return Rewriter(formulas, budget, at, touches).walk(e, memo);
}

std::expected<ExprId, Error> replace(Formulas &formulas, ExprId e, std::span<const std::pair<ExprId, ExprId>> images,
                                     const Budget &budget) {
  ReplacementImages prepared(formulas, budget);
  ankerl::unordered_dense::map<std::uint32_t, ExprId> image;
  for (const auto &[target, by] : images) {
    if (formulas.arena().at(target).free_bound != 0 || formulas.arena().at(by).free_bound != 0) {
      return fail(ErrorCode::misuse, "replace: a subformula that reads a bound "
                                     "variable means another thing elsewhere");
    }
    image.emplace(target.value(), by);
  }
  ankerl::unordered_dense::map<std::uint32_t, std::uint32_t> memo;
  ankerl::unordered_dense::set<std::uint32_t> replacing; // the subformulas whose images are being walked
  using Frame = TraversalFrame<ExprId, std::expected<ExprId, Error>>;
  return Frame::run(e, [&](ExprId x) -> Frame {
    if (const auto found = memo.find(x.value()); found != memo.end()) {
      co_return ExprId(found->second);
    }
    if (const auto found = image.find(x.value()); found != image.end()) { // its image, walked in turn
      if (!replacing.insert(x.value()).second) {
        co_return fail(ErrorCode::misuse, "replace: an image holds the subformula it replaces");
      }
      MARBLE_CO_TRY(replacement, (co_await found->second));
      MARBLE_CO_TRY(out, prepared.for_node(x, replacement));
      replacing.erase(x.value());
      memo.emplace(x.value(), out.value());
      co_return out;
    }
    Formula f = formulas.arena().at(x).formula;
    bool changed = false;
    for (ExprId &arg : f.args) {
      MARBLE_CO_TRY(next, (co_await arg));
      changed = changed || next != arg;
      arg = next;
    }
    ExprId out = x;
    if (changed) {
      auto answer = formula(formulas, std::move(f), budget);
      if (!answer) {
        co_return std::unexpected(std::move(answer).error());
      }
      MARBLE_CO_ASSIGN_OR_RETURN(out, same_sort(formulas, x, *answer));
    }
    memo.emplace(x.value(), out.value());
    co_return out;
  });
}

std::vector<std::string> free_variables(const Formulas &formulas, ExprId e) {
  std::vector<std::string> out;
  ankerl::unordered_dense::set<std::uint32_t> seen;
  std::vector<ExprId> work = {e};
  while (!work.empty()) {
    const ExprId x = work.back();
    work.pop_back();
    const Entry &entry = formulas.arena().at(x);
    if (!entry.reads_free || !seen.insert(x.value()).second) {
      continue;
    }
    const Formula &f = entry.formula;
    if (f.op == FormulaOp::variable && std::ranges::find(out, f.name) == out.end()) {
      out.push_back(f.name);
    }
    work.insert(work.end(), f.args.rbegin(),
                f.args.rend()); // the first argument next: the tree's order
  }
  return out;
}

} // namespace marble::math
