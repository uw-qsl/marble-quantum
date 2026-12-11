// The scopes a Context answers under (Predicates.h). Each scope is interned, its extents checked and taken as index
// values, and its variables indexed by name, all once per Context, so the decider runs on each extent once rather
// than at every question.

#include <algorithm>
#include <format>
#include <ranges>
#include <string_view>

#include "Canonicalizer.h"
#include "Predicates.h"
#include "ScopeNodes.h"
#include "Store.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {

using Store = Context::Store;

std::expected<void, Error> extent_checked(Context &ctx, std::string_view owner, Owner kind, PolyId extent,
                                          Meter &meter) {
  auto &checked = ctx.store().checked_extents;
  if (checked.find(extent.value()) != checked.end()) {
    return {};
  }
  const std::string_view sigil = kind == Owner::variable ? "$" : "";
  const auto &entry = ctx.store().polys[extent.value()];
  if (entry.reads_a_variable()) {
    return fail(ErrorCode::misuse, std::format("{}{}'s extent {} reads a variable", sigil, owner, ctx.text(extent)));
  }
  MARBLE_TRY(minus, scale(ctx, extent, Rational(-1), &meter));
  MARBLE_TRY(empty, nonneg_polynomial(ctx, minus, meter));
  if (empty == Tri::true_) {
    return fail(ErrorCode::misuse,
                std::format("{}{}'s extent {} is empty on the whole domain", sigil, owner, ctx.text(extent)));
  }
  checked.memoize(extent.value(), true);
  return {};
}

namespace {

// A variable as the scope's entry keys it, with the entry of the scope it extends: one hash and one comparison of a
// name and its extents, whatever the scope's length.
std::uint64_t entry_hash(std::optional<std::uint32_t> parent, const Scope::Variable &variable) {
  return hash_mix(parent.has_value() ? std::uint64_t{*parent} + 2 : 1, structural_hash(variable));
}

// The entry of the scope that ends at `node` (`parent` the entry of the scope before it, none for the first variable),
// made once for the Context: the node, its index values and its name counted among the nodes the Context holds.
std::expected<std::uint32_t, Error> intern_node(Context &ctx, std::optional<std::uint32_t> parent,
                                                const std::shared_ptr<const ScopeNode> &node) {
  Store &store = ctx.store();
  const Scope::Variable &variable = node->variable;
  const std::uint64_t hash = entry_hash(parent, variable);
  const auto same = [&](const Store::ScopeEntry &entry) {
    return !entry.scope.empty() && entry.parent == parent && ScopeNodes::last(entry.scope)->variable == variable;
  };
  std::optional<std::uint32_t> found = store.scopes.find(hash, same);
  if (!found) {
    if (!development_check_running()) {
      count_held(ctx, 3 * (2 + variable.extents.size()));
    }
    found =
        store.scopes.add(hash, Store::ScopeEntry{.scope = ScopeNodes::ending_at(node), .parent = parent, .hash = hash});
  }
  const std::uint32_t id = *found;
  // the node keeps the compilation's own id, never a check's (ApartTable.h): a check finds its own by the index
  if (!store.scopes.made_in_a_check(id)) {
    node->registered_once(ScopeRegistration{.context = store.serial, .id = id});
  }
  return id;
}

// The entry of the empty scope.
std::expected<std::uint32_t, Error> intern_empty(Context &ctx) {
  Store &store = ctx.store();
  const std::uint64_t hash = entry_hash(std::nullopt, Scope::Variable{});
  if (const std::optional<std::uint32_t> found =
          store.scopes.find(hash, [](const Store::ScopeEntry &entry) { return entry.scope.empty(); })) {
    return *found;
  }
  if (!development_check_running()) {
    count_held(ctx, 3);
  }
  return store.scopes.add(hash, Store::ScopeEntry{.scope = Scope(), .parent = std::nullopt, .hash = hash});
}

} // namespace

std::expected<const IndexedScope *, Error> index_scope(Context &ctx, const Scope &scope, Meter &meter) {
  MARBLE_TRY(id, intern_scope(ctx, scope));
  Store &store = ctx.store();
  auto &indexed = store.indexed_scopes; // journaled, because the extents' checks are metered work
  if (const auto found = indexed.find(id); found != indexed.end()) {
    return found->second.get();
  }
  // The entries up to one already indexed, or to the first variable: each indexes its own variable alone, on the index
  // of the scope it extends, so a scope one variable longer than an indexed one costs that variable.
  llvm::SmallVector<std::uint32_t, 8> unindexed;
  std::optional<std::uint32_t> at = id;
  for (; at.has_value() && indexed.find(*at) == indexed.end(); at = store.scopes[*at].parent) {
    unindexed.push_back(*at);
  }
  Scope out = at.has_value() ? indexed.find(*at)->second->scope : Scope();
  for (const std::uint32_t entry_id : std::views::reverse(unindexed)) {
    const Store::ScopeEntry &entry = store.scopes[entry_id]; // a deque: the entry stays where it is
    if (!entry.scope.empty()) {
      Scope::Variable variable = ScopeNodes::last(entry.scope)->variable;
      if (!is_identifier(variable.name)) { // the rule for a variable in a formula: a name like '$i' would match nothing
        return fail(ErrorCode::misuse,
                    std::format("a scope's variable is named by an identifier, not '{}'", variable.name));
      }
      MARBLE_ASSIGN_OR_RETURN(variable.extents, index_extents(ctx, variable.extents, meter));
      for (const PolyId extent : variable.extents) {
        MARBLE_RETURN_IF_ERROR(extent_checked(ctx, variable.name, Owner::variable, extent, meter));
      }
      out.add(std::move(variable));
    }
    // the entry was not indexed (the walk above stopped at the first that was), so it is stored here
    (void)indexed.memoize(entry_id, std::make_unique<IndexedScope>(IndexedScope{.scope = out}));
  }
  return indexed.find(id)->second.get();
}

std::expected<std::uint32_t, Error> intern_scope(Context &ctx, const Scope &scope) {
  const std::uint64_t context = ctx.store().serial;
  const std::shared_ptr<const ScopeNode> &last = ScopeNodes::last(scope);
  if (last == nullptr) {
    return intern_empty(ctx);
  }
  // The id this Context gave the scope ending at a node, where it registered the node first.
  const auto ownId = [&](const ScopeNode &node) -> std::optional<std::uint32_t> {
    const std::optional<ScopeRegistration> registration = node.registration();
    return registration && registration->context == context ? std::optional(registration->id) : std::nullopt;
  };
  if (const std::optional<std::uint32_t> id = ownId(*last)) {
    return *id; // registered before: one comparison
  }
  // The nodes before the last that this Context has not registered, the nearest first, up to one it has or to the
  // first variable; then each, and the last node after them, registered on the entry of the one before it.
  llvm::SmallVector<const std::shared_ptr<const ScopeNode> *, 8> unregistered;
  std::optional<std::uint32_t> parent;
  for (const std::shared_ptr<const ScopeNode> *node = &last->parent; *node != nullptr; node = &(*node)->parent) {
    parent = ownId(**node);
    if (parent) {
      break;
    }
    unregistered.push_back(node);
  }
  for (const std::shared_ptr<const ScopeNode> *each : std::views::reverse(unregistered)) {
    MARBLE_ASSIGN_OR_RETURN(parent, intern_node(ctx, parent, *each));
  }
  return intern_node(ctx, parent, last);
}

namespace {

using NamedAxes = std::vector<std::pair<std::string_view, std::span<const std::uint32_t>>>;

std::optional<std::uint32_t> narrowed_to(Context &ctx, const NamedAxes &named, const Scope &scope);

} // namespace

std::optional<std::uint32_t> narrowed_scope(Context &ctx, const Formulas &formulas, ExprId e, const Scope &scope) {
  // The variables e names, by name and path: its tree's free variables (a bound one is a de Bruijn index), each node
  // once.
  NamedAxes named;
  ankerl::unordered_dense::set<std::uint32_t> seen;
  for (std::vector<ExprId> work = {e}; !work.empty();) {
    const ExprId x = work.back();
    work.pop_back();
    if (!seen.insert(x.value()).second) {
      continue;
    }
    const Formula &f = node(formulas, x);
    if (f.op == FormulaOp::variable && f.bound == 0) {
      named.emplace_back(f.name, f.path);
    }
    work.insert(work.end(), f.args.begin(), f.args.end());
    work.insert(work.end(), f.shape.begin(), f.shape.end());
  }
  return narrowed_to(ctx, named, scope);
}

std::optional<std::uint32_t> narrowed_scope(Context &ctx, PolyId p, const Scope &scope) {
  // The variables p reads: its free variable symbols, in its terms and in its atoms' arguments, each symbol once.
  NamedAxes named;
  ankerl::unordered_dense::set<std::uint32_t> seen;
  for (std::vector<PolyId> work = {p}; !work.empty();) {
    const PolyId x = work.back();
    work.pop_back();
    for (const Term &term : ctx.terms(x)) {
      for (const Factor &factor : ctx.factors(term.monomial)) {
        if (!seen.insert(factor.symbol.value()).second) {
          continue;
        }
        const Symbol &symbol = ctx.data(factor.symbol);
        if (symbol.kind == SymbolKind::var && ctx.store().symbols[factor.symbol.value()].free_bound == 0) {
          named.emplace_back(symbol.name, symbol.path);
        }
        work.insert(work.end(), symbol.args.begin(), symbol.args.end());
      }
    }
  }
  return narrowed_to(ctx, named, scope);
}

namespace {

std::optional<std::uint32_t> narrowed_to(Context &ctx, const NamedAxes &named, const Scope &scope) {
  // Each named axis's symbol and extents (a whole variable's every extent, after their count), or a mark where the
  // scope has no such variable; a name reads the first variable of that name (Scope::find).
  constexpr std::uint32_t kUnscoped = 0xFFFF'FFFFU;
  std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> axes;
  std::size_t named_axes = 0;
  for (const auto &[name, path] : named) {
    if (path.size() > 1) {
      return std::nullopt;
    }
    const Scope::Variable *variable = scope.find(name);
    const std::expected<SymbolId, Error> symbol = ctx.var(name, path);
    if (!symbol.has_value()) {
      return std::nullopt;
    }
    std::vector<std::uint32_t> extents;
    if (variable == nullptr) {
      extents.push_back(kUnscoped);
    } else if (path.empty()) {
      extents.push_back(static_cast<std::uint32_t>(variable->extents.size()));
      for (const PolyId extent : variable->extents) {
        extents.push_back(extent.value());
      }
      named_axes += variable->extents.size();
    } else if (path.front() < 1 || path.front() > variable->extents.size()) {
      return std::nullopt;
    } else {
      extents.push_back(variable->extents[path.front() - 1].value());
      ++named_axes;
    }
    axes.emplace_back(symbol->value(), std::move(extents));
  }
  if (named_axes >= scope.axes_read()) {
    return std::nullopt;
  }
  marble::sort(axes, [](const auto &a, const auto &b) { return a.first < b.first; });
  std::vector<std::uint32_t> key;
  for (auto &[symbol, extents] : axes) {
    key.push_back(symbol);
    key.insert(key.end(), extents.begin(), extents.end());
  }
  // A new one is counted among the nodes the Context holds, where the compilation makes it (ApartTable.h).
  Store &store = ctx.store();
  const std::uint64_t hash = Store::NarrowedScopeHash{}(key);
  if (const std::optional<std::uint32_t> found =
          store.narrowed_scopes.find(hash, [&](const std::vector<std::uint32_t> &entry) { return entry == key; })) {
    return found;
  }
  if (!development_check_running()) {
    count_held(ctx, 1 + key.size());
  }
  return store.narrowed_scopes.add(hash, std::move(key));
}

} // namespace

std::expected<const IndexedScope *, Error> answer_for(Context &ctx, const Formulas &formulas,
                                                      std::initializer_list<ExprId> questions, const Scope &scope) {
  std::uint64_t &bound = ctx.store().arena_serial;
  if (bound != 0 && bound != formulas.arena().serial) {
    return fail(ErrorCode::misuse, "this Context answers for another arena of formulas");
  }
  bound = formulas.arena().serial;
  for (const ExprId e : questions) {
    MARBLE_RETURN_IF_ERROR(names_declared(ctx, formulas, e));
  }
  return index_scope(ctx, scope, meter_of(ctx));
}

} // namespace marble::math::detail
