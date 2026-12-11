// A program's tables and consts (Formula.h), declared in the Context that answers questions about formulas reading
// them, and the check that a formula names only what is declared.

#include <algorithm>
#include <format>

#include "llvm/ADT/STLFunctionalExtras.h"

#include "FormulaArena.h"
#include "Predicates.h"

namespace marble::math {
namespace {

using Store = Context::Store;

bool taken(const Store &store, std::string_view name) {
  const auto found = store.name_uses.find(name);
  return found != store.name_uses.end() && found->second.declared;
}

} // namespace

namespace detail {

std::expected<Store::NameUse *, Error> use_name(Context &ctx, std::string_view name, Sort sort, std::size_t axes) {
  const auto kind = [](Sort s, std::size_t n) {
    return n == 0 ? std::string("a const")
                  : std::format("{} table over {} axes", s == Sort::index ? "an index" : "a scalar", n);
  };
  auto &uses = ctx.store().name_uses;
  if (const auto found = uses.find(name); found != uses.end()) {
    if (found->second.sort != sort || found->second.axes != axes) {
      return fail(ErrorCode::misuse, std::format("'{}' names {}, not {}", name,
                                                 kind(found->second.sort, found->second.axes), kind(sort, axes)));
    }
    return &found->second;
  }
  count_held(ctx, 1);
  return &uses.emplace(std::string(name), Store::NameUse{.sort = sort, .axes = axes}).first->second;
}

} // namespace detail

std::expected<void, Error> declare_table(Context &ctx, Table table) {
  return detail::metered(ctx, [&]() -> std::expected<void, Error> {
    Store &store = ctx.store();
    if (!is_identifier(table.name) || taken(store, table.name)) {
      return fail(ErrorCode::misuse, std::format("a table cannot be named '{}'", table.name));
    }
    if (table.sort == Sort::tuple || (table.sort == Sort::scalar && !table.entries.empty()) || table.shape.empty()) {
      return fail(ErrorCode::misuse, std::format("table {}: an index or scalar table over one axis or more, with an "
                                                 "index table's entries only",
                                                 table.name));
    }
    MARBLE_ASSIGN_OR_RETURN(table.shape, detail::index_extents(ctx, table.shape, detail::meter_of(ctx)));
    PolyId count = ctx.constant(Rational(1));
    for (const PolyId extent : table.shape) {
      MARBLE_ASSIGN_OR_RETURN(count, ctx.mul(count, extent));
    }
    const std::optional<Rational> size = ctx.constant_value(count);
    const bool sized = size.has_value() && *size == Rational(Integer(static_cast<std::int64_t>(table.entries.size())));
    // An index table's entries must be index values, so its lookups are integers and folds such as (2 * t[0]) div 2 =
    // t[0] stay sound; 2^(n - 1), which is 1/2 at n = 0, is not such an entry.
    bool entries = table.sort != Sort::index || sized;
    for (PolyId &entry : table.entries) {
      if (!entries || !detail::is_size(ctx, entry)) {
        entries = false;
        break;
      }
      const std::expected<PolyId, Error> index = detail::as_index(ctx, entry, detail::meter_of(ctx));
      if (!index.has_value() && index.error().code == ErrorCode::budget_exceeded) {
        return std::unexpected(index.error());
      }
      entries = index.has_value();
      entry = index.value_or(entry);
    }
    if (!entries) {
      return fail(ErrorCode::misuse, std::format("table {}: one entry per index, each an integer on the domain, in "
                                                 "parameters and their powers",
                                                 table.name));
    }
    MARBLE_TRY(use, detail::use_name(ctx, table.name, table.sort, table.shape.size()));
    detail::count_held(ctx, 1 + table.shape.size() + table.entries.size());
    use->declared = true;
    std::string key = table.name;
    store.table_index.emplace(std::move(key), store.tables.size());
    store.tables.push_back(std::move(table));
    return {};
  });
}

std::expected<void, Error> declare_const(Context &ctx, std::string_view name) {
  return detail::metered(ctx, [&]() -> std::expected<void, Error> {
    const Store &store = ctx.store();
    if (!is_identifier(name) || taken(store, name)) {
      return fail(ErrorCode::misuse, std::format("a const cannot be named '{}'", name));
    }
    MARBLE_TRY(use, detail::use_name(ctx, name, Sort::scalar, 0));
    use->declared = true;
    return {};
  });
}

const Table *find_table(const Context &ctx, std::string_view name) {
  const auto found = ctx.store().table_index.find(name);
  return found != ctx.store().table_index.end() ? &ctx.store().tables[found->second] : nullptr;
}

namespace {

// The consts and tables e names declared in ctx, with the sort and axes of each use; the formulas found so in `seen`,
// and those `known` says were checked already.
std::expected<void, Error> declared(const Context &ctx, const Formulas &formulas, ExprId e,
                                    llvm::function_ref<bool(std::uint32_t)> known,
                                    ankerl::unordered_dense::set<std::uint32_t> &seen) {
  std::vector<ExprId> pending = {e};
  while (!pending.empty()) {
    const ExprId at = pending.back();
    pending.pop_back();
    if (known(at.value()) || !seen.insert(at.value()).second) {
      continue;
    }
    const Formula &f = node(formulas, at);
    if (f.op == FormulaOp::constant) {
      const auto use = ctx.store().name_uses.find(f.name);
      if (use == ctx.store().name_uses.end() || !use->second.declared || use->second.axes != 0) {
        return fail(ErrorCode::misuse, std::format("@{} is not a declared const", f.name));
      }
    }
    if (f.op == FormulaOp::lookup || f.op == FormulaOp::scalar_lookup) {
      const Table *table = find_table(ctx, f.name);
      const Sort wanted = f.op == FormulaOp::lookup ? Sort::index : Sort::scalar;
      if (table == nullptr || table->sort != wanted || table->shape.size() != f.args.size()) {
        return fail(ErrorCode::misuse, std::format("@{} is not a declared {} table over {} axes", f.name,
                                                   wanted == Sort::index ? "index" : "scalar", f.args.size()));
      }
    }
    pending.insert(pending.end(), f.args.begin(), f.args.end());
    pending.insert(pending.end(), f.shape.begin(), f.shape.end());
  }
  return {};
}

} // namespace

std::expected<void, Error> check_declared(const Context &ctx, const Formulas &formulas, ExprId e) {
  return detail::metered(ctx, [&]() -> std::expected<void, Error> {
    ankerl::unordered_dense::set<std::uint32_t> seen;
    return declared(ctx, formulas, e, [](std::uint32_t) { return false; }, seen);
  });
}

namespace detail {

std::expected<void, Error> names_declared(Context &ctx, const Formulas &formulas, ExprId e) {
  auto &known = ctx.store().declared_formulas;
  ankerl::unordered_dense::set<std::uint32_t> seen;
  MARBLE_RETURN_IF_ERROR(
      declared(ctx, formulas, e, [&](std::uint32_t formula) { return known.find(formula) != known.end(); }, seen));
  for (const std::uint32_t formula : seen) { // only once the whole formula is checked: a failed walk stops part way
    known.memoize(formula, true);
  }
  return {};
}

} // namespace detail

} // namespace marble::math
