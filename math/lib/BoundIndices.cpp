// Bound variables by their de Bruijn indices (BoundIndices.h).

#include "BoundIndices.h"

#include <format>
#include <string>

#include "Predicates.h"

namespace marble::math::detail {

Traversal<bool> IndexReader::polyFrame(PolyId p, std::uint32_t index) {
  for (const Term &term : ctx_.terms(p)) {
    for (const Factor &factor : ctx_.factors(term.monomial)) {
      if ((co_await visit(&IndexReader::symbolFrame, this, factor.symbol, index))) {
        co_return true;
      }
    }
  }
  co_return false;
}

bool IndexReader::symbol(SymbolId s, std::uint32_t index) {
  return Traversal<bool>::run([&] { return symbolFrame(s, index); });
}

Traversal<bool> IndexReader::symbolFrame(SymbolId s, std::uint32_t index) {
  const Context::Store::SymbolEntry &entry = ctx_.store().symbols[s.value()];
  if (entry.free_bound < index) {
    co_return false; // it reads no index as high
  }
  if (entry.symbol.kind == SymbolKind::var) {
    co_return entry.free_bound == index;
  }
  const std::uint64_t key = pair_key(s.value(), index);
  if (const auto found = memo_.find(key); found != memo_.end()) {
    co_return found->second;
  }
  bool out = false;
  const Symbol &data = entry.symbol; // the arena never moves what it holds (Store.h)
  for (std::size_t i = 0; i < data.args.size() && !out; ++i) {
    const bool body = data.kind == SymbolKind::opaque && is_binder(data.op) && i + 1 == data.args.size();
    out = (co_await visit(&IndexReader::polyFrame, this, data.args[i], body ? index + 1 : index));
  }
  memo_.emplace(key, out);
  co_return out;
}

std::expected<PolyId, Error> Reindexer::poly(PolyId p, std::uint32_t depth) {
  return Traversal<std::expected<PolyId, Error>>::run([&] { return polyFrame(p, depth); });
}

Traversal<std::expected<PolyId, Error>> Reindexer::polyFrame(PolyId p, std::uint32_t depth) {
  const Context::Store::PolyEntry &entry = ctx_.store().polys[p.value()];
  if (unchanged(entry.free_bound, entry.reads_free, depth)) {
    co_return p;
  }
  const std::uint64_t key = pair_key(p.value(), depth);
  if (const auto found = polys_.find(key); found != polys_.end()) {
    co_return PolyId(found->second);
  }
  std::vector<RawTerm> raw;
  for (const Term &term : ctx_.terms(p)) {
    MARBLE_CO_RETURN_IF_ERROR(charge(meter_, ctx_.factors(term.monomial).size() * kExponentMergeOps,
                                     "re-indexing bound variables")); // build_within's sum charges the term itself
    RawTerm out{.coefficient = term.coefficient};
    for (const Factor &factor : ctx_.factors(term.monomial)) {
      MARBLE_CO_TRY(symbol, (co_await visit(&Reindexer::symbolFrame, this, factor.symbol, depth)));
      out.factors.push_back(Factor{.symbol = symbol, .exponent = factor.exponent});
    }
    raw.push_back(std::move(out));
  }
  MARBLE_CO_TRY(out, build_within(ctx_, std::move(raw), ctx_.sort(p), meter_));
  polys_.emplace(key, out.value());
  co_return out;
}

Traversal<std::expected<SymbolId, Error>> Reindexer::symbolFrame(SymbolId s, std::uint32_t depth) {
  const Context::Store::SymbolEntry &entry = ctx_.store().symbols[s.value()];
  if (entry.symbol.kind == SymbolKind::param || entry.symbol.kind == SymbolKind::power ||
      unchanged(entry.free_bound, entry.reads_free, depth)) {
    co_return s; // parameters, and powers, whose exponents are in parameters
  }
  const std::uint64_t key = pair_key(s.value(), depth);
  if (const auto found = symbols_.find(key); found != symbols_.end()) {
    co_return SymbolId(found->second);
  }
  if (entry.symbol.kind == SymbolKind::var) {
    MARBLE_CO_TRY(out, variable(s, depth));
    symbols_.emplace(key, out.value());
    co_return out;
  }
  MARBLE_CO_RETURN_IF_ERROR(charge(meter_, kStepOps, "re-indexing bound variables"));
  Symbol data = entry.symbol; // a copy, to rebuild: interning may grow the arena
  const bool binds = is_binder(data.op);
  for (std::size_t i = 0; i < data.args.size(); ++i) {
    const bool body = binds && i + 1 == data.args.size();
    MARBLE_CO_TRY(arg, (co_await visit(&Reindexer::polyFrame, this, data.args[i], body ? depth + 1 : depth)));
    data.args[i] = arg;
  }
  const SymbolId out = intern_symbol(ctx_, std::move(data));
  symbols_.emplace(key, out.value());
  co_return out;
}

std::expected<SymbolId, Error> Reindexer::variable(SymbolId s, std::uint32_t depth) {
  const Context::Store::SymbolEntry &entry = ctx_.store().symbols[s.value()];
  const Symbol &data = entry.symbol;
  std::uint32_t index = entry.free_bound; // 0 for a free variable
  if (!name_.empty() && index == 0 && data.name == name_) {
    if (!path_names_component(data.path, components_)) {
      return fail(ErrorCode::misuse,
                  std::format("${}{} does not name a component of a variable over {} range(s)", name_,
                              data.path.empty() ? "" : "." + std::to_string(data.path[0]), components_));
    }
    index = depth + 1;
  } else if (name_.empty() ? index > depth + 1 : index > depth) {
    index = name_.empty() ? index - 1 : index + 1;
  } else {
    return s;
  }
  std::vector<std::uint32_t> path = data.path; // a copy: interning may grow the arena
  return intern_symbol(ctx_, Symbol{.kind = SymbolKind::var, .name = std::to_string(index), .path = std::move(path)});
}

} // namespace marble::math::detail

namespace marble::math {

// isum and iprod: the bound variable becomes a de Bruijn index, so sums that differ only in the bound variable's name
// are one value.
std::expected<PolyId, Error> Context::bind(OpaqueOp op, std::string_view variable, std::span<const PolyId> extents,
                                           PolyId body) {
  return detail::metered(*this, [&]() -> std::expected<PolyId, Error> {
    if (op != OpaqueOp::isum && op != OpaqueOp::iprod) {
      return fail(ErrorCode::misuse, std::format("bind builds isum and iprod, not {}", name(op)));
    }
    if (!is_identifier(variable)) {
      return fail(ErrorCode::misuse, std::format("'{}' is not a variable name", variable));
    }
    if (extents.empty()) {
      return fail(ErrorCode::misuse, std::format("{} ranges over at least one extent", name(op)));
    }
    std::vector<PolyId> args;
    MARBLE_ASSIGN_OR_RETURN(args, detail::index_extents(*this, extents, detail::meter_of(*this)));
    for (const PolyId extent : args) {
      MARBLE_RETURN_IF_ERROR(
          detail::extent_checked(*this, name(op), detail::Owner::binder, extent, detail::meter_of(*this)));
    }
    MARBLE_TRY(bound, detail::Reindexer::binding(this, &detail::meter_of(*this), variable, extents.size()).poly(body));
    args.push_back(bound);
    MARBLE_RETURN_IF_ERROR(detail::within_depth(*this, args));
    return detail::opaque_symbol(*this, op, std::move(args), {});
  });
}

} // namespace marble::math
