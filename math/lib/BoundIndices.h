#pragma once

// Bound variables by their de Bruijn indices: which indices a value reads, and a value re-indexed when a binder is made
// (Context::bind) or left (the linearity of sums, CanonicalSums.cpp). A variable symbol's free_bound is its index
// (Context.cpp). Each walk is memoized by node and depth, so a value shared along many paths is visited once per depth,
// not once per path, which would be exponential in the nesting of shared subterms. Internal to math/lib.

#include "marble/math/TraversalFrame.h"

#include <string_view>

#include "Store.h"

namespace marble::math::detail {

// Whether a symbol reads a bound index, counted at the symbol's own level; memoized for the reader's life (one sum).
class IndexReader {
public:
  explicit IndexReader(const Context *ctx) : ctx_(*ctx) {}
  bool symbol(SymbolId s, std::uint32_t index);

private:
  Traversal<bool> symbolFrame(SymbolId s, std::uint32_t index);
  Traversal<bool> polyFrame(PolyId p, std::uint32_t index);

  const Context &ctx_;
  ankerl::unordered_dense::map<std::uint64_t, bool> memo_; // by symbol and index
};

// A value with its bound variables re-indexed. Lowering: a value that does not read index 1 leaves that binder, its
// other free indices each one less. Binding: the free variable `name` becomes the index of a new binder, over
// `components` axes, and every free index moves one binder out. A value it would not change is kept (pruned by its
// free indices, and when binding by whether it reads a free variable); each term rebuilt is charged by its factors
// (the sum that rebuilds it charges the term), each symbol a step.
class Reindexer {
public:
  static Reindexer lowering(Context *ctx, Meter *meter) { return Reindexer(ctx, meter, {}, 0); }
  static Reindexer binding(Context *ctx, Meter *meter, std::string_view name, std::size_t components) {
    return Reindexer(ctx, meter, name, components);
  }
  // p under `depth` binders entered since the walk began.
  std::expected<PolyId, Error> poly(PolyId p, std::uint32_t depth = 0);

private:
  Traversal<std::expected<PolyId, Error>> polyFrame(PolyId p, std::uint32_t depth);
  Reindexer(Context *ctx, Meter *meter, std::string_view name, std::size_t components)
      : ctx_(*ctx), meter_(meter), name_(name), components_(components) {}
  Traversal<std::expected<SymbolId, Error>> symbolFrame(SymbolId s, std::uint32_t depth);
  std::expected<SymbolId, Error> variable(SymbolId s, std::uint32_t depth);
  // Nothing in a value whose free indices are at most `free`, reading a free variable or not, changes at `depth`.
  [[nodiscard]] bool unchanged(std::uint32_t free, bool reads_free, std::uint32_t depth) const {
    return name_.empty() ? free <= depth + 1 : free <= depth && !reads_free;
  }

  Context &ctx_;
  Meter *meter_;
  std::string name_; // empty when lowering
  std::size_t components_;
  ankerl::unordered_dense::map<std::uint64_t, std::uint32_t> polys_;   // by poly and depth
  ankerl::unordered_dense::map<std::uint64_t, std::uint32_t> symbols_; // by symbol and depth
};

} // namespace marble::math::detail
