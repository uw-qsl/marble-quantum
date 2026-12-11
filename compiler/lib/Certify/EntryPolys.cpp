// The polynomials a comprehension's brackets canonicalize to (EntryPolys.h).

#include "Certify/EntryPolys.h"
#include "Certify/Ring.h"

#include <algorithm>

#include "marble/math/Formula.h"

namespace marble::certify {

using math::PolyId;
using math::Rational;

std::optional<Affine> affine(math::Context &ctx, Failures &failures, const normalize::Term &comp, PolyId p) {
  const Ring ring(ctx, failures);
  Affine out{.coefficients = {}, .rest = ctx.constant(Rational(0))};
  PolyId rest = p;
  for (const math::Term &t : ctx.terms(p)) {
    const auto factors = ctx.factors(t.monomial);
    std::optional<math::SymbolId> variable;
    for (const math::Factor &fac : factors) {
      const math::Symbol &sym = ctx.data(fac.symbol);
      if (sym.kind == math::SymbolKind::var && (sym.name == comp.row || sym.name == comp.col)) {
        if (factors.size() != 1 || fac.exponent != 1) {
          return std::nullopt; // a product with another symbol, or a power
        }
        variable = fac.symbol;
      } else if (sym.kind != math::SymbolKind::param && readsAxes(ctx, comp, sym)) {
        return std::nullopt;
      }
    }
    if (!variable) {
      continue;
    }
    const math::Symbol &sym = ctx.data(*variable);
    out.coefficients[{sym.name == comp.row, sym.path.empty() ? 0 : sym.path.front() - 1}] += t.coefficient;
    const std::optional<PolyId> scaled = ring.scale(ctx.symbol(*variable), t.coefficient);
    const std::optional<PolyId> without = scaled ? ring.sub(rest, *scaled) : std::nullopt;
    if (!without) {
      return std::nullopt;
    }
    rest = *without;
  }
  std::erase_if(out.coefficients, [](const auto &kv) { return kv.second.is_zero(); });
  out.rest = rest;
  return out;
}

PolyId foldLookups(math::Context &ctx, Failures &failures, PolyId p) {
  const Ring ring(ctx, failures);
  std::vector<std::pair<math::SymbolId, PolyId>> images;
  for (const math::Term &t : ctx.terms(p)) {
    for (const math::Factor &fac : ctx.factors(t.monomial)) {
      const math::Symbol &sym = ctx.data(fac.symbol);
      const math::Table *table = sym.kind == math::SymbolKind::opaque && sym.op == math::OpaqueOp::lookup
                                     ? math::find_table(ctx, sym.name)
                                     : nullptr;
      if (table == nullptr || sym.args.size() != table->shape.size()) {
        continue;
      }
      std::size_t at = 0;
      bool literal = true;
      for (std::size_t i = 0; i < sym.args.size() && literal; ++i) {
        const std::optional<Rational> v = ctx.constant_value(sym.args[i]);
        const std::optional<Rational> extent = ctx.constant_value(table->shape[i]);
        // an extent at most the table's entry count (its sizes multiply to it), an index below its extent
        const std::optional<std::uint64_t> size = extent && extent->is_integer()
                                                      ? extent->numerator().as_natural_at_most(table->entries.size())
                                                      : std::nullopt;
        const std::optional<std::uint64_t> index =
            v && v->is_integer() && size ? v->numerator().as_natural_at_most(*size) : std::nullopt;
        literal = index && *index < *size;
        if (literal) {
          at = (at * *size) + *index;
        }
      }
      if (literal && at < table->entries.size()) {
        images.emplace_back(fac.symbol, table->entries[at]);
      }
    }
  }
  if (images.empty()) {
    return p;
  }
  // rebuilt term by term, each folded symbol its entry (substitute takes only parameters and variables)
  PolyId out = ctx.constant(Rational(0));
  for (const math::Term &t : ctx.terms(p)) {
    PolyId term = ctx.constant(t.coefficient);
    for (const math::Factor &fac : ctx.factors(t.monomial)) {
      const auto image = std::ranges::find_if(images, [&](const auto &kv) { return kv.first == fac.symbol; });
      const std::optional<PolyId> power =
          ring.pow(image != images.end() ? image->second : ctx.symbol(fac.symbol), fac.exponent);
      const std::optional<PolyId> product = power ? ring.mul(term, *power) : std::nullopt;
      if (!product) {
        return p;
      }
      term = *product;
    }
    const std::optional<PolyId> sum = ring.add(out, term);
    if (!sum) {
      return p;
    }
    out = *sum;
  }
  return out;
}

} // namespace marble::certify
