// The index parts index-map extraction reads (IndexMaps.cpp): a body's maximal one-sided index subformulas, whether one
// is bare, its extent by range analysis, and the body with its parts as they read; the measure (Measure.cpp) and
// --marble-pieces (CheckPieces.cpp) read them too.

#include "RuleReads.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <compare>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "marble/Transforms/Faults.h"
#include "marble/math/Canonical.h"
#include "marble/math/Rewrite.h"
#include "marble/math/Sorting.h"
#include "marble/math/Views.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::normalize {

// s's maximal subformulas of index sort that read `side` alone, each once; one that reads a variable of a binder inside
// s is not one, but its parts may be. They come in the order the tree first reads them, which is the order s is
// written in and no order of the parts: a reader that lists them takes them in value order (maximalInValueOrder).
mlir::FailureOr<std::vector<math::ExprId>> maximal(Queries &queries, const Term &comp, const Env &env, math::ExprId s,
                                                   math::Reading side) {
  std::vector<math::ExprId> out;
  llvm::DenseSet<std::uint32_t> seen;
  std::vector<math::ExprId> work = {s};
  while (!work.empty()) {
    const math::ExprId e = work.back();
    work.pop_back();
    if (!seen.insert(e.value()).second) {
      continue;
    }
    if (math::free_bound(queries.formulas(), e) == 0 && math::sort(queries.formulas(), e) == math::Sort::index) {
      MARBLE_CHECK(read, queries.reading(comp, env, e));
      if (*read == side) {
        out.push_back(e);
        continue;
      }
    }
    const math::Formula &f = math::node(queries.formulas(), e);
    work.insert(work.end(), f.args.rbegin(), f.args.rend()); // the first argument next: the tree's order
  }
  return out;
}

mlir::FailureOr<std::vector<math::ExprId>> inValueOrder(Queries &queries, const Term &comp, const Env &env,
                                                        std::vector<math::ExprId> parts) {
  if (parts.size() < 2) {
    return parts;
  }
  struct Keyed {
    math::ExprId part;
    std::vector<math::Axis> axes; // the axes it reads, in their own order
    math::PolyId value;
  };
  std::vector<Keyed> keyed;
  keyed.reserve(parts.size());
  for (const math::ExprId part : parts) {
    MARBLE_CHECK(axes, queries.reads(comp, env, part));
    MARBLE_CHECK(value, queries.canonicalIn(comp, env, part));
    marble::sort(*axes, {}, &math::Axis::fields);
    keyed.push_back({.part = part, .axes = *std::move(axes), .value = *value});
  }
  const math::Context &ctx = queries.context();
  const math::Formulas &formulas = queries.formulas();
  const math::Budget &budget = queries.dialect().getBudget();
  const auto earlierAxes = [](const Keyed &a, const Keyed &b) {
    return std::ranges::lexicographical_compare(a.axes, b.axes, {}, &math::Axis::fields, &math::Axis::fields);
  };
  marble::sort(keyed, [&](const Keyed &a, const Keyed &b) {
    if (earlierAxes(a, b) || earlierAxes(b, a)) {
      return earlierAxes(a, b);
    }
    if (a.value != b.value) {
      return ctx.compare(a.value, b.value) == std::strong_ordering::less;
    }
    // One value written two ways: by the two texts, which do not change with where the parts stand.
    return a.part != b.part && math::text(formulas, a.part, budget) < math::text(formulas, b.part, budget);
  });
  std::ranges::transform(keyed, parts.begin(), &Keyed::part);
  return parts;
}

mlir::FailureOr<std::vector<math::ExprId>> maximalInValueOrder(Queries &queries, const Term &comp, const Env &env,
                                                               math::ExprId s, math::Reading side) {
  MARBLE_CHECK(parts, maximal(queries, comp, env, s, side));
  return inValueOrder(queries, comp, env, *std::move(parts));
}

// An axis of `name` times a number, plus formulas that read no axis, by its summands up to distributivity (−k, 2·x,
// 3·(x + 1), hi − k): index-map extraction leaves it (a map x ↦ c·x + d reads no simpler matrix), and the order counts
// it so (MeasureCounts.cpp): extraction's image of a part, k + lo or hi − k, is bare under any number around it
// (−k of exp(−(A + y))), so extraction lowers the parts, and the exponential split's pieces hold no new one.
mlir::FailureOr<bool> bare(Queries &queries, const Term &comp, const Env &env, math::ExprId a, std::string_view name) {
  MARBLE_CHECK(summands, queries.distributedSummands(a));
  std::size_t axes = 0;
  for (const math::ExprId s : *summands) {
    const auto [c, t] = math::coefficient(queries.formulas(), s);
    const math::Formula &f = math::node(queries.formulas(), t);
    if (f.op == math::FormulaOp::variable && f.bound == 0 && f.name == name && !c.is_zero()) {
      ++axes;
      continue;
    }
    MARBLE_CHECK(read, queries.reading(comp, env, s));
    if (*read != math::Reading::closed) {
      return false;
    }
  }
  return axes == 1;
}

mlir::FailureOr<bool> decreasing(Queries &queries, const Term &comp, const Env &env, math::ExprId a,
                                 std::string_view name) {
  MARBLE_CHECK(summands, queries.distributedSummands(a));
  std::optional<math::Rational> slope; // the axis's number coefficient
  for (const math::ExprId s : *summands) {
    const auto [c, t] = math::coefficient(queries.formulas(), s);
    const math::Formula &f = math::node(queries.formulas(), t);
    if (f.op == math::FormulaOp::variable && f.bound == 0 && f.name == name && !slope) {
      slope = c;
      continue;
    }
    MARBLE_CHECK(read, queries.reading(comp, env, s));
    if (*read != math::Reading::closed) {
      return false;
    }
  }
  return slope && slope->sign() < 0;
}

namespace {

// The parameters p reads, at any depth (a power's exponent, an opaque symbol's arguments).
void readParams(const math::Context &ctx, math::PolyId p, std::set<std::string, std::less<>> &into) {
  llvm::SmallVector<math::PolyId, 8> waiting{p}; // the polynomials still to read (a set: any order), at any depth
  while (!waiting.empty()) {
    for (const math::Term &t : ctx.terms(waiting.pop_back_val())) {
      for (const math::Factor &f : ctx.factors(t.monomial)) {
        const math::Symbol &s = ctx.data(f.symbol);
        if (s.kind == math::SymbolKind::param || (s.kind == math::SymbolKind::power && !s.name.empty())) {
          into.insert(s.name); // a parameter, or a parameter's power's base (N of N^n)
        }
        waiting.append(s.args.begin(), s.args.end());
      }
    }
  }
}

// The parameters the exponents of p's powers read: a prime's or a parameter's power's (2^(N - 1) reads N, d^L reads L)
// and pow's (pow(2, n - 1) reads n), at any depth; and whether one is a constant past any number (an atom: 2^(2^100)
// is no size of any circuit).
bool exponentParams(const math::Context &ctx, math::PolyId p, std::set<std::string, std::less<>> &into) {
  bool constant = false;
  llvm::SmallVector<math::PolyId, 8> waiting{p}; // the polynomials still to read (a set and an or: any order)
  while (!waiting.empty()) {
    for (const math::Term &t : ctx.terms(waiting.pop_back_val())) {
      for (const math::Factor &f : ctx.factors(t.monomial)) {
        const math::Symbol &s = ctx.data(f.symbol);
        const bool opaquePow = s.kind == math::SymbolKind::opaque && s.op == math::OpaqueOp::pow && s.args.size() == 2;
        if (s.kind == math::SymbolKind::power || opaquePow) {
          const math::PolyId e = opaquePow ? s.args[1] : s.args.front();
          // An opaque power constructor also carries an exact power of a size to a fixed exponent, e.g.
          // (n - 1)^200. It is a constant past any number only when the base is a literal too.
          constant = constant || (ctx.constant_value(e).has_value() &&
                                  (!opaquePow || ctx.constant_value(s.args.front()).has_value()));
          readParams(ctx, e, into);
        }
        waiting.append(s.args.begin(), s.args.end());
      }
    }
  }
  return constant;
}

// Whether a part's width has qubits polynomial in its comprehension's: no exponent of it a constant past any number,
// and no parameter its exponents read one the extents read only outside their exponents. Such a parameter N is
// log N qubits of the comprehension (Range N) but N of the width: (2^i) xor j on Range N, its width 2^(N - 1), would
// make an axis of N - 1 qubits where the comprehension has log N, and so would (i 2^N) xor j. A parameter an extent's
// exponent reads is linear qubits of both (2^(n - 1), or 2^(n^2) with n^2 qubits, on Range 2^n); one no extent reads
// is no size of the comprehension at all ((v + k) mod 2^n on Range (N + 1)).
// A width is read through `parts`: itself, or the factors of a product's ends, whose exponents are the width's (a
// product and a difference make no new exponent).
mlir::FailureOr<bool> polynomialInExtents(Queries &queries, const Term &comp, llvm::ArrayRef<math::PolyId> parts) {
  const math::Context &ctx = queries.context();
  std::set<std::string, std::less<>> wide;
  for (const math::PolyId part : parts) {
    if (exponentParams(ctx, part, wide)) {
      return false;
    }
  }
  if (wide.empty()) { // no exponent of the width reads a parameter: nothing for the extents to contradict
    return true;
  }
  std::set<std::string, std::less<>> read; // every parameter the extents read
  std::set<std::string, std::less<>> logs; // those their exponents read
  for (const ShapeType shape : {comp.type.getRows(), comp.type.getCols()}) {
    MARBLE_CHECK(extents, queries.extents(shape));
    for (const math::PolyId e : *extents) {
      readParams(ctx, e, read);
      (void)exponentParams(ctx, e, logs);
    }
  }
  return std::ranges::none_of(wide, [&](const std::string &p) { return read.contains(p) && !logs.contains(p); });
}

// The width hi - lo + 1 of a product's range by value: s · S · (H - L) + 1, with S the product of the factors both ends
// share (a factor whose range is one value), H and L those of the others' high and low ends and s the ends' sign, so
// that what cancels between the ends (the 2^N of 2·(2^N + i^2), whose width is 2 (N - 1)^2 + 1) is gone from it.
// The ends' factors are index-aligned (math::factored_interval writes both ends of each factor at once).
mlir::FailureOr<math::PolyId> productWidth(Queries &queries, const math::FactoredInterval &range) {
  math::Context &ctx = queries.context();
  const math::PolyId one = ctx.constant(math::Rational(1), math::Sort::index);
  math::PolyId shared = one;
  math::PolyId high = one;
  math::PolyId low = one;
  for (const auto &[highFactor, lowFactor] : llvm::zip_equal(range.hi.factors, range.lo.factors)) {
    const auto copies = static_cast<std::uint32_t>(highFactor.second); // at most 2^32 - 1 (factored_interval)
    MARBLE_CHECK(highPower, queries.answered(ctx.pow(highFactor.first, copies)));
    if (highFactor.first == lowFactor.first) {
      MARBLE_CHECK(withShared, queries.answered(ctx.mul(shared, *highPower)));
      shared = *withShared;
      continue;
    }
    MARBLE_CHECK(lowPower, queries.answered(ctx.pow(lowFactor.first, copies)));
    MARBLE_CHECK(withHigh, queries.answered(ctx.mul(high, *highPower)));
    MARBLE_CHECK(withLow, queries.answered(ctx.mul(low, *lowPower)));
    high = *withHigh;
    low = *withLow;
  }
  MARBLE_CHECK(difference, queries.answered(ctx.sub(high, low)));
  MARBLE_CHECK(scaled, queries.answered(ctx.mul(shared, *difference)));
  MARBLE_CHECK(signed_,
               range.hi.negative ? queries.answered(ctx.neg(*scaled)) : mlir::FailureOr<math::PolyId>(*scaled));
  return queries.answered(ctx.add(*signed_, one));
}

// A product's extent from its range with factored ends (math::factored_interval, shared with the Found): the width
// hi - lo + 1 written from
// the ends' forms, never multiplied out, a size where the language reads it as one and its qubits are polynomial in
// the extents. The qubits are read off the ends' factors, whose exponents include the width's; where those fail, an
// exponent may cancel between the ends, so the width is read by value (productWidth) and, where its qubits are
// polynomial, written from its polynomial, as a range of the expanded spelling is.
mlir::FailureOr<Found> productExtent(Queries &queries, const Term &comp,
                                     const std::shared_ptr<const math::FactoredInterval> &handle) {
  const math::FactoredInterval &range = *handle;
  std::vector<math::PolyId> parts;
  for (const math::FactoredEnd *end : {&range.lo, &range.hi}) {
    for (const auto &[factor, copies] : end->factors) {
      parts.push_back(factor);
    }
  }
  MARBLE_CHECK(polynomial, polynomialInExtents(queries, comp, parts));
  math::Formulas &formulas = queries.formulas();
  const math::Budget &budget = queries.dialect().getBudget();
  if (!*polynomial) {
    MARBLE_CHECK(width, productWidth(queries, range));
    MARBLE_CHECK(byValue, polynomialInExtents(queries, comp, {*width}));
    if (!*byValue) {
      return Found{.productRange = handle};
    }
    MARBLE_CHECK(size, queries.answered(math::formula_of(queries.context(), formulas, *width, budget)));
    if (!math::is_size(formulas, *size)) {
      return Found{.productRange = handle};
    }
    return Found{.exprs = {*size}, .productRange = handle};
  }
  // A product is 0 exactly where a factor is: the low end's value is never multiplied out to ask.
  const bool lowIsZero = llvm::any_of(range.lo.factors, [&](const std::pair<math::PolyId, std::uint64_t> &factor) {
    const std::optional<math::Rational> value = queries.context().constant_value(factor.first);
    return value.has_value() && value->is_zero();
  });
  MARBLE_CHECK(one, queries.answered(math::formula(formulas, math::Formula{.number = math::Rational(1)}, budget)));
  // hi + 1 where the low end is 0, else hi - lo + 1
  mlir::FailureOr<math::ExprId> width =
      lowIsZero
          ? queries.answered(math::formula(
                formulas, math::Formula{.op = math::FormulaOp::add, .args = {range.hi.form, *one}}, budget))
          : queries.answered(
                math::formula(formulas,
                              math::Formula{.op = math::FormulaOp::sub, .args = {range.hi.form, range.lo.form}}, budget)
                    .and_then([&](math::ExprId d) {
                      return math::formula(formulas, math::Formula{.op = math::FormulaOp::add, .args = {d, *one}},
                                           budget);
                    }));
  MARBLE_CHECK_OK(width);
  MARBLE_CHECK(written, queries.answered(math::pruned(formulas, *width, budget)));
  if (!math::is_size(formulas, *written)) {
    return Found{.productRange = handle};
  }
  return Found{.exprs = {*written}, .productRange = handle};
}

// The extent of the part `a`, worked out: what extent remembers.
mlir::FailureOr<Found> extentOf(Queries &queries, const Term &comp, const Env &env, math::ExprId a) {
  MARBLE_CHECK(product, queries.productRange(comp, env, a));
  if (*product != nullptr) {
    return productExtent(queries, comp, *product);
  }
  MARBLE_CHECK(r, queries.range(comp, env, a));
  if (!r->has_value()) {
    return Found{};
  }
  math::Context &ctx = queries.context();
  const math::Interval range = **r;
  mlir::FailureOr<math::PolyId> width = queries.answered(ctx.sub(range.hi, range.lo).and_then([&](math::PolyId d) {
    return compilerFault(CompilerFault::ime_short_range)
               ? std::expected<math::PolyId, math::Error>(d) // the top missed
               : ctx.add(d, ctx.constant(math::Rational(1), math::Sort::index));
  }));
  MARBLE_CHECK_OK(width);
  MARBLE_CHECK(polynomial, polynomialInExtents(queries, comp, {*width}));
  if (!*polynomial) {
    return Found{.range = range}; // no size: exponential in the comprehension's extents
  }
  mlir::FailureOr<math::ExprId> size =
      queries.answered(math::formula_of(ctx, queries.formulas(), *width, queries.dialect().getBudget()));
  MARBLE_CHECK_OK(size);
  if (!math::is_size(queries.formulas(), *size)) { // whether it is a size is decided on the polynomial's width
    return Found{.range = range};
  }
  // Written from the ends' forms, their units left out, where that is a size of the language and its text no larger
  // than the polynomial's (a size to a literal power is a size): (n − 1)^200·(N − 1) + 1, not its expansion, and
  // 2·N − 1, not (n − 1)^3 + 2·(N − 1) − ((n − 1)^3 + 2·0) + 1.
  const math::Budget &budget = queries.dialect().getBudget();
  mlir::FailureOr<math::ExprId> written =
      compilerFault(CompilerFault::ime_short_range)
          ? size
          : queries.answered(math::width_formula(ctx, queries.formulas(), range, budget).and_then([&](math::ExprId w) {
              return math::pruned(queries.formulas(), w, budget);
            }));
  MARBLE_CHECK_OK(written);
  const bool shorter =
      !math::text_size(queries.formulas(), *written).tree.exceeds(math::text_size(queries.formulas(), *size).tree);
  return Found{.exprs = {shorter && math::is_size(queries.formulas(), *written) ? *written : *size}, .range = range};
}

} // namespace

mlir::FailureOr<Found> Queries::indexPartExtent(const Term &comp, const Env &env, math::ExprId part,
                                                llvm::function_ref<mlir::FailureOr<Found>()> find) {
  // The range is asked in this scope (range, productRange), and the comprehension's own extents, which decide whether a
  // width is a size, are the scope's two shapes whichever variable is the row. A term that is no comprehension has no
  // such scope (its shapes are not in it), so its parts' extents are not shared.
  if (comp.kind != Kind::comp) {
    return find();
  }
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  MARBLE_CHECK(found, remembered(extentMemory_, ScopedFormula(*scope, part.value()),
                                 [&]() -> mlir::FailureOr<std::shared_ptr<const Found>> {
                                   MARBLE_CHECK(worked, find());
                                   return std::make_shared<const Found>(*std::move(worked));
                                 }));
  return **found;
}

mlir::FailureOr<Found> extent(Queries &queries, const Term &comp, const Env &env, math::ExprId a) {
  return queries.indexPartExtent(comp, env, a, [&] { return extentOf(queries, comp, env, a); });
}

mlir::FailureOr<std::vector<IndexPart>> indexParts(Queries &queries, const Term &comp, const Env &env, math::ExprId s,
                                                   math::Reading side) {
  const std::string &name = side == math::Reading::row_only ? comp.row : comp.col;
  MARBLE_CHECK(parts, maximalInValueOrder(queries, comp, env, s, side));
  std::vector<IndexPart> out;
  for (const math::ExprId part : *parts) {
    MARBLE_CHECK(plain, bare(queries, comp, env, part, name));
    MARBLE_CHECK(found, extent(queries, comp, env, part));
    out.push_back(IndexPart{.expr = part, .bare = *plain, .found = *std::move(found)});
  }
  return out;
}

namespace {

// e with each sum inside it that repeats a summand's term, and is shorter by its canonical form, written so: in
// (i + j − j − c[j]) mod N the j is read, by c[j], so no axis goes unread for asRead to drop, and the sum is still
// i − c[j]. The canonical form only there: a mod in it spells out, and a sum that repeats nothing has nothing to
// cancel.
mlir::FailureOr<math::ExprId> sumsCancelled(Queries &queries, const Term &comp, const Env &env, math::ExprId e) {
  math::Formulas &formulas = queries.formulas();
  std::vector<std::pair<math::ExprId, math::ExprId>> images;
  llvm::DenseSet<std::uint32_t> seen;
  std::vector<math::ExprId> work = {e};
  while (!work.empty()) {
    const math::ExprId x = work.back();
    work.pop_back();
    if (!seen.insert(x.value()).second) {
      continue;
    }
    const math::Formula &f = math::node(formulas, x);
    if ((f.op == math::FormulaOp::add || f.op == math::FormulaOp::sub) && math::free_bound(formulas, x) == 0 &&
        math::sort(formulas, x) == math::Sort::index) {
      MARBLE_CHECK(summands, queries.distributedSummands(x));
      llvm::DenseSet<std::uint32_t> terms;
      const bool repeats = !llvm::all_of(*summands, [&](math::ExprId s) {
        return terms.insert(math::coefficient(formulas, s).second.value()).second;
      });
      if (repeats) {
        MARBLE_CHECK(canonical, queries.asCanonical(comp, env, x));
        if (math::text_size(formulas, x).tree.exceeds(math::text_size(formulas, *canonical).tree)) {
          images.emplace_back(x, *canonical);
          continue;
        }
      }
    }
    work.insert(work.end(), f.args.begin(), f.args.end());
  }
  return images.empty() ? mlir::FailureOr<math::ExprId>(e)
                        : queries.answered(math::replace(formulas, e, images, queries.dialect().getBudget()));
}

} // namespace

// comp's body with its maximal one-sided index subformulas each as it reads, the rows' first, then the columns',
// until neither changes: i + j − j is the row part i + 0 − 0, bare, and the j inside it no column part. Each round
// names fewer axes (Queries::asRead), so the loop ends.
mlir::FailureOr<math::ExprId> partsAsRead(Queries &queries, const Term &comp, const Env &env) {
  math::ExprId body = comp.formula;
  for (bool changed = true; changed;) {
    changed = false;
    for (const math::Reading side : {math::Reading::row_only, math::Reading::column_only}) {
      MARBLE_CHECK(parts, maximal(queries, comp, env, body, side));
      std::vector<std::pair<math::ExprId, math::ExprId>> images;
      for (const math::ExprId part : *parts) {
        MARBLE_CHECK(named, queries.asRead(comp, env, part));
        MARBLE_CHECK(read, sumsCancelled(queries, comp, env, *named));
        if (*read != part) {
          images.emplace_back(part, *read);
        }
      }
      if (images.empty()) {
        continue;
      }
      mlir::FailureOr<math::ExprId> next =
          queries.answered(math::replace(queries.formulas(), body, images, queries.dialect().getBudget()));
      MARBLE_CHECK_OK(next);
      changed = *next != body;
      body = *next;
    }
  }
  return body;
}

} // namespace marble::normalize
