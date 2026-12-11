// Witnesses: a point of the domain (parameters and indices) where a site's path condition holds and its
// convention is reached, which makes the site a definite error rather than an undecided one. The search is
// marble_math's point search (Points.h), on the decider's box with its cap and metering: the domain's constraints,
// the path, the site's operands and the sizes they are compared with are evaluated at each point, and `reaches`
// tests them. Past the box, the search is rerun with the parameters fixed at the decider's witness for an ordering
// the convention needs, and at the values where an end of a range passes its bound. A witness must satisfy the path
// condition (so a guarded division has none) and lie in the program's domain, where every written size is at least 1.

#include <cstdint>
#include <limits>
#include <set>

#include "ObligationsAnalyzer.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/BudgetCuts.h"
#include "marble/math/ExactEval.h"
#include "marble/math/Points.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::obligations {
namespace {

using math::ExprId;
using math::PolyId;
using math::Rational;

// v and its neighbours v ± 1, exactly, at any size.
void neighbours(const math::Integer &v, std::set<math::Integer> &out) {
  out.insert({v - math::Integer(1), v, v + math::Integer(1)});
}

// The integer literals a formula writes, with their neighbours: values an index is tried at besides the box's, so that
// the search can satisfy a path such as `i == 7`.
void literals(const math::Formulas &formulas, ExprId e, std::set<math::Integer> &out, std::set<std::uint32_t> &seen) {
  llvm::SmallVector<ExprId, 16> waiting{e}; // the subformulas still to read (sets: any order), at any depth
  while (!waiting.empty()) {
    const ExprId next = waiting.pop_back_val();
    if (!seen.insert(next.value()).second) {
      continue;
    }
    const math::Formula &f = math::node(formulas, next);
    if (f.op == math::FormulaOp::integer && f.number.is_integer()) {
      neighbours(f.number.numerator(), out);
    }
    waiting.append(f.args.begin(), f.args.end());
  }
}

// A point as the report shows it: parameters, then indices (`i`, or `i.2` for a component), each group sorted.
Witness describe(const math::Context &ctx, const math::Assignment &at, const math::VariableNames &shown) {
  Witness params;
  Witness indices;
  for (const math::Assignment::Entry &entry : at.entries()) {
    const math::Symbol &data = ctx.data(entry.symbol);
    if (data.kind == math::SymbolKind::var) {
      const auto named = shown.find(data.name); // a variable a binder was opened into: named as the messages name it
      indices.emplace_back((named == shown.end() ? data.name : named->second) +
                               (data.path.empty() ? "" : "." + std::to_string(data.path[0])),
                           entry.value.text());
    } else if (data.kind == math::SymbolKind::param) {
      params.emplace_back(data.name, entry.value.text());
    }
  }
  marble::sort(params);
  marble::sort(indices);
  params.insert(params.end(), indices.begin(), indices.end());
  return params;
}

// Where each group of polynomials sits among the values the search evaluates at a point, in the order it was given
// them, so that `reaches` can test the convention.
struct Layout {
  std::size_t rooms = 0;    // the domain's constraints: each at least 0
  std::size_t path = 0;     // the path condition's brackets: each nonzero
  std::size_t quantity = 0; // the site's operands
  bool width = false;       // a position's: the width of the operand's range
  std::size_t shape = 0;    // a lookup's table's sizes
};

enum class Comparison : std::uint8_t { equal, unequal, less, atLeast };

template <typename Value, typename Compare, typename Noninteger>
bool reaches(Convention convention, const Layout &layout, std::span<const Value> values, const Value &zero,
             const Value &one, const Value &minusOne, const Compare &compare, const Noninteger &noninteger) {
  const auto rooms = values.first(layout.rooms);
  const auto path = values.subspan(layout.rooms, layout.path);
  const auto v = values.subspan(layout.rooms + layout.path, layout.quantity);
  const auto rest = values.subspan(layout.rooms + layout.path + layout.quantity);
  if (!std::ranges::all_of(rooms, [&](const Value &room) { return compare(room, zero, Comparison::atLeast); }) ||
      !std::ranges::all_of(path, [&](const Value &guard) { return compare(guard, zero, Comparison::unequal); })) {
    return false;
  }
  switch (convention) {
  case Convention::zeroDenominator:
  case Convention::logZero:
  case Convention::divZero:
  case Convention::modZero:
  case Convention::phaseZero:
    return compare(v[0], zero, Comparison::equal);
  case Convention::negativeShift:
  case Convention::negativeParity:
    return compare(v[0], zero, Comparison::less);
  case Convention::zeroBasePower:
    return compare(v[0], zero, Comparison::less) && compare(v[1], zero, Comparison::equal);
  case Convention::negativeIndexPower:
    return compare(v[0], zero, Comparison::less) && compare(v[1], one, Comparison::unequal) &&
           compare(v[1], minusOne, Comparison::unequal);
  case Convention::bitPosition:
  case Convention::maskPosition:
    return compare(v[0], zero, Comparison::less) || (layout.width && compare(v[0], rest[0], Comparison::atLeast));
  case Convention::lookupOutside:
    for (std::size_t r = 0; r < v.size(); ++r) {
      if (noninteger(v[r]) || compare(v[r], zero, Comparison::less) || compare(v[r], rest[r], Comparison::atLeast)) {
        return true;
      }
    }
    return false;
  }
  return false;
}

bool compareRational(const Rational &a, const Rational &b, Comparison comparison) {
  switch (comparison) {
  case Comparison::equal:
    return a == b;
  case Comparison::unequal:
    return a != b;
  case Comparison::less:
    return a < b;
  case Comparison::atLeast:
    return a >= b;
  }
  return false;
}

} // namespace

// The ends of a site, as polynomials' texts: what a parameter bound must make at least 0 to prove it. They are the
// operand itself and the low end of its range (which covers a binder's reach), less 1 where the operand must not be 0,
// and for a position the room below the operand's width.
std::vector<std::string> Analyzer::endsOf(const Site &site) {
  std::vector<std::string> out;
  const auto add = [&](std::expected<PolyId, math::Error> quantity) {
    if (mustNotBeZero(site.convention) && quantity.has_value()) {
      quantity = ctx_->sub(*quantity, ctx_->constant(Rational(1)));
    }
    if (quantity.has_value()) {
      out.push_back(ctx_->text(*quantity));
    }
  };
  add(canon(site, site.operands[0]));
  const auto range = rangeOf(site, site.operands[0]);
  if (!range.has_value() || !range->has_value()) {
    return out;
  }
  add((*range)->lo);
  if (site.convention == Convention::bitPosition || site.convention == Convention::maskPosition) {
    const auto operand = rangeOf(site, site.operands[1]);
    const auto w = operand.has_value() && operand->has_value()
                       ? math::width(*ctx_, **operand)
                       : std::expected<std::optional<PolyId>, math::Error>(std::nullopt);
    if (w.has_value() && w->has_value()) {
      const auto room = ctx_->sub(**w, (*range)->hi);
      add(room.has_value() ? ctx_->sub(*room, ctx_->constant(Rational(1))) : room);
    }
  }
  return out;
}

std::expected<std::optional<Witness>, math::Error> Analyzer::witness(const Site &site, std::string &why) {
  std::vector<PolyId> polys(rooms_.begin(), rooms_.end());
  Layout layout{.rooms = polys.size()};
  std::vector<std::optional<ExprId>> formulaOf(polys.size()); // each polynomial's formula, where the site has one
  const std::vector<ExprId> path = wholePath(site);           // a witness meets every guard
  for (const ExprId guard : path) {
    if (compilerFault(CompilerFault::obligation_ignores_path)) { // injected fault: search witnesses without the path
      break;
    }
    MARBLE_TRY(p, canon(site, guard));
    polys.push_back(p);
    formulaOf.emplace_back(guard);
    ++layout.path;
  }
  std::vector<PolyId> quantity;
  for (const ExprId operand : site.operands) {
    MARBLE_TRY(p, canon(site, operand));
    quantity.push_back(p);
    formulaOf.emplace_back(operand);
  }
  layout.quantity = quantity.size();
  polys.insert(polys.end(), quantity.begin(), quantity.end());
  std::optional<PolyId> width;
  std::vector<PolyId> shape;
  if (site.convention == Convention::bitPosition || site.convention == Convention::maskPosition) {
    MARBLE_TRY(range, rangeOf(site, site.operands[1]));
    if (range.has_value()) {
      MARBLE_TRY(w, math::width(*ctx_, *range));
      if (w.has_value()) {
        width = *w;
        layout.width = true;
        polys.push_back(*w);
      }
    }
  } else if (site.convention == Convention::lookupOutside) {
    const math::Table *table = math::find_table(*ctx_, site.table);
    if (table == nullptr || table->shape.size() != quantity.size()) {
      return std::optional<Witness>();
    }
    shape = table->shape;
    layout.shape = shape.size();
    polys.insert(polys.end(), shape.begin(), shape.end());
  }
  std::set<math::Integer> written;
  for (const PolyId size : shape) { // a table's size and its neighbours: the first index outside it
    if (const std::optional<Rational> c = ctx_->constant_value(size); c.has_value() && c->is_integer()) {
      neighbours(c->numerator(), written);
    }
  }
  std::set<std::uint32_t> seen;
  for (const ExprId e : site.operands) {
    literals(*formulas_, e, written, seen);
  }
  for (const ExprId e : path) {
    literals(*formulas_, e, written, seen);
  }
  const std::vector<math::Integer> extra(written.begin(), written.end());
  bool unevaluable = false;
  bool notRun = false;    // a box past the cap: nothing was tried in it
  bool abandoned = false; // an extent could not be evaluated: the rest of that box was not tried
  llvm::SmallVector<bool, 16> valued;
  for (const std::optional<ExprId> &f : formulaOf) {
    valued.push_back(f.has_value() && closedNumber(*f, true));
  }
  const auto testExact = [&](std::span<const std::optional<Rational>> rationals,
                             const math::Assignment &at) -> std::expected<std::optional<bool>, math::Error> {
    const math::BudgetCuts cuts(*ctx_);
    if (exact_ == nullptr) {
      exact_ = std::make_unique<math::ExactExprs>(*ctx_, *formulas_);
    }
    math::Names names;
    math::Denoter::Variables variables;
    for (const math::Assignment::Entry &entry : at.entries()) {
      const math::Symbol &symbol = ctx_->data(entry.symbol);
      if (symbol.kind == math::SymbolKind::param) {
        names.params.emplace(symbol.name, entry.value);
      } else if (symbol.kind == math::SymbolKind::var) {
        auto &components = variables[symbol.name];
        const std::size_t component = symbol.path.empty() ? 0 : symbol.path.front() - 1;
        if (component >= components.size()) {
          components.resize(component + 1);
        }
        components[component] = entry.value;
      }
    }
    math::Denoter denoter(*exact_, names, math::Powers::open);
    llvm::SmallVector<math::XId, 16> values;
    for (std::size_t i = 0; i < rationals.size(); ++i) {
      if (rationals[i].has_value()) {
        values.push_back(exact_->number(*rationals[i]));
        continue;
      }
      if (i >= formulaOf.size() || !formulaOf[i].has_value()) {
        return std::nullopt;
      }
      MARBLE_TRY(formula, data(*formulaOf[i]));
      const auto value = denoter.closedScalar(formula, variables);
      if (!value.has_value()) {
        if (value.error().code == math::ErrorCode::budget_exceeded || math::implementation_fault(value.error().code)) {
          return std::unexpected(value.error());
        }
        return std::nullopt;
      }
      if (!value->has_value()) {
        return std::nullopt;
      }
      values.push_back(**value);
    }
    const math::XId zero = exact_->number(Rational(0));
    bool unknown = false;
    const auto compare = [&](math::XId a, math::XId b, Comparison comparison) {
      const math::XId difference = exact_->sub(a, b);
      const bool equality = comparison == Comparison::equal || comparison == Comparison::unequal;
      const math::Truth truth = equality ? exact_->is_zero(difference) : exact_->less(difference, zero);
      unknown |= truth == math::Truth::unknown;
      const bool positiveTest = comparison == Comparison::equal || comparison == Comparison::less;
      return truth == (positiveTest ? math::Truth::yes : math::Truth::no);
    };
    const auto noninteger = [&](math::XId x) {
      if (const auto q = exact_->rational(x); q.has_value()) {
        return !q->is_integer();
      }
      if (exact_->is_real(x) == math::Truth::no) {
        return true;
      }
      if (const auto floor = exact_->floor_of(x); floor.has_value()) {
        return compare(x, exact_->number(Rational(*floor)), Comparison::unequal);
      }
      unknown = true;
      return false;
    };
    const bool reached = reaches(site.convention, layout, std::span<const math::XId>(values), zero,
                                 exact_->number(Rational(1)), exact_->number(Rational(-1)), compare, noninteger);
    if (auto error = cuts.refusal(); error.has_value()) {
      return std::unexpected(*std::move(error));
    }
    return unknown && !reached ? std::nullopt : std::optional(reached);
  };
  const auto search = [&](const math::Assignment *fixed) -> std::expected<std::optional<Witness>, math::Error> {
    const auto accept = [&](std::span<const Rational> values) {
      return reaches(site.convention, layout, values, Rational(0), Rational(1), Rational(-1), compareRational,
                     [](const Rational &value) { return !value.is_integer(); });
    };
    MARBLE_TRY(found,
               math::find_point(*ctx_, polys, site.scope,
                                {.extra = extra, .fixed = fixed, .valued = valued, .exactTest = testExact}, accept));
    unevaluable = unevaluable || found.unevaluable;
    notRun = notRun || !found.searched;
    abandoned = abandoned || found.abandoned;
    return found.point.has_value() ? std::optional(describe(*ctx_, *found.point, shown_)) : std::nullopt;
  };
  std::expected<std::optional<Witness>, math::Error> inBox = search(nullptr);
  if (!inBox.has_value() || inBox->has_value()) {
    return inBox;
  }
  // Past the box: the parameters are fixed at the decider's witness for each ordering the convention needs (an
  // operand at least 0, or below its size), then where an end of an operand's range passes its bound, and the indices
  // are searched at each.
  const auto below = [&](PolyId size, PolyId index) -> std::expected<PolyId, math::Error> { // size - 1 - index
    MARBLE_TRY(room, ctx_->sub(size, index));
    return ctx_->sub(room, ctx_->constant(Rational(1)));
  };
  std::vector<PolyId> orderings;
  std::vector<PolyId> ends;
  const auto bounded = [&](std::size_t operand, std::optional<PolyId> size) -> std::expected<void, math::Error> {
    orderings.push_back(quantity[operand]);
    if (size.has_value()) {
      MARBLE_TRY(room, below(*size, quantity[operand]));
      orderings.push_back(room);
    }
    MARBLE_TRY(range, rangeOf(site, site.operands[operand]));
    if (range.has_value()) {
      ends.push_back(range->lo);
      if (size.has_value()) {
        MARBLE_TRY(room, below(*size, range->hi));
        ends.push_back(room);
      }
    }
    return {};
  };
  switch (site.convention) {
  case Convention::negativeShift:
  case Convention::negativeParity:
  case Convention::zeroBasePower:
  case Convention::negativeIndexPower:
    MARBLE_RETURN_IF_ERROR(bounded(0, std::nullopt));
    break;
  case Convention::bitPosition:
  case Convention::maskPosition:
    MARBLE_RETURN_IF_ERROR(bounded(0, width));
    break;
  case Convention::lookupOutside:
    for (std::size_t r = 0; r < quantity.size(); ++r) {
      MARBLE_RETURN_IF_ERROR(bounded(r, shape[r]));
    }
    break;
  case Convention::zeroDenominator:
  case Convention::logZero:
  case Convention::divZero:
  case Convention::modZero:
  case Convention::phaseZero:
    break; // an equality: only the box
  }
  for (const bool byEnds : {false, true}) {
    for (const PolyId q : byEnds ? ends : orderings) {
      MARBLE_TRY(verdict, math::sign(*ctx_, q, byEnds ? math::Scope{} : site.scope));
      if (verdict.kind != math::SignKind::mixed || !verdict.witness.has_value()) {
        continue;
      }
      std::expected<std::optional<Witness>, math::Error> there = search(&*verdict.witness);
      if (!there.has_value() || there->has_value()) {
        return there;
      }
    }
  }
  // The reason says exactly what happened: a search not run, or cut short, never reads "no point reaches it".
  if (unevaluable) {
    why = "the search cannot evaluate a value the site reads (a const's value, an irrational factor, or a value past a "
          "budget at a point)";
  } else if (notRun) {
    why = "the witness search was not run: its box, points times terms, is past the cap of 2^20, and range analysis "
          "and the decider do not prove it";
  } else if (abandoned) {
    why = "the witness search was cut short: a size cannot be evaluated at a point of the parameters, and range "
          "analysis and the decider do not prove it";
  } else {
    why = "no point of the search reaches it, and range analysis and the decider do not prove it";
  }
  return std::optional<Witness>();
}

} // namespace marble::obligations
