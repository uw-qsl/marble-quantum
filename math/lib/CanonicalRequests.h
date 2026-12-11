#pragma once

// How a step of the canonicalizer or of its Ranges asks for a form, a range or a value (Canonicalizer.h): a request
// (ChildRequest, TraversalFrame.h). An answer a memo keeps, or an error found before any work, is known at once and
// no frame is made; any other is its step's, visited on the one explicit stack. Internal to math/lib.

#include <format>
#include <functional>
#include <optional>
#include <utility>
#include <variant>

#include "Canonicalizer.h"
#include "Ranges.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math::detail {

inline auto Canonicalizer::form_of(ExprId e) {
  std::optional<std::expected<PolyId, Error>> known;
  std::variant<std::monostate, Question> asked; // the question to compute, where no form is known
  if (std::expected<std::variant<PolyId, Question>, Error> found = question(e); !found.has_value()) {
    known = std::unexpected(std::move(found).error());
  } else if (const PolyId *kept = std::get_if<PolyId>(&*found)) {
    known = *kept;
  } else {
    asked = std::get<Question>(*std::move(found));
  }
  return ChildRequest{.known = std::move(known),
                      .make = [this, e, asked] { return computed_form(e, std::get<Question>(asked)); },
                      .take = std::identity{}};
}

inline auto Canonicalizer::one_value(PolyId form) {
  std::optional<std::expected<std::optional<PolyId>, Error>> known;
  ExprId written;
  const Context::Store::PolyEntry &entry = ctx_.store().polys[form.value()];
  const std::optional<SymbolId> symbol = ctx_.as_symbol(form);
  // an opaque index atom (no binder) that reads a free variable and no bound one: its range may be one value
  const bool may_be_one_value = entry.sort == Sort::index && entry.reads_free && entry.free_bound == 0 && symbol &&
                                ctx_.data(*symbol).kind == SymbolKind::opaque && !is_binder(ctx_.data(*symbol).op);
  if (!may_be_one_value) {
    known.emplace(std::nullopt);
  } else if (std::expected<ExprId, Error> back = formula_of(ctx_, formulas_, form, ctx_.budget()); !back.has_value()) {
    if (back.error().code == ErrorCode::budget_exceeded) {
      known = std::unexpected(std::move(back).error());
    } else {
      known.emplace(std::nullopt); // no formula writes it
    }
  } else {
    written = *back;
  }
  return ChildRequest{.known = std::move(known),
                      .make = [this, written] { return range_of_one_value(written); },
                      .take = std::identity{}};
}

inline auto Ranges::range_of(ExprId e) {
  std::optional<std::expected<Range, Error>> known;
  const Formulas::Arena::Entry &entry = formulas_.arena().at(e);
  const FormulaUnderBinders key = under_binders(e);
  if (entry.sort != Sort::index && !integral(formulas_, e)) {
    known = fail(ErrorCode::misuse,
                 std::format("the range of a {} formula", entry.sort == Sort::tuple ? "tuple" : "scalar"));
  } else if (const auto found = memo_.find(key); found != memo_.end()) {
    known = found->second;
  }
  return ChildRequest{
      .known = std::move(known), .make = [this, e, key] { return computed_range(e, key); }, .take = std::identity{}};
}

inline auto Ranges::parameters_only(ExprId e) {
  // Memoized, so a shared subformula is read once rather than once per path, which can be exponential in its depth.
  std::optional<std::expected<std::optional<PolyId>, Error>> known;
  const FormulaUnderBinders key = under_binders(e);
  if (const auto found = parameters_.find(key); found != parameters_.end()) {
    known = found->second;
  }
  return ChildRequest{
      .known = std::move(known), .make = [this, e, key] { return parameters_form(e, key); }, .take = std::identity{}};
}

} // namespace marble::math::detail
