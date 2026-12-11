#pragma once

#include "Normalize/Declarations/RuleShape.h"

namespace marble::normalize {
struct Rule;
template <class Declaration> const Rule *ruleForComposition();
} // namespace marble::normalize

namespace marble::declaration {

namespace detail {
// Keep the declaration's type identity even when two schedules give it the same printed name.
struct RuleIdentity {
  const normalize::Rule *(*target)();
};
template <class Declaration>
concept CompositionTarget = NamedRule<Declaration> || std::derived_from<Declaration, Case>;
template <CompositionTarget Declaration>
inline constexpr RuleIdentity ruleIdentity{&normalize::ruleForComposition<Declaration>};
} // namespace detail

template <detail::NamedRule RuleType, detail::Summable Term>
[[nodiscard]] Condition applies(Term &&term, source_location source = source_location::current()) {
  using Result = detail::SumResult<Term>;
  return detail::make<Condition>(detail::Operation::applies, {detail::Access::id(Result(std::forward<Term>(term)))},
                                 source, {}, &detail::ruleIdentity<RuleType>);
}

// A unique result replaces the subject. No application preserves it. Distinct results make the caller inapplicable.
template <detail::CompositionTarget RuleType, detail::Summable Term>
[[nodiscard]] auto rewritten_by(Term &&term, source_location source = source_location::current()) {
  using Result = detail::SumResult<Term>;
  return detail::make<Result>(detail::Operation::rewrittenBy, {detail::Access::id(Result(std::forward<Term>(term)))},
                              source, {}, &detail::ruleIdentity<RuleType>);
}

} // namespace marble::declaration
