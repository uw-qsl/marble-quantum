#pragma once

// The decision questions with fast paths ahead of a reference path (equal and canonical_zero, reads, nonneg) check each
// fast answer against the reference in the builds with assertions. A fast path is exact only where its own
// representation decides as the reference does (a point of the scope, normal products, a comparison product's weight,
// a product's factor signs), and nothing else checks that; a disagreement is an internal fault that names the question,
// the path and the formulas, so that any test of any suite that reaches a wrong fast answer fails where it is made.

#include <format>
#include <optional>
#include <source_location>
#include <string_view>

#include "marble/math/Context.h"
#include "marble/math/Error.h"

namespace marble::math::detail {

#ifdef NDEBUG
inline constexpr bool kChecksFastPaths = false;
#else
inline constexpr bool kChecksFastPaths = true;
#endif

// The steps a reference may take to check one fast answer, in a check scope of its own (charged to no meter, its memos
// undone when it ends); a reference past them checks nothing. Fixed and small, so that a check adds at most this much
// work to a question on the builds with assertions, whatever the program; enough for the canonical forms of the unit
// tests' formulas (products of up to about 32 sums). Not a setting: it changes no answer, only how much of a build with
// assertions is checked.
inline constexpr std::uint64_t kFastPathCheckSteps = 10'000;

// `reference()`'s answer (a std::expected) computed in a check scope within kFastPathCheckSteps; nullopt where it did
// not finish or refused.
template <class Reference>
auto checked_reference(Context &ctx, Reference &&reference)
    -> std::optional<typename decltype(reference())::value_type> {
  const MeterScope check(ctx, ScopeKind::check, kFastPathCheckSteps);
  auto answer = reference();
  if (!answer.has_value()) {
    return std::nullopt;
  }
  return std::move(*answer);
}

// The internal fault of a fast path that the reference contradicts: the question, the path, both answers and what was
// asked about.
inline std::unexpected<Error> fast_path_fault(std::string_view question, std::string_view path, std::string_view fast,
                                              std::string_view reference, std::string_view subject,
                                              std::source_location where = std::source_location::current()) {
  return internal_error(std::format("{}: its fast path `{}` answered {} where the reference answers {}, for {}",
                                    question, path, fast, reference, subject),
                        where);
}

} // namespace marble::math::detail
