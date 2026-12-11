#pragma once

// The compiler's failure checks, one line each, as marble_math's MARBLE_TRY is (marble/math/Error.h): a fallible call's
// mlir::FailureOr or LogicalResult, and mlir::failure() from the enclosing function where it failed (its diagnostic,
// where it has one, already emitted by the call).

#include "mlir/Support/LogicalResult.h"

// MARBLE_CHECK(variable, expression): binds `variable` to the FailureOr (or LogicalResult) `expression`, and returns
// mlir::failure() where it failed; `variable` stays the FailureOr, *variable its value. (The argument `variable` is a
// name being declared, so it cannot be parenthesized; the expression is the rest of the arguments, so that its commas,
// a template's or a braced list's, are its own.) MARBLE_CO_CHECK is the same in a walker on the shared frames
// (marble/math/TraversalFrame.h), which leaves by co_return.
#define MARBLE_CHECK(variable, ...) MARBLE_DETAIL_CHECK(return, variable, __VA_ARGS__)
#define MARBLE_CO_CHECK(variable, ...) MARBLE_DETAIL_CHECK(co_return, variable, __VA_ARGS__)
// NOLINTBEGIN(bugprone-macro-parentheses)
#define MARBLE_DETAIL_CHECK(exit_frame, variable, ...)                                                                 \
  auto variable = (__VA_ARGS__);                                                                                       \
  if (mlir::failed(variable)) [[unlikely]] {                                                                           \
    exit_frame mlir::failure();                                                                                        \
  }
// NOLINTEND(bugprone-macro-parentheses)

// MARBLE_CHECK_OK(expression): returns mlir::failure() where the LogicalResult or FailureOr `expression` failed;
// MARBLE_CO_CHECK_OK the same by co_return.
#define MARBLE_CHECK_OK(...) MARBLE_DETAIL_CHECK_OK(return, __VA_ARGS__)
#define MARBLE_CO_CHECK_OK(...) MARBLE_DETAIL_CHECK_OK(co_return, __VA_ARGS__)
#define MARBLE_DETAIL_CHECK_OK(exit_frame, ...)                                                                        \
  do {                                                                                                                 \
    if (mlir::failed(__VA_ARGS__)) [[unlikely]] {                                                                      \
      exit_frame mlir::failure();                                                                                      \
    }                                                                                                                  \
  } while (false)
