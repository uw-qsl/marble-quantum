#pragma once

// The reader of the polynomial text form: its grammar and sorts are in Parse.cpp, which reads expressions, and
// ParseAtoms.cpp reads their atoms. Internal to math/lib.

#include <array>
#include <format>
#include <optional>
#include <utility>
#include <vector>

#include "Lexer.h"
#include "NoInline.h"
#include "Predicates.h"
#include "Store.h"
#include "marble/math/FunctionRef.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math::detail {

class PolyReader {
public:
  PolyReader(Context *ctx, std::vector<Token> tokens, Sort sort)
      : ctx_(*ctx), meter_(meter_of(*ctx)), tokens_(std::move(tokens)), expected_(sort) {}

  std::expected<PolyId, Error> all();

private:
  [[nodiscard]] const Token &peek() const { return tokens_[pos_]; }
  [[nodiscard]] bool at_punct(char c) const { return peek().kind == TokenKind::punct && peek().text[0] == c; }

  // The reading functions below are steps on one explicit stack (TraversalFrame.h): a level of nesting asks for the
  // next with co_await, so no nesting exhausts the native stack (DeepestNestingTest.cpp reads the deepest text on a
  // small stack).
  template <class Value> using Step = Traversal<std::expected<Value, Error>>;

  // The next token as a message names it.
  [[nodiscard]] MARBLE_NOINLINE std::string describe() const {
    return peek().kind == TokenKind::end ? "the end of the text" : std::format("'{}'", peek().text);
  }
  // An error of `code` at `offset`, its message formatted here.
  template <class... Args>
  [[nodiscard]] MARBLE_NOINLINE std::unexpected<Error>
  error_at(std::uint32_t offset, ErrorCode code, std::format_string<Args...> message, Args &&...args) const {
    return fail(code, std::format(message, std::forward<Args>(args)...), offset);
  }
  // A parse error at the next token.
  template <class... Args>
  [[nodiscard]] std::unexpected<Error> error(std::format_string<Args...> message, Args &&...args) const {
    return error_at<Args...>(peek().offset, ErrorCode::parse, message, std::forward<Args>(args)...);
  }
  // `cause` at `offset`, misuse of an operation by the text a parse error.
  [[nodiscard]] std::unexpected<Error> error_at(std::uint32_t offset, Error cause) const {
    if (cause.code == ErrorCode::misuse) {
      cause.code = ErrorCode::parse; // misuse of an operation by the text is malformed text
    }
    cause.offset = offset;
    return std::unexpected(std::move(cause));
  }
  std::expected<void, Error> expect(char c) {
    if (!at_punct(c)) {
      return error("expected '{}', found {}", c, describe());
    }
    ++pos_;
    return {};
  }

  // A request (ChildRequest) for `step` read where `sort` is expected: an index value that came out scalar must be an
  // integer (as_index).
  auto read_as(Sort sort, Step<PolyId> (PolyReader::*step)()) {
    return ChildRequest{.known = std::optional<std::expected<PolyId, Error>>(),
                        .make =
                            [this, sort, step] {
                              expected_ = sort;
                              return (this->*step)();
                            },
                        .take = [this, sort, outer = expected_, offset = peek().offset](
                                    std::expected<PolyId, Error> out) -> std::expected<PolyId, Error> {
                          expected_ = outer;
                          if (!out.has_value() || sort != Sort::index) {
                            return out;
                          }
                          return checked(as_index(ctx_, *out, meter_), offset);
                        }};
  }

  // The summands' terms are collected and the sum is built once: adding one summand at a time would canonicalize every
  // partial sum, quadratic in the number of terms.
  Step<PolyId> expr();

  Step<PolyId> term();
  std::expected<PolyId, Error> product(std::vector<PolyId> run, std::span<const std::uint32_t> offsets);

  // The reader's levels (each a frame on the explicit stack) are bounded by what printing a value of the deepest symbol
  // nesting can need: each symbol level reads as an argument's term and, at most, its leading '-'; a power's
  // parenthesized exponent at the leaf takes three more.
  static constexpr std::uint32_t kMaxLevels = 2 * kMaxDepth + 3;

  Step<PolyId> unary();
  // The refusal of a level past kMaxLevels.
  [[nodiscard]] MARBLE_NOINLINE std::unexpected<Error> refuse_deeper_nesting() const;

  // A primary, and its power where '^' follows; power_of builds the power of what was read.
  Step<PolyId> power();
  MARBLE_NOINLINE std::expected<PolyId, Error> power_of(PolyId base, std::uint32_t base_offset, PolyId exponent,
                                                        std::uint32_t caret);

  Step<PolyId> primary();

  [[nodiscard]] std::expected<PolyId, Error> checked(std::expected<PolyId, Error> value, std::uint32_t offset) const {
    return value.has_value() ? value : error_at(offset, value.error());
  }

  std::expected<PolyId, Error> variable(const Token &token);

  // The items up to `close`, the i-th read in sort(i).
  Step<std::vector<PolyId>> list(char close, FunctionRef<Sort(std::size_t)> sort);

  Step<PolyId> call(const Token &name);

  Context &ctx_;
  Meter &meter_;
  std::vector<Token> tokens_;
  Sort expected_;
  std::size_t pos_ = 0;
  int depth_ = 0;
  std::vector<std::size_t> binders_; // per enclosing binder, outermost first: its number of extents
};

} // namespace marble::math::detail
