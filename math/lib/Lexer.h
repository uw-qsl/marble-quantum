#pragma once

// Tokens of the text forms: polynomials and formulas (Formula.h). Internal to math/lib.

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

#include "marble/math/Error.h"

namespace marble::math::detail {

constexpr bool is_letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
constexpr bool is_digit(char c) { return c >= '0' && c <= '9'; }

enum class TokenKind : std::uint8_t { number, name, var, symbol, punct, end };

// A formula's text adds decimals (0.25, 1e-3), @a, '.', ':', '&', '<', '>', '{', '}' and the operators
// == != <= >= << >>.
enum class Syntax : std::uint8_t { poly, formula };

struct Token {
  TokenKind kind = TokenKind::end;
  std::string_view text; // number: digits (a decimal's too); name; var: the name after '$'; symbol: after '@'; punct
  std::vector<std::uint32_t> path; // var: its components
  std::uint32_t offset = 0;        // byte offset in the source
};

// The start of the marker that a never-failing printer writes for a text past the text budget (Budget.h, unprinted).
inline constexpr std::string_view kUnprinted = "<not printed: ";

// Splits `source` into tokens, ending with one `end` token. Rejects malformed text, including a var path that is not
// a list of positive integers, with error.parse at the offending byte. The tokens view `source`, which must outlive
// them. A marker of a text not printed (kUnprinted) is that refusal again, error.budget_exceeded: never a value.
std::expected<std::vector<Token>, Error> tokenize(std::string_view source, Syntax syntax = Syntax::poly);

} // namespace marble::math::detail
