#include "Lexer.h"

#include <charconv>
#include <format>

namespace marble::math::detail {
namespace {

bool is_word(char c) { return is_letter(c) || is_digit(c) || c == '_'; }

std::string printable(char c) {
  const auto byte = static_cast<unsigned char>(c);
  return byte >= 0x20 && byte < 0x7F ? std::string(1, c) : std::format("\\x{:02x}", byte);
}

} // namespace

std::expected<std::vector<Token>, Error> tokenize(std::string_view source, Syntax syntax) {
  if (source.starts_with(kUnprinted)) {
    // A text that was not printed reads back as a text-budget refusal.
    return std::unexpected(Error{.code = ErrorCode::budget_exceeded,
                                 .message = std::string(source) + ". Read the original expression.",
                                 .refusal_details = std::make_shared<const RefusalDetails>(RefusalDetails{
                                     .kind = RefusalKind::resource,
                                     .resource = Resource{.name = std::string(knobName(Knob::text_size))},
                                     .site = "math.text"})});
  }
  const bool formula = syntax == Syntax::formula;
  std::vector<Token> tokens;
  std::size_t i = 0;
  const auto at = [&](std::size_t k) { return static_cast<std::uint32_t>(k); };
  while (i < source.size()) {
    const char c = source[i];
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      ++i;
      continue;
    }
    const std::size_t start = i;
    if (is_digit(c)) {
      const auto digits = [&] {
        while (i < source.size() && is_digit(source[i])) {
          ++i;
        }
      };
      digits();
      // A decimal: a fraction and an exponent, each followed by a digit (`Range 3. body` ends a binder's shape).
      if (formula && i + 1 < source.size() && source[i] == '.' && is_digit(source[i + 1])) {
        ++i;
        digits();
      }
      if (formula && i + 1 < source.size() && (source[i] == 'e' || source[i] == 'E')) {
        const std::size_t sign = i + 1 < source.size() && (source[i + 1] == '+' || source[i + 1] == '-') ? 1 : 0;
        if (i + 1 + sign < source.size() && is_digit(source[i + 1 + sign])) {
          i += 1 + sign;
          digits();
        }
      }
      if (i < source.size() && is_word(source[i])) {
        return fail(ErrorCode::parse, std::format("malformed number '{}'", source.substr(start, i + 1 - start)), at(i));
      }
      tokens.push_back(Token{.kind = TokenKind::number, .text = source.substr(start, i - start), .offset = at(start)});
      continue;
    }
    if (is_letter(c) || (formula && c == '@')) { // @a: a program's const or table, in a formula
      const std::size_t name_start = c == '@' ? ++i : i;
      while (i < source.size() && is_word(source[i])) {
        ++i;
      }
      if (i == name_start || !is_letter(source[name_start])) {
        return fail(ErrorCode::parse, "'@' is not followed by a name", at(start));
      }
      tokens.push_back(Token{.kind = c == '@' ? TokenKind::symbol : TokenKind::name,
                             .text = source.substr(name_start, i - name_start),
                             .offset = at(start)});
      continue;
    }
    if (c == '$') {
      ++i;
      const std::size_t text_start = i;
      const bool outside = formula && i < source.size() && source[i] == '^'; // $^k: a binder outside the text
      i += outside ? 1 : 0;
      const std::size_t name_start = i;
      const bool bound = outside || (i < source.size() && is_digit(source[i]));
      while (i < source.size() && (bound ? is_digit(source[i]) : is_word(source[i]))) {
        ++i;
      }
      if (i == name_start || (!bound && !is_letter(source[name_start]))) {
        return fail(ErrorCode::parse, "'$' is not followed by a variable name", at(start));
      }
      Token token{.kind = TokenKind::var, .text = source.substr(text_start, i - text_start), .offset = at(start)};
      while (i < source.size() && source[i] == '.') {
        const std::size_t index_start = ++i;
        while (i < source.size() && is_digit(source[i])) {
          ++i;
        }
        std::uint32_t index = 0;
        const auto [end, error] = std::from_chars(source.data() + index_start, source.data() + i, index);
        if (i == index_start || error != std::errc() || end != source.data() + i || index == 0 ||
            (i < source.size() && is_word(source[i]))) {
          return fail(ErrorCode::parse, std::format("the path of ${} is not a list of positive integers", token.text),
                      at(index_start));
        }
        token.path.push_back(index);
      }
      tokens.push_back(std::move(token));
      continue;
    }
    if (formula && i + 1 < source.size()) {
      const std::string_view two = source.substr(i, 2);
      if (two == "==" || two == "!=" || two == "<=" || two == ">=" || two == "<<" || two == ">>") {
        tokens.push_back(Token{.kind = TokenKind::punct, .text = two, .offset = at(i)});
        i += 2;
        continue;
      }
    }
    if (std::string_view("+-*/^()[],").find(c) != std::string_view::npos ||
        (formula && std::string_view(".:&<>{}").find(c) != std::string_view::npos)) {
      tokens.push_back(Token{.kind = TokenKind::punct, .text = source.substr(i, 1), .offset = at(i)});
      ++i;
      continue;
    }
    return fail(ErrorCode::parse, std::format("unexpected character '{}'", printable(c)), at(i));
  }
  tokens.push_back(Token{.kind = TokenKind::end, .offset = at(source.size())});
  return tokens;
}

} // namespace marble::math::detail
