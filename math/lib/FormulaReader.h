#pragma once

// The formula reader (Formula.h). The program syntax, by precedence, loosest first:
//   expr     := sum $x : shape. expr | prod $x : shape. expr | if cond then expr else expr | xor
//   xor      := and ('xor' and)*            and   := shift ('&' shift)*      shift := sum_ (('<<' | '>>') sum_)*
//   sum_     := product (('+' | '-') product)*     product := unary (('*' | '/' | 'div' | 'mod') unary)*
//   unary    := '-' unary | power            power := postfix ('^' unary)?   postfix := primary ('.' r)*
//   primary  := number | decimal | $x | name | name(args) | @a | @t[args] | @u{args} | (expr, ...) | [cond] | im | pi
//   cond     := conj ('or' conj)*            conj  := negation ('and' negation)*
//   negation := 'not' negation | (cond) | xor ('==' | '!=' | '<' | '<=' | '>' | '>=') xor
//   shape    := Range size ('*' Range size)*   size := number | name | (xor), a formula in parameters
// The operators, calls and comparisons are spelled as their rows say (FormulaOps.def). A binder form is never an
// operand: sum, prod and if stand only where a whole expression does. A binder's variable is bound in its body; bound
// variables become de Bruijn indices, so formulas that differ only in their names are one. Expressions are read in
// FormulaParse.cpp, infix operators in FormulaInfix.cpp, primaries and conditions in FormulaAtoms.cpp. Internal to
// math/lib.

#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "FormulaArena.h"
#include "Lexer.h"
#include "NoInline.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math::detail {

class Reader {
public:
  Reader(Formulas *formulas, const Budget *budget, std::vector<Token> tokens)
      : formulas_(*formulas), budget_(*budget), tokens_(std::move(tokens)) {}

  std::expected<ExprId, Error> all();

private:
  struct Bound {
    std::string_view name;
    std::size_t axes = 1;
  };
  struct Primary {
    std::expected<ExprId, Error> result;
    std::size_t end = 0;
    std::uint64_t made = 0; // the nodes reading it made, counted again where it is read again
  };

  [[nodiscard]] const Token &peek(std::size_t ahead = 0) const {
    return tokens_[std::min(pos_ + ahead, tokens_.size() - 1)];
  }
  [[nodiscard]] bool at(std::string_view punct) const {
    return peek().kind == TokenKind::punct && peek().text == punct;
  }
  [[nodiscard]] bool at_word(std::string_view word) const {
    return peek().kind == TokenKind::name && peek().text == word;
  }
  // The word of `op`'s row here (sum, prod, if, not, and, or).
  [[nodiscard]] bool at_op(FormulaOp op) const { return at_word(info(op).spelling); }
  // The operator `spelling` here: a word (div, mod, xor) or punctuation.
  [[nodiscard]] bool at_spelling(std::string_view spelling) const {
    return is_letter(spelling.front()) ? at_word(spelling) : at(spelling);
  }
  // The reading functions below are steps on one explicit stack (TraversalFrame.h): a level of nesting asks for the
  // next with co_await, so no nesting exhausts the native stack; kMaxFormulaDepth is formula()'s limit (Store.h).
  template <class Value> using Step = Traversal<std::expected<Value, Error>>;

  // The next token as a message names it.
  [[nodiscard]] MARBLE_NOINLINE std::string describe() const {
    return peek().kind == TokenKind::end ? "the end of the text" : std::format("'{}'", peek().text);
  }
  // A parse error at `offset`, its message formatted here.
  template <class... Args>
  [[nodiscard]] MARBLE_NOINLINE std::unexpected<Error>
  error_at(std::uint32_t offset, std::format_string<Args...> message, Args &&...args) const {
    return fail(ErrorCode::parse, std::format(message, std::forward<Args>(args)...), offset);
  }
  // A parse error at the next token.
  template <class... Args>
  [[nodiscard]] std::unexpected<Error> error(std::format_string<Args...> message, Args &&...args) const {
    return error_at<Args...>(peek().offset, message, std::forward<Args>(args)...);
  }
  std::expected<void, Error> expect(std::string_view punct);
  std::expected<void, Error> expect_word(std::string_view word);
  // Interns the node, with formula()'s errors at `offset`; misuse of an operation by the text is a parse error.
  std::expected<ExprId, Error> make(Formula node, std::uint32_t offset);
  // The node of `op` over `args`, built in a frame of its own.
  MARBLE_NOINLINE std::expected<ExprId, Error> make(FormulaOp op, std::vector<ExprId> args, std::uint32_t offset);
  // A request (ChildRequest) for the step `make` makes, read one level deeper; a level past kMaxFormulaDepth is
  // refused (brackets, calls, signs, exponents, binders, branches).
  template <class Make> auto nested(Make make) {
    using Answer = decltype(make().answer());
    std::optional<Answer> refused;
    if (std::cmp_greater_equal(levels_, kMaxFormulaDepth)) {
      refused = refuse_deeper_nesting();
    }
    return ChildRequest{.known = std::move(refused),
                        .make =
                            [this, make = std::move(make)] {
                              ++levels_;
                              return make();
                            },
                        .take =
                            [this](Answer read) {
                              --levels_;
                              return read;
                            }};
  }
  // The refusal of a level past kMaxFormulaDepth.
  [[nodiscard]] MARBLE_NOINLINE std::unexpected<Error> refuse_deeper_nesting() const;

  // FormulaParse.cpp; infix and infix_operator are in FormulaInfix.cpp.
  Step<ExprId> expr();
  Step<ExprId> binder();
  Step<std::vector<ExprId>> shape();
  Step<ExprId> infix();
  // The infix operator at the next token, with its parse level.
  [[nodiscard]] std::optional<std::pair<FormulaOp, int>> infix_operator() const;
  Step<ExprId> unary();
  Step<ExprId> postfix();
  Step<std::vector<ExprId>> list(std::string_view close);

  // FormulaAtoms.cpp.
  // A request: a primary read before at this token and level is known at once (its nodes counted again).
  auto primary();
  Step<ExprId> read_primary();
  Step<ExprId> bracketed();
  Step<ExprId> named(const Token &token);
  Step<ExprId> symbol(const Token &token);
  std::expected<ExprId, Error> variable(const Token &token);
  std::expected<ExprId, Error> number(const Token &token);
  Step<ExprId> cond();
  Step<ExprId> conjunction();
  Step<ExprId> connected(FormulaOp op, Step<ExprId> (Reader::*operand)());
  Step<ExprId> negation();
  // `nodes` more of the tree read, refused past budget_.value_size at `offset`.
  std::expected<void, Error> count(std::uint64_t nodes, std::uint32_t offset);
  [[nodiscard]] std::optional<FormulaOp> comparison_at(std::size_t ahead) const;

  Formulas &formulas_;
  const Budget &budget_;
  std::vector<Token> tokens_;
  std::size_t pos_ = 0;
  int levels_ = 0;
  std::uint64_t made_ =
      0; // the nodes of the tree as written, within budget_.value_size: an attempt undone is uncounted
  std::vector<Bound> bound_;                                       // the enclosing binders, outermost first
  ankerl::unordered_dense::map<std::uint64_t, Primary> primaries_; // by token and nesting level
};

// A primary reads the same at a token whatever the path to it, since binders are lexical. The memo lets the
// backtracking in negation() read each primary once; without it the work would double at each nesting level, as in
// [([$x == 0]) == 0].
inline auto Reader::primary() {
  const std::uint64_t key = (static_cast<std::uint64_t>(pos_) << 32U) | static_cast<std::uint32_t>(levels_);
  std::optional<std::expected<ExprId, Error>> known;
  if (const auto found = primaries_.find(key); found != primaries_.end()) {
    if (std::expected<void, Error> counted = count(found->second.made, peek().offset); !counted.has_value()) {
      known = std::unexpected(std::move(counted).error());
    } else {
      pos_ = found->second.end;
      known = found->second.result;
    }
  }
  return ChildRequest{.known = std::move(known),
                      .make = [this] { return read_primary(); },
                      .take =
                          [this, key, before = made_](std::expected<ExprId, Error> out) {
                            primaries_.emplace(key, Primary{.result = out, .end = pos_, .made = made_ - before});
                            return out;
                          }};
}

} // namespace marble::math::detail
