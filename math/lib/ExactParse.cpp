// Reading an exact expression's text (ExactExpr.h), as text() writes a closed one: numbers (integers and p/q), pi, I,
// exp(2 * pi * I * r), sqrt, arccos, arctan, cos, sin, exp, log or ln, abs, conj, arg, max, + and −, * and /, ^ or **,
// and parentheses, nested at most kMaxFormulaDepth deep. The builders take the parts, so what is read is in normal
// form, and text(x) reads back as x.

#include <algorithm>
#include <array>
#include <cctype>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "ExactAlgebraic.h"
#include "Store.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {
namespace {

class Reader {
public:
  Reader(ExactExprs &exprs, std::string_view text) : x_(exprs), text_(text) {}

  std::expected<XId, Error> whole() {
    MARBLE_TRY(out, Frame::run(Request{.part = Part::sum}, [this](Request request) { return read(request); }));
    skip();
    if (at_ != text_.size()) {
      return error("an operator or the end");
    }
    return out;
  }

private:
  enum class Part : std::uint8_t { sum, product, power, unary, primary, call };
  struct Request {
    Part part;
    std::string_view function = {};
  };
  using Frame = TraversalFrame<Request, std::expected<XId, Error>>;

  Frame read(Request request) {
    switch (request.part) {
    case Part::sum:
      return sum();
    case Part::product:
      return product();
    case Part::power:
      return power();
    case Part::unary:
      return unary();
    case Part::primary:
      return primary();
    case Part::call:
      return call(request.function);
    }
    return primary();
  }

  [[nodiscard]] std::unexpected<Error> error(std::string_view expected) const {
    return fail(ErrorCode::parse, std::format("expected {} in an exact expression", expected),
                static_cast<std::uint32_t>(at_));
  }
  void skip() {
    while (at_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[at_])) != 0) {
      ++at_;
    }
  }
  bool eat(std::string_view token) {
    skip();
    if (text_.substr(at_).starts_with(token)) {
      at_ += token.size();
      return true;
    }
    return false;
  }

  Frame sum() {
    MARBLE_CO_TRY(first, ((co_await Request{.part = Part::product})));
    std::vector<XId> terms{first};
    while (true) {
      if (eat("+")) {
        MARBLE_CO_TRY(t, ((co_await Request{.part = Part::product})));
        terms.push_back(t);
      } else if (eat("-")) {
        MARBLE_CO_TRY(t, ((co_await Request{.part = Part::product})));
        terms.push_back(x_.neg(t));
      } else {
        co_return x_.add(terms);
      }
    }
  }

  Frame product() {
    MARBLE_CO_TRY(first, ((co_await Request{.part = Part::power})));
    XId out = first;
    while (true) {
      skip();
      if (text_.substr(at_).starts_with("**")) {
        co_return out;
      }
      if (eat("*")) {
        MARBLE_CO_TRY(f, ((co_await Request{.part = Part::power})));
        out = x_.mul(out, f);
      } else if (eat("/")) {
        MARBLE_CO_TRY(f, ((co_await Request{.part = Part::power})));
        out = x_.quotient(out, f);
      } else {
        co_return out;
      }
    }
  }

  Frame power() {
    MARBLE_CO_TRY(base, ((co_await Request{.part = Part::unary})));
    if (eat("**") || eat("^")) {
      MARBLE_CO_TRY(exponent, ((co_await Request{.part = Part::unary})));
      co_return x_.pow(base, exponent);
    }
    co_return base;
  }

  // A parenthesis, call or sign counts toward the existing exact reader nesting limit.
  Frame unary() {
    if (depth_ == detail::kMaxFormulaDepth) {
      co_return error(std::format("at most {} levels of nesting", detail::kMaxFormulaDepth));
    }
    ++depth_;
    std::expected<XId, Error> out =
        eat("-") ? (co_await Request{.part = Part::unary}).transform([&](XId a) { return x_.neg(a); })
                 : (co_await Request{.part = Part::primary});
    --depth_;
    co_return out;
  }

  Frame call(std::string_view name) {
    if (!eat("(")) {
      co_return error("(");
    }
    std::vector<XId> args;
    do {
      MARBLE_CO_TRY(a, ((co_await Request{.part = Part::sum})));
      args.push_back(a);
    } while (eat(","));
    if (!eat(")")) {
      co_return error(")");
    }
    if (name == "max") {
      co_return x_.max(args);
    }
    if (const std::optional<std::uint32_t> f = x_.registered(name)) { // a host's function, as text() writes its call
      co_return x_.call(*f, args);
    }
    if (args.size() != 1) {
      co_return error("one argument");
    }
    // the functions of one argument, every one text() writes, so each reads back
    using Builder = XId (ExactExprs::*)(XId);
    static constexpr std::array<std::pair<std::string_view, Builder>, 11> kUnary{{{"sqrt", &ExactExprs::sqrt},
                                                                                  {"arccos", &ExactExprs::acos},
                                                                                  {"arctan", &ExactExprs::atan},
                                                                                  {"cos", &ExactExprs::cos},
                                                                                  {"sin", &ExactExprs::sin},
                                                                                  {"exp", &ExactExprs::exp},
                                                                                  {"log", &ExactExprs::log},
                                                                                  {"ln", &ExactExprs::log},
                                                                                  {"abs", &ExactExprs::abs},
                                                                                  {"conj", &ExactExprs::conj},
                                                                                  {"arg", &ExactExprs::arg}}};
    const auto *found = std::ranges::find(kUnary, name, &std::pair<std::string_view, Builder>::first);
    co_return found != kUnary.end() ? std::expected<XId, Error>((x_.*found->second)(args[0]))
                                    : error("a function of exact expressions");
  }

  Frame primary() {
    skip();
    if (eat("(")) {
      MARBLE_CO_TRY(inner, ((co_await Request{.part = Part::sum})));
      if (!eat(")")) {
        co_return error(")");
      }
      co_return inner;
    }
    if (at_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[at_])) != 0) {
      const std::size_t start = at_;
      while (at_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[at_])) != 0) {
        ++at_;
      }
      MARBLE_CO_TRY(value, (Integer::from_decimal(text_.substr(start, at_ - start))));
      co_return x_.number(Rational(value));
    }
    const std::size_t start = at_;
    while (at_ < text_.size() &&
           (std::isalpha(static_cast<unsigned char>(text_[at_])) != 0 ||
            (at_ > start && (std::isdigit(static_cast<unsigned char>(text_[at_])) != 0 || text_[at_] == '_')))) {
      ++at_; // a name: a letter, then letters, digits and underscores (fourier_success)
    }
    const std::string_view word = text_.substr(start, at_ - start);
    if (word == "pi") {
      co_return x_.pi();
    }
    if (word == "I") {
      co_return x_.imag();
    }
    if ((word == "alg" || word == "algre" || word == "algim" || word == "algmod") && at_ < text_.size() &&
        text_[at_] == '[') { // an algebraic number: alg[c0, …; k]
      const std::size_t close = text_.find(']', at_);
      if (close == std::string_view::npos) {
        co_return error("]");
      }
      const std::string_view body = text_.substr(at_ + 1, close - at_ - 1);
      at_ = close + 1;
      co_return x_.algebraic().read(word, body);
    }
    if (!word.empty()) {
      co_return co_await Request{.part = Part::call, .function = word};
    }
    co_return error("a number, a name or (");
  }

  ExactExprs &x_;
  std::string_view text_;
  std::size_t at_ = 0;
  std::uint32_t depth_ = 0; // the nesting at `at_`
};

} // namespace

std::expected<XId, Error> ExactExprs::parse(std::string_view text) { return Reader(*this, text).whole(); }

} // namespace marble::math
