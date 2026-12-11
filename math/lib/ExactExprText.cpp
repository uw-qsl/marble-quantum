// An exact expression's text, as the reports print it (ExactExpr.h).

#include <algorithm>
#include <format>
#include <set>

#include "Cost.h"
#include "ExactAlgebraic.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {
namespace {

// Precedence: a sum binds loosest, then a product or quotient, then a power; calls and atoms bind tightest.
constexpr int kSum = 1;
constexpr int kProduct = 2;
constexpr int kPower = 3;
constexpr int kAtom = 4;
constexpr int kPowerBase = 5; // a power's base: a leaf that is a power itself is wrapped, (2^n)^2

std::string wrapped(const std::string &text, bool parenthesize) { return parenthesize ? "(" + text + ")" : text; }

// A leaf's text is one token when it has no space and no sign: "2^n", "N", "3", "5/7" (a fraction is a quotient, and
// "2^n" a power: wrapped as a power's base).
std::string leaf(const std::string &text, int level) {
  const bool token = !text.contains(' ') && !text.starts_with('-');
  const bool fraction = text.contains('/');
  return wrapped(text,
                 (!token && level > kSum) || (fraction && level > kProduct) || (text.contains('^') && level > kAtom));
}

} // namespace

// A node's own text: one node, a number's limbs more (as TextSize.cpp counts a literal), a leaf its own text's.
SaturatingCount ExactExprs::text_own(XId c) const {
  const Node &n = nodes_[c.value];
  if (n.op == XOp::number || n.op == XOp::root) { // a number in memory: its words
    return SaturatingCount(1 + ((n.number.numerator_bits() + n.number.denominator_bits()) / 64));
  }
  if (n.op == XOp::size) {
    return ctx_.text_size(PolyId(n.leaf)).tree;
  }
  if (n.op == XOp::scalar) {
    return math::text_size(formulas_, ExprId(n.leaf)).tree;
  }
  return SaturatingCount(n.op == XOp::algebraic ? 1 + algebraic().words(n.leaf) : 1);
}

// A node's text: its own and the sum of its arguments'; with a `limit`, a count past it (the sum so far) once the sum
// passes it.
SaturatingCount ExactExprs::text_tree(XId c, std::map<std::uint32_t, SaturatingCount> &memo,
                                      std::uint64_t limit) const {
  using Frame = TraversalFrame<XId, SaturatingCount>;
  return Frame::run(c, [&](XId value) -> Frame {
    if (const auto found = memo.find(value.value); found != memo.end()) {
      co_return found->second;
    }
    SaturatingCount count = text_own(value);
    for (const XId arg : nodes_[value.value].args) {
      count = count + (co_await arg);
      if (count.exceeds(limit)) {
        co_return count;
      }
    }
    memo.emplace(value.value, count);
    co_return count;
  });
}

TextSize ExactExprs::text_size(XId c, std::uint64_t limit) const {
  std::map<std::uint32_t, SaturatingCount> memo;
  const SaturatingCount tree = text_tree(c, memo, limit);
  return {.tree = tree, .dag = memo.size()};
}

namespace {

std::string numberText(const Rational &r, int level) { return leaf(r.text(), level); }

} // namespace

std::string ExactExprs::text(XId c) const {
  if (const TextSize size = text_size(c); size.tree.exceeds(ctx_.budget().text_size)) {
    return unprinted(size, ctx_.budget());
  }
  return text_at(c, 0);
}

ExactExprs::SharedText ExactExprs::shared_text(std::span<const XId> roots) const {
  // the nodes the roots reach, each once, the nodes it reads before it, and how many nodes or roots read each
  std::map<std::uint32_t, std::uint64_t> reads;
  std::vector<std::uint32_t> order;
  std::set<std::uint32_t> seen;
  std::vector<std::pair<std::uint32_t, std::size_t>> stack; // a node, and the next of its arguments to visit
  for (const XId root : roots) {
    ++reads[root.value];
    if (!seen.insert(root.value).second) {
      continue;
    }
    stack.emplace_back(root.value, 0);
    while (!stack.empty()) {
      auto &[at, next] = stack.back();
      const Node &n = nodes_[at];
      if (next == n.args.size()) {
        order.push_back(at);
        stack.pop_back();
        continue;
      }
      const std::uint32_t child = n.args[next++].value;
      ++reads[child];
      if (seen.insert(child).second) {
        stack.emplace_back(child, 0);
      }
    }
  }
  // The shared text's size as TextSize counts it: each node once, a leaf at each read (a leaf has no name) and a name
  // at each read of a node read twice; a number's limbs count too, since a few angles of millions of bits each are a
  // few nodes but megabytes of text.
  const auto leaf = [&](std::uint32_t c) {
    const XOp op = nodes_[c].op;
    return op == XOp::number || op == XOp::pi || op == XOp::root || op == XOp::size || op == XOp::scalar ||
           op == XOp::found || op == XOp::algebraic;
  };
  SaturatingCount whole(0);
  for (const std::uint32_t c : order) {
    whole = whole + (leaf(c)         ? text_own(XId(c)) * reads[c]
                     : reads[c] >= 2 ? text_own(XId(c)) + reads[c]
                                     : text_own(XId(c)));
  }
  SharedText out{.definitions = {}, .roots = {}, .size = whole};
  if (whole.exceeds(ctx_.budget().text_size)) {
    // Each root's tree size from one memo shared by all (the graph once, not its reach for each of n roots: a
    // transform's n angles reach the same n·log₂ n nodes); the distinct nodes are the roots' together. The roots
    // printed as trees together stay within the text budget (a text has no sharing: n trees of the budget's size each
    // would be n times it), and the rest are unprinted.
    std::map<std::uint32_t, SaturatingCount> sizes;
    std::uint64_t printed = 0; // within the text budget
    for (const XId root : roots) {
      const TextSize size{.tree = text_tree(root, sizes, UINT64_MAX), .dag = order.size()};
      if (const std::optional<std::uint64_t> within =
              size.tree.atMost(ctx_.budget().text_size - std::min(printed, ctx_.budget().text_size))) {
        printed += *within;
        out.roots.push_back(text_at(root, 0));
      } else {
        out.roots.push_back(unprinted(size, ctx_.budget()));
      }
    }
    return out;
  }
  std::map<std::uint32_t, std::string> names;
  for (const std::uint32_t c : order) {
    if (!leaf(c) && reads[c] >= 2) {
      names.emplace(c, std::format("#{}", names.size() + 1));
      out.definitions.emplace_back(names.at(c), text_at(XId(c), 0, &names, true));
    }
  }
  for (const XId root : roots) {
    out.roots.push_back(text_at(root, 0, &names));
  }
  return out;
}

std::string ExactExprs::text_at(XId c, int level, const std::map<std::uint32_t, std::string> *names, bool own) const {
  struct Request {
    XId value;
    int level;
    bool own = false;
  };
  using Frame = TraversalFrame<Request, std::monostate>;
  std::string out;
  (void)Frame::run({.value = c, .level = level, .own = own}, [&](Request request) -> Frame {
    if (request.value == XId{}) {
      out += "unknown";
      co_return std::monostate{};
    }
    const Node &n = nodes_[request.value.value];
    if (names != nullptr && !request.own) {
      if (const auto found = names->find(request.value.value); found != names->end()) {
        out += found->second;
        co_return std::monostate{};
      }
    }
    int precedence = 0;
    std::string_view separator = ", ";
    switch (n.op) {
    case XOp::add:
      precedence = kSum;
      separator = " + ";
      break;
    case XOp::mul:
      precedence = kProduct;
      separator = " * ";
      break;
    case XOp::quotient:
      precedence = kProduct;
      separator = " / ";
      break;
    case XOp::pow:
      precedence = kPower;
      separator = "^";
      break;
    case XOp::max:
      out += "max(";
      break;
    case XOp::abs:
      out += "abs(";
      break;
    case XOp::sqrt:
      out += "sqrt(";
      break;
    case XOp::acos:
      out += "arccos(";
      break;
    case XOp::atan:
      out += "arctan(";
      break;
    case XOp::cos:
      out += "cos(";
      break;
    case XOp::sin:
      out += "sin(";
      break;
    case XOp::exp:
      out += "exp(";
      break;
    case XOp::log:
      out += "log(";
      break;
    case XOp::conj:
      out += "conj(";
      break;
    case XOp::arg:
      out += "arg(";
      break;
    case XOp::width:
      out += "w(";
      break;
    case XOp::tz:
      out += "tz(";
      break;
    case XOp::mod:
      out += "mod(";
      break;
    case XOp::popcount:
      out += "popcount(";
      break;
    case XOp::tcount:
      out += "tcount(";
      break;
    case XOp::rcount:
      out += "rcount(";
      break;
    case XOp::positive:
      out += "positive(";
      break;
    case XOp::call: {
      const auto &function = functions_[n.leaf];
      if (function.argument_text == nullptr) {
        out += function.name;
        out += '(';
        break;
      }
      // The function writes its own argument list from each argument's text: each is written at the end of `out`,
      // taken off, and handed over.
      std::vector<std::string> arguments;
      arguments.reserve(n.args.size());
      for (const XId argument : n.args) {
        const std::size_t start = out.size();
        co_await Request{.value = argument, .level = 0};
        arguments.push_back(out.substr(start));
        out.resize(start);
      }
      out += std::format("{}({})", function.name, function.argument_text(arguments));
      co_return std::monostate{};
    }
    case XOp::number:
      out += numberText(n.number, request.level);
      co_return std::monostate{};
    case XOp::size:
      out += leaf(ctx_.text(PolyId(n.leaf)), request.level);
      co_return std::monostate{};
    case XOp::scalar:
      out += leaf(math::text(formulas_, ExprId(n.leaf)), request.level);
      co_return std::monostate{};
    case XOp::found:
      out += std::format("max|u_{}|", n.leaf);
      co_return std::monostate{};
    case XOp::pi:
      out += "pi";
      co_return std::monostate{};
    case XOp::root:
      out += n.number == *Rational::fraction(Integer(1), Integer(4))
                 ? "I"
                 : std::format("exp(2 * pi * I * {})", leaf(n.number.text(), kProduct));
      co_return std::monostate{};
    case XOp::algebraic:
      out += algebraic().text(n.leaf);
      co_return std::monostate{};
    }
    const bool wrap = precedence != 0 && request.level > precedence;
    if (wrap) {
      out += '(';
    }
    for (std::size_t i = 0; i < n.args.size(); ++i) {
      const XId arg = n.args[i];
      const Node &term = nodes_[arg.value];
      if (n.op == XOp::add && i > 0 && term.op == XOp::mul && nodes_[term.args[0].value].op == XOp::number &&
          nodes_[term.args[0].value].number.sign() < 0) {
        out += " - ";
        const Rational magnitude = -nodes_[term.args[0].value].number;
        if (magnitude != Rational(1)) {
          out += numberText(magnitude, kProduct);
          out += " * ";
        }
        for (std::size_t f = 1; f < term.args.size(); ++f) {
          if (f != 1) {
            out += " * ";
          }
          co_await Request{.value = term.args[f], .level = kProduct};
        }
        continue;
      }
      if (i != 0) {
        out += separator;
      }
      int inner = precedence;
      if (n.op == XOp::pow) {
        inner = i == 0 ? kPowerBase : kAtom;
      } else if ((n.op == XOp::mul && term.op == XOp::quotient) || (n.op == XOp::quotient && i > 0)) {
        inner = kPower;
      }
      co_await Request{.value = arg, .level = inner};
    }
    if (wrap || precedence == 0) {
      out += ')';
    }
    co_return std::monostate{};
  });
  return out;
}

} // namespace marble::math
