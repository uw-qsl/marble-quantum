// A text's size, counted on its value's graph before anything is printed, and the marker printed in its place past the
// text budget (Budget.h). A formula's or a polynomial's text has no sharing, so its size is its tree's, which a graph
// of n nodes can make 2^n; counting on the graph decides without building the text. A name or a number counts one
// more node for each whole word it holds, as `held` counts a number's limbs, so the budget bounds the bytes printed
// too, not only the nodes.

#include <cstdint>
#include <format>
#include <string>
#include <string_view>

#include <variant>

#include <ankerl/unordered_dense.h>

#include "Cost.h"
#include "FormulaArena.h"
#include "Lexer.h"
#include "Store.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {
namespace {

// The nodes a name or a number holds past its node: a name's whole 8-byte words, and the whole 64-bit words of its
// numerator's and its denominator's bits.
std::uint64_t payload(std::string_view name) { return name.size() / 8; }
std::uint64_t payload(const Rational &c) { return (c.numerator_bits() / 64) + (c.denominator_bits() / 64); }

// A polynomial's text in the units the polynomial reader charges against `nodes`, which are terms: each term where it
// prints, and inside its factors the terms of their symbols' arguments (a parameter or a variable belongs to its
// term), each with its payload of a coefficient's limbs and a name's words. Each poly and symbol is counted once. The
// distinct nodes are the distinct polys' terms only, as the reader counts them, so a polynomial within `nodes`, such
// as (x + y + z + 1)^70, is never replaced by the marker.
class TextSizes {
public:
  explicit TextSizes(const Context &ctx) : ctx_(ctx) {}

  using Request = std::variant<PolyId, SymbolId>;
  using Frame = TraversalFrame<Request, SaturatingCount>;

  SaturatingCount count(Request root) {
    return Frame::run(root, [this](Request child) {
      if (const auto *poly = std::get_if<PolyId>(&child)) {
        return countPoly(*poly);
      }
      return countSymbol(std::get<SymbolId>(child));
    });
  }

  [[nodiscard]] TextSize of(SaturatingCount tree) const { return {.tree = tree, .dag = distinct_}; }

private:
  Frame countPoly(PolyId q) {
    if (const auto found = polys_.find(q.value()); found != polys_.end()) {
      co_return found->second;
    }
    SaturatingCount out(0);
    distinct_ += ctx_.terms(q).size(); // terms in memory
    for (const Term &term : ctx_.terms(q)) {
      out = out + (1 + payload(term.coefficient));
      for (const Factor &factor : ctx_.factors(term.monomial)) {
        out = out + (co_await factor.symbol);
      }
    }
    polys_.emplace(q.value(), out);
    co_return out;
  }

  Frame countSymbol(SymbolId s) {
    if (const auto found = symbols_.find(s.value()); found != symbols_.end()) {
      co_return found->second;
    }
    SaturatingCount out(payload(ctx_.data(s).name));
    for (const PolyId arg : ctx_.data(s).args) {
      out = out + (co_await arg);
    }
    symbols_.emplace(s.value(), out);
    co_return out;
  }

  const Context &ctx_;
  std::uint64_t distinct_ = 0;
  ankerl::unordered_dense::map<std::uint32_t, SaturatingCount> polys_;
  ankerl::unordered_dense::map<std::uint32_t, SaturatingCount> symbols_;
};

} // namespace

std::string unprinted(const TextSize &size, const Budget &budget) {
  return std::format("{}a tree of {} nodes on {} distinct ones, past the text budget of {}>", detail::kUnprinted,
                     size.tree.decimal()
                         .transform([](const std::string &n) { return "at least " + n; })
                         .value_or("more than can be counted"),
                     size.dag, budget.text_size);
}

TextSize Context::text_size(PolyId p) const {
  TextSizes sizes(*this);
  return sizes.of(sizes.count(p));
}

TextSize Context::text_size(SymbolId s) const {
  TextSizes sizes(*this);
  return sizes.of(sizes.count(s));
}

// A formula's text in the units the formula reader charges against `nodes`: each node counted once, as one node plus
// its arguments' and its shape's. A negative literal counts two, since it prints as -n, a negation the arena folds
// into n but the reader counts; otherwise -1 + -2 + -3 + -4 would count fewer nodes than reading it back takes. Each
// node adds its payload, a name's words and a number's limbs.
TextSize text_size(const Formulas &formulas, ExprId e) {
  ankerl::unordered_dense::map<std::uint32_t, SaturatingCount> trees;
  using Frame = TraversalFrame<ExprId, SaturatingCount>;
  const auto tree = Frame::run(e, [&](ExprId x) -> Frame {
    if (const auto found = trees.find(x.value()); found != trees.end()) {
      co_return found->second;
    }
    const Formula &f = node(formulas, x); // safe to hold: the arena never moves what it holds
    const bool literal = f.op == FormulaOp::integer || f.op == FormulaOp::rational;
    SaturatingCount out((literal && f.number.sign() < 0 ? 2 : 1) + payload(f.name) +
                        (literal ? payload(f.number) : 0)); // a node's own words, in memory
    for (const ExprId arg : f.args) {
      out = out + (co_await arg);
    }
    for (const ExprId extent : f.shape) {
      out = out + (co_await extent);
    }
    trees.emplace(x.value(), out);
    co_return out;
  });
  return TextSize{.tree = tree, .dag = trees.size()};
}

} // namespace marble::math
