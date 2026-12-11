// The weight of an anchored family, read (AnchoredWeight.h): real by its form, and a function of the family's indices.

#include <algorithm>
#include <map>
#include <ranges>

#include "Construct/AnchoredWeight.h"

#include "marble/math/Rewrite.h"
#include "marble/math/Sorting.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {

using math::ExprId;
using math::FormulaOp;

namespace {

// Whether a scalar formula is real by its form: an index formula (an integer) at any node; else literals, sums,
// products, differences and quotients of real parts, brackets, and a Value table of real literals read at an index.
// Each node once (a hash-consed formula shares its subtrees: repeated squaring is 2^depth as a tree).
class Realness {
public:
  explicit Realness(const MatchContext &cx) : cx_(cx), fs_(cx.queries.formulas()) {}

  bool real(ExprId root) {
    if (const auto found = memo_.find(root.value()); found != memo_.end()) {
      return found->second; // read before: no walk
    }
    using Frame = TraversalFrame<ExprId, bool>; // formulas nested at any depth, each node once
    return Frame::run(root, [&](ExprId e) -> Frame {
      if (const auto found = memo_.find(e.value()); found != memo_.end()) {
        co_return found->second;
      }
      bool out = false;
      if (const std::optional<bool> own = byOwnForm(e)) {
        out = *own;
      } else { // a sum, difference, negation, product or quotient: real where every argument is
        out = true;
        for (const ExprId a : math::node(fs_, e).args) {
          if (!co_await a) {
            out = false;
            break;
          }
        }
      }
      memo_.emplace(e.value(), out);
      co_return out;
    });
  }

private:
  // Whether e is real by its own node, or none where that is its arguments' question.
  std::optional<bool> byOwnForm(ExprId e) {
    if (math::sort(fs_, e) == math::Sort::index) {
      return true;
    }
    const math::Formula &f = math::node(fs_, e);
    const auto is = [&](std::initializer_list<FormulaOp> ops) { return std::ranges::find(ops, f.op) != ops.end(); };
    if (is({FormulaOp::rational, FormulaOp::eq, FormulaOp::lt, FormulaOp::le, FormulaOp::ne, FormulaOp::gt,
            FormulaOp::ge, FormulaOp::logical_not, FormulaOp::logical_and, FormulaOp::logical_or})) {
      return true; // a literal, a bracket
    }
    if (is({FormulaOp::add, FormulaOp::sub, FormulaOp::neg, FormulaOp::mul, FormulaOp::quotient})) {
      return std::nullopt;
    }
    if (f.op == FormulaOp::scalar_lookup) {
      const auto table = cx_.fixed.tables.find(f.name);
      return table != cx_.fixed.tables.end() && std::ranges::all_of(table->second.entries, [&](ExprId entry) {
               const FormulaOp op = math::node(fs_, entry).op;
               return op == FormulaOp::integer || op == FormulaOp::rational;
             });
    }
    return false;
  }

  const MatchContext &cx_;
  const math::Formulas &fs_;
  std::map<std::uint32_t, bool> memo_;
};

} // namespace

std::optional<Weight> weightOf(const MatchContext &cx, const Scope &scope, ExprId f) {
  const math::Formulas &fs = cx.queries.formulas();
  if (!Realness(cx).real(f)) {
    return std::nullopt;
  }
  Weight out{.formula = f, .vars = {}};
  for (const std::string &name : math::free_variables(fs, f)) {
    const auto slot = std::ranges::find_if(std::ranges::views::reverse(scope.slots),
                                           [&](const IndexSlot &s) { return s.name == name; });
    if (slot == scope.slots.rend()) {
      return std::nullopt; // a variable that is no index of a sum around it
    }
    out.vars.emplace_back(name, slot->id);
  }
  marble::sort(out.vars);
  // the factors [a < b] of two indices, as written or as normalized ([a − b < 0]): where the weight is not 0, a is
  // below b
  const math::Formula &top = math::node(fs, f);
  const auto slotOf = [&](ExprId e) { return scope.find(math::node(fs, e)); };
  const auto isZero = [&](ExprId e) {
    const math::Formula &z = math::node(fs, e);
    return z.op == FormulaOp::integer && z.number.is_zero();
  };
  for (const ExprId factor : top.op == FormulaOp::mul ? top.args : std::vector<ExprId>{f}) {
    const math::Formula &g = math::node(fs, factor);
    if (g.op != FormulaOp::lt || g.args.size() != 2) {
      continue;
    }
    const IndexSlot *left = nullptr;
    const IndexSlot *right = nullptr;
    const math::Formula &a = math::node(fs, g.args[0]);
    const math::Formula &b = math::node(fs, g.args[1]);
    if (a.op == FormulaOp::sub && a.args.size() == 2 && isZero(g.args[1])) { // [x − y < 0]
      left = slotOf(a.args[0]);
      right = slotOf(a.args[1]);
    } else if (b.op == FormulaOp::sub && b.args.size() == 2 && isZero(g.args[0])) { // [0 < x − y]
      left = slotOf(b.args[1]);
      right = slotOf(b.args[0]);
    } else {
      left = slotOf(g.args[0]);
      right = slotOf(g.args[1]);
    }
    if (left != nullptr && right != nullptr) {
      out.below.emplace_back(left->id, right->id);
    }
  }
  return out;
}

bool weigh(MatchContext &cx, Monomial &m, const Weight &by) {
  if (!m.weight) {
    m.weight = by;
    return true;
  }
  for (const auto &[name, slot] : by.vars) {
    const auto same = std::ranges::find_if(m.weight->vars, [&](const auto &v) { return v.first == name; });
    if (same != m.weight->vars.end() && same->second != slot) {
      return false; // one name read at two indices
    }
    if (same == m.weight->vars.end()) {
      m.weight->vars.emplace_back(name, slot);
    }
  }
  marble::sort(m.weight->vars);
  m.weight->below.insert(m.weight->below.end(), by.below.begin(), by.below.end());
  const std::optional<ExprId> product = cx.build.product({m.weight->formula, by.formula});
  if (!product) {
    return false;
  }
  m.weight->formula = *product;
  return true;
}

} // namespace marble::construct
