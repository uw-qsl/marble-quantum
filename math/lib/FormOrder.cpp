// The order of two forms by how each is written: two formulas (Formula.h's order_by_forms) and two exact values
// (ExactExprs::order_by_forms). A form is made once and has one number (its table is hash-consed), so two arguments
// with one number are one form and are passed over unread. The order goes down the two forms together and descends
// only where the numbers of two arguments differ: those are two forms, so the first such place decides. That is one
// path down the two forms, however often they share what lies under it.

#include <algorithm>
#include <compare>
#include <cstdint>
#include <expected>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

#include "Cost.h"
#include "ExactAlgebraic.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"
#include "marble/math/TraversalStack.h"

namespace marble::math {
namespace {

std::uint32_t number_of(XId form) { return form.value; }
std::uint32_t number_of(ExprId form) { return form.value(); }

// Two nodes read side by side, a lookup each (Cost.h: kCompareOps, about 7 ns); each argument of theirs read after is
// two numbers compared (kFactorCompareOps). About 15 ns a pair on a path, measured.
constexpr std::uint64_t kNodePairOps = 2 * detail::kCompareOps;

// The order's work, charged as it is read. A refusal stays on the meter: the next charge that is read returns it.
// Once the meter in force has refused, nothing more is charged: a charge would only build the refusal again, at the
// cost of its message, and the order is finished all the same (one path), since a caller that sorts by it needs one
// order throughout.
void charge_order(const Context &ctx, SaturatingCount ops) {
  if (ctx.meter_refused()) {
    return;
  }
  const std::expected<void, Error> charged = ctx.spend_ops(ops, "ordering two forms");
  static_cast<void>(charged);
}

// Two forms of one hash-consed table, ordered as their trees written out node before arguments are, without writing
// them: `orderOfHeads` orders two nodes by all they hold but their arguments, and calls them equal only where they
// have as many; `argumentCount` gives how many arguments a node has and `argumentOf` one of them. Forms nest as deeply
// as values do, so the path is kept on an explicit stack.
template <class Form, class OrderOfHeads, class ArgumentCount, class ArgumentOf>
std::strong_ordering order_along_one_path(const Context &ctx, Form a, Form b, const OrderOfHeads &orderOfHeads,
                                          const ArgumentCount &argumentCount, const ArgumentOf &argumentOf) {
  if (a == b) {
    return std::strong_ordering::equal;
  }
  if (const std::strong_ordering order = orderOfHeads(a, b); order != 0) {
    return order;
  }
  // Two nodes with equal heads under different numbers, and how many of their arguments are read.
  struct Pair {
    Form left;
    Form right;
    std::size_t argumentsRead = 0;
  };
  TraversalStack<Pair> path;
  path.push(Pair{.left = a, .right = b});
  // The pairs of different numbers found to be one form. A compilation's own forms have one number each, so it has
  // none. A development check's forms are kept apart (ApartTable.h): a check's copy of a form the compilation made too
  // has a second number, and is one form with it where its arguments are the same forms in the same order (a sum, a
  // product or a maximum that holds a check's copy keeps its arguments in another order, and is then another form).
  // Such a pair is read once, and the order goes on at the arguments after it.
  std::set<std::pair<std::uint32_t, std::uint32_t>> pairsOfOneForm;
  const auto oneForm = [&](Form left, Form right) {
    return left == right || pairsOfOneForm.contains({number_of(left), number_of(right)});
  };
  while (!path.empty()) {
    Pair &at = path.top();
    const std::size_t arguments = argumentCount(at.left);
    const std::size_t readBefore = at.argumentsRead;
    std::optional<std::pair<Form, Form>> twoForms; // the next arguments that are not one form
    while (at.argumentsRead < arguments && !twoForms) {
      const Form left = argumentOf(at.left, at.argumentsRead);
      const Form right = argumentOf(at.right, at.argumentsRead);
      ++at.argumentsRead;
      if (!oneForm(left, right)) {
        twoForms.emplace(left, right);
      }
    }
    charge_order(ctx, SaturatingCount(at.argumentsRead - readBefore) * detail::kFactorCompareOps);
    if (!twoForms) {
      pairsOfOneForm.emplace(number_of(at.left), number_of(at.right));
      path.pop();
      continue;
    }
    if (const std::strong_ordering order = orderOfHeads(twoForms->first, twoForms->second); order != 0) {
      return order;
    }
    path.push(Pair{.left = twoForms->first, .right = twoForms->second});
  }
  return std::strong_ordering::equal;
}

} // namespace

std::strong_ordering order_by_forms(const Context &ctx, const Formulas &formulas, ExprId a, ExprId b) {
  // A formula's arguments and then its shape's extents are the formulas under it.
  const auto orderOfHeads = [&](ExprId left, ExprId right) {
    const Formula &leftNode = node(formulas, left);
    const Formula &rightNode = node(formulas, right);
    const std::size_t lettersAndComponents =
        std::min(leftNode.name.size(), rightNode.name.size()) + std::min(leftNode.path.size(), rightNode.path.size());
    charge_order(ctx, SaturatingCount(kNodePairOps) +
                          (SaturatingCount(lettersAndComponents) * detail::kFactorCompareOps) +
                          detail::compare_ops(leftNode.number, rightNode.number));
    const std::size_t leftArguments = leftNode.args.size();
    const std::size_t rightArguments = rightNode.args.size();
    const std::size_t leftExtents = leftNode.shape.size();
    const std::size_t rightExtents = rightNode.shape.size();
    return std::tie(leftNode.op, leftNode.name, leftNode.bound, leftNode.path, leftNode.number, leftArguments,
                    leftExtents) <=> std::tie(rightNode.op, rightNode.name, rightNode.bound, rightNode.path,
                                              rightNode.number, rightArguments, rightExtents);
  };
  return order_along_one_path(
      ctx, a, b, orderOfHeads,
      [&](ExprId formula) {
        const Formula &at = node(formulas, formula);
        return at.args.size() + at.shape.size();
      },
      [&](ExprId formula, std::size_t place) {
        const Formula &at = node(formulas, formula);
        return place < at.args.size() ? at.args[place] : at.shape[place - at.args.size()];
      });
}

std::strong_ordering ExactExprs::order_by_forms(XId a, XId b) const {
  if (a == b) {
    return std::strong_ordering::equal;
  }
  if (a == XId{} || b == XId{}) { // the unavailable value has no form: before every value
    return a == XId{} ? std::strong_ordering::less : std::strong_ordering::greater;
  }
  // What two nodes of one operation hold in `leaf`: each kind of leaf by the order of what it names, never by its
  // place in a table, which is the order the leaves were made in.
  const auto leafOrder = [&](XOp op, std::uint32_t left, std::uint32_t right) -> std::strong_ordering {
    if (left == right) {
      return std::strong_ordering::equal;
    }
    if (op == XOp::size) {
      const PolyId leftSize(left);
      const PolyId rightSize(right);
      charge_order(ctx_, SaturatingCount(1 + std::min(ctx_.terms(leftSize).size(), ctx_.terms(rightSize).size())) *
                             detail::kCompareOps);
      return ctx_.compare(leftSize, rightSize);
    }
    if (op == XOp::scalar) {
      return math::order_by_forms(ctx_, formulas_, ExprId(left), ExprId(right));
    }
    if (op == XOp::algebraic) {
      charge_order(ctx_, SaturatingCount(algebraic().words(left) + algebraic().words(right)) * detail::kBuiltLimbOps);
      return algebraic().order_by_forms(left, right);
    }
    if (op == XOp::call) {
      return functions_[left].name <=> functions_[right].name;
    }
    return left <=> right; // a found bound's number; a shared sum after one that is not
  };
  const auto orderOfHeads = [&](XId left, XId right) {
    const Node &leftNode = nodes_[left.value];
    const Node &rightNode = nodes_[right.value];
    charge_order(ctx_, SaturatingCount(kNodePairOps) + detail::compare_ops(leftNode.number, rightNode.number));
    if (const std::strong_ordering order = leftNode.op <=> rightNode.op; order != 0) {
      return order;
    }
    if (const std::strong_ordering order = leftNode.number <=> rightNode.number; order != 0) {
      return order;
    }
    if (const std::strong_ordering order = leafOrder(leftNode.op, leftNode.leaf, rightNode.leaf); order != 0) {
      return order;
    }
    return leftNode.args.size() <=> rightNode.args.size();
  };
  return order_along_one_path(
      ctx_, a, b, orderOfHeads, [&](XId value) { return nodes_[value.value].args.size(); },
      [&](XId value, std::size_t place) { return nodes_[value.value].args[place]; });
}

} // namespace marble::math
