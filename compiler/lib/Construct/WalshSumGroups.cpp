// The readings of a weight as groups: its monomials as written with like terms added, and their expansion into Walsh
// terms. Both are offered for selection to choose between; a reading equal to an earlier one is dropped.

#include "marble/Support/Check.h"
#include <algorithm>

#include "Construct/DiagonalEntry.h"
#include "Construct/WalshSumGroups.h"

namespace marble::construct {
namespace {

// The groups of monomials, nullopt where a group is not decided to be in the register; terms of coefficient 0 left out.
mlir::FailureOr<std::optional<std::vector<SignProduct>>> groupsOf(WalshChecker &checker,
                                                                  const std::vector<Mono> &monos) {
  using Out = std::optional<std::vector<SignProduct>>;
  std::vector<SignProduct> groups;
  for (const Mono &m : monos) {
    if (checker.context().exact.is_zero(m.coef) == math::Truth::yes) {
      continue;
    }
    MARBLE_CHECK(group, checker.group(m));
    if (!group->has_value()) {
      return Out();
    }
    groups.push_back(*std::move(*group));
  }
  const bool windows = std::ranges::any_of(groups, [](const SignProduct &g) { return !g.forms.empty(); });
  return windows ? Out(std::move(groups)) : Out(); // no window: a constant, built by the constant class
}

} // namespace

mlir::FailureOr<std::vector<std::vector<SignProduct>>> readWalsh(MatchContext &cx, const normalize::Term &comp,
                                                                 const normalize::Env &env, math::ExprId g) {
  using Readings = std::vector<std::vector<SignProduct>>;
  math::ExactExprs &x = cx.exact;
  std::optional<std::vector<math::Axis>> axes = cx.queries.reads(comp, env, g);
  std::optional<std::vector<math::PolyId>> extents = cx.queries.extents(comp.type.getRows());
  if (!axes || !extents) {
    return mlir::failure();
  }
  if (axes->size() != 1 || !axes->front().path.empty() || extents->size() != 1) {
    return Readings();
  }
  Read poly = readPoly(cx, comp, env, g, axes->front().name);
  MARBLE_CHECK_OK(poly);
  if (!poly->has_value()) {
    return Readings();
  }
  const math::Context &ctx = cx.queries.context();
  // a monomial that does not move with k has the extent as a factor
  std::vector<Mono> monos;
  for (Mono m : **poly) {
    const bool moves = std::ranges::any_of(
        m.forms, [&](const ReadForm &f) { return ctx.constant_value(f.step) != math::Rational(0); });
    if (m.extent && !moves) {
      m.coef = x.mul(m.coef, x.size(*m.extent));
      m.extent.reset();
    }
    monos.push_back(std::move(m));
  }
  WalshChecker checker(cx, comp, env, extents->front());
  MARBLE_CHECK(expansion, expandWalsh(checker, monos));
  Readings out;
  for (const std::vector<Mono> &reading : {*expansion, likeTerms(x, monos)}) {
    MARBLE_CHECK(groups, groupsOf(checker, reading));
    if (groups->has_value() && std::ranges::none_of(out, [&](const auto &o) { return o == **groups; })) {
      out.push_back(*std::move(*groups));
    }
  }
  return out;
}

} // namespace marble::construct

namespace marble::declaration {

mlir::FailureOr<std::vector<std::vector<SignProduct>>> DiagonalEntry::sign_product_groupings(math::ExprId value) const {
  return construct::readWalsh(match_, entry_, environment_, value);
}

} // namespace marble::declaration
