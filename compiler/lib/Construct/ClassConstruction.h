#pragma once

// Runs a construction read at an e-graph class (PartsWords.h) on the values a selection loop matched there
// (ClassMatch.h): selection's loop is its matcher, in its own order and with its own members; this reads the header.

#include <string_view>
#include <vector>

#include "Construct/ClassMatch.h"
#include "marble/Support/Check.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::construct::declaration {

// One answer of a construction read at a class: its subnormalization and its circuit term, whose found values live as
// long as the match that hands them over.
struct ClassAnswer {
  math::XId subnormalization;
  marble::declaration::Circuit circuit;
};

// Header at the class of type `type`: its pattern bound to `summands` (per summand, its placeholders' values in the
// order they first stand in lhs()), when(), then for each prepared answer subnormalization() and circuit(), handed to
// `use` within the match. A decline of when() calls nothing; failure() follows a diagnostic.
template <class Header>
mlir::LogicalResult readAtClass(MatchContext &context, MatrixType type, ClassParts &parts,
                                const std::vector<std::vector<ClassValue>> &summands,
                                llvm::function_ref<mlir::LogicalResult(ClassMatch &, const ClassAnswer &)> use) {
  namespace typed = marble::declaration;
  using typed::detail::Access;
  using typed::detail::Operation;
  typed::detail::Arena terms;
  const typed::detail::DeclarationBuild building(terms);
  const normalize::Term sum{.kind = normalize::Kind::add, .type = type}; // the class's matrix, a sum
  const normalize::Env environment;
  RegisterMatch exact(context, sum, environment, terms);
  ClassMatch match(exact, parts);
  const llvm::SaveAndRestore active(ClassMatch::active, &match);
  const std::string_view name(Header::printedName.data(), Header::printedName.size());
  const auto checked = [&]() -> mlir::LogicalResult {
    if (const auto &issue = terms.issue())
      return context.reportInternalError(name, issue->message, issue->source);
    return exact.failed() ? mlir::failure() : mlir::success();
  };
  const Header header{};
  const typed::Pattern pattern = header.lhs();
  MARBLE_CHECK_OK(checked());
  const auto *root = terms.find(Access::id(pattern));
  if (root != nullptr && root->operation == Operation::pattern && terms.operands(*root).size() == 1)
    root = terms.find(terms.operands(*root).front()); // a Pattern wraps the matrix it states
  if (root == nullptr || root->operation != Operation::everySummand || terms.operands(*root).size() != 1)
    return context.reportInternalError(name,
                                       "lhs() of a construction read at a class is sum_whose_every_summand_is(p)");
  if (!match.bind(Access::value<typed::Matrix>(terms.operands(*root).front()), summands))
    return context.reportInternalError(
        name, "the class's summands must bind lhs()'s placeholders: as many, of the same sorts, in the same order");
  const typed::Accepted<typename Header::Prepared> answer = header.when();
  MARBLE_CHECK_OK(checked());
  const auto *condition = terms.find(Access::id(typed::detail::AcceptedAccess::condition(answer)));
  if (condition == nullptr || condition->operation != Operation::truth)
    return context.reportInternalError(name, "when() of a construction read at a class accepts or declines outright");
  if (condition->literal.magnitude == 0)
    return mlir::success();
  for (const auto &prepared : typed::detail::AcceptedAccess::values(answer)) {
    const typed::Formula alpha = header.subnormalization(prepared);
    MARBLE_CHECK_OK(checked());
    const std::optional<math::XId> value = match.number(alpha);
    if (!value)
      return context.reportInternalError(name, "subnormalization() must be an exact number of the class's parts");
    const typed::Circuit circuit = header.circuit(prepared);
    MARBLE_CHECK_OK(checked());
    MARBLE_CHECK_OK(use(match, ClassAnswer{.subnormalization = *value, .circuit = circuit}));
  }
  return mlir::success();
}

} // namespace marble::construct::declaration
