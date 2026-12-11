#pragma once

// A construction selection composes as a node around parts it chose (a header that derives from OfferedBySelection
// and names its parts with part_chosen_by_selection): when() on selection's piece, then the header's subnormalization
// and its circuit.

#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "Construct/ConstructionAdapter.h"
#include "marble/Support/Check.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::construct::declaration {

// What a selected header answered for one piece, valid within the reading that hands it over.
template <class Header> struct SelectedAnswer {
  RegisterMatch &reading;
  const Header &header;
  const typename Header::Prepared &prepared;
  std::string_view name;
  // A diagnostic for an issue the header's words reported since the last check.
  llvm::function_ref<mlir::LogicalResult()> checked;
};

// Header's when() on `input`, with the parts' subnormalizations by index (`parts`; none: not chosen yet), handed to
// `use` within the reading. `declined` is called instead where when() declines; failure() follows a diagnostic.
template <class Header>
mlir::LogicalResult readSelected(MatchContext &match, const normalize::Term &term, const normalize::Env &env,
                                 const typename Header::FromSelection &input,
                                 std::vector<std::optional<math::XId>> parts,
                                 llvm::function_ref<mlir::LogicalResult(const SelectedAnswer<Header> &)> use,
                                 llvm::function_ref<mlir::LogicalResult()> declined) {
  namespace typed = marble::declaration;
  const std::string_view name(Header::printedName.data(), Header::printedName.size());
  typed::detail::Arena terms;
  const typed::detail::DeclarationBuild building(terms);
  RegisterMatch reading(match, term, env, terms);
  reading.nodeParts = std::move(parts);
  const llvm::SaveAndRestore active(RegisterMatch::active, &reading);
  const auto checked = [&]() -> mlir::LogicalResult {
    if (const auto &issue = terms.issue())
      return match.reportInternalError(name, issue->message, issue->source);
    return reading.failed() ? mlir::failure() : mlir::success();
  };
  const Header header;
  const auto answer = header.when(typed::detail::EntryRegistersAccess::view(reading), input);
  MARBLE_CHECK_OK(checked());
  const auto *condition = terms.find(typed::detail::Access::id(typed::detail::AcceptedAccess::condition(answer)));
  if (condition == nullptr || condition->operation != typed::detail::Operation::truth)
    return match.reportInternalError(name, "when() of a construction selection composes accepts or declines outright");
  const auto &prepared = typed::detail::AcceptedAccess::values(answer);
  if (condition->literal.magnitude == 0 || prepared.empty())
    return declined();
  if (prepared.size() != 1)
    return match.reportInternalError(name, "when() of a construction selection composes prepares one answer");
  return use(SelectedAnswer<Header>{
      .reading = reading, .header = header, .prepared = prepared.front(), .name = name, .checked = checked});
}

// The header's subnormalization as an exact value.
template <class Header> mlir::FailureOr<math::XId> subnormalizationOf(const SelectedAnswer<Header> &answer) {
  namespace typed = marble::declaration;
  const auto alpha = answer.reading.exact_value(
      typed::detail::RegisterTermAccess::formula(answer.header.subnormalization(answer.prepared)));
  MARBLE_CHECK_OK(answer.checked());
  if (!alpha)
    return answer.reading.context.reportInternalError(answer.name, "subnormalization() must have an exact value");
  return *alpha;
}

// A node whose header writes its circuit in the circuit vocabulary: the circuit as the node's one step list.
struct SelectedNode {
  std::shared_ptr<const steps::StepList> steps;
  math::XId subnormalization;
};

// None where when() declines the piece.
template <class Header>
mlir::FailureOr<std::optional<SelectedNode>>
selectedNode(MatchContext &match, const normalize::Term &term, const normalize::Env &env,
             const typename Header::FromSelection &input, std::vector<std::optional<math::XId>> parts) {
  namespace typed = marble::declaration;
  std::optional<SelectedNode> node;
  MARBLE_CHECK_OK(readSelected<Header>(
      match, term, env, input, std::move(parts),
      [&](const SelectedAnswer<Header> &answer) -> mlir::LogicalResult {
        MARBLE_CHECK(alpha, subnormalizationOf(answer));
        const auto circuit = typed::detail::RegisterTermAccess::circuit(answer.header.circuit(answer.prepared));
        MARBLE_CHECK_OK(answer.checked());
        MARBLE_CHECK(steps, readNodeSteps(answer.reading, circuit, answer.name));
        node = SelectedNode{.steps = *std::move(steps), .subnormalization = *alpha};
        return mlir::success();
      },
      [] { return mlir::success(); }));
  return node;
}

} // namespace marble::construct::declaration
