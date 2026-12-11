#include "Selection.h"

#include <algorithm>
#include <iterator>

#include "Construct/SelectedMonomialConstructions.h"
#include "marble/Support/Check.h"

namespace marble::select {
namespace {

template <class... Headers>
mlir::FailureOr<std::vector<construct::Leaf>> monomialCandidates(marble::declaration::ConstructionList<Headers...>,
                                                                 construct::MatchContext &match, normalize::TermId id,
                                                                 const normalize::Term &term, const normalize::Env &env,
                                                                 const std::vector<construct::Monomial> &monomials) {
  std::vector<construct::Leaf> candidates;
  const auto append = [&]<class Header> {
    using Input = typename Header::FromSelection;
    const Input input = [&] {
      if constexpr (requires { Input{.monomials = monomials, .term = id}; })
        return Input{.monomials = monomials, .term = id};
      else
        return Input{.monomials = monomials};
    }();
    auto offered = construct::declaration::selectedLeaves<Header>(match, term, env, input);
    if (mlir::failed(offered))
      return false;
    std::ranges::move(*offered, std::back_inserter(candidates));
    return true;
  };
  if (!(append.template operator()<Headers>() && ...))
    return mlir::failure();
  return candidates;
}

} // namespace

mlir::LogicalResult Selector::anchoredFamily(saturate::ClassId c, const saturate::ENode &e, Frontier &out) {
  const auto &env = seeded_.graph->env(c);
  if (!env.empty()) {
    return mlir::success(); // a family inside a family is read with the outer one
  }
  MARBLE_CHECK(monomials, construct::readMonomials(match_, e.term, env));
  if (!monomials->has_value() || (**monomials).empty())
    return mlir::success();
  const auto &term = seeded_.terms->at(e.term);
  if (term.type.getRows() != term.type.getCols())
    return mlir::success();

  MARBLE_CHECK(leaves,
               monomialCandidates(construct::SelectedMonomialConstructions{}, match_, e.term, term, env, **monomials));
  for (construct::Leaf &candidate : *leaves) {
    MARBLE_CHECK_OK(offer(c, out, leaf(combine_, c, e.term, term.type, std::move(candidate))));
  }
  MARBLE_CHECK(words,
               monomialCandidates(construct::SelectedWordsConstructions{}, match_, e.term, term, env, **monomials));
  for (construct::Leaf &candidate : *words) {
    MARBLE_CHECK_OK(offer(c, out, leaf(combine_, c, e.term, term.type, std::move(candidate))));
  }
  MARBLE_CHECK(windows,
               monomialCandidates(construct::SelectedWindowConstructions{}, match_, e.term, term, env, **monomials));
  for (construct::Leaf &candidate : *windows) {
    MARBLE_CHECK_OK(offer(c, out, leaf(combine_, c, e.term, term.type, std::move(candidate))));
  }
  return mlir::success();
}

} // namespace marble::select
