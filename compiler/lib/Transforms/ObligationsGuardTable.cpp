// The shared paths and the report's guards table. The walk builds each site's path condition by putting
// guards inside the path the site is in; interned, those paths form one tree whose nodes are the program's distinct
// paths, each held once however many sites share it. The report lists each guard once, with the index of the guard it
// sits within, and an obligation names its innermost guard: the table is that tree less the conditions no one wrote,
// read node by node once over the analysis, so it grows with the guards written and never with how deep they nest
// (k nested guarded scales, one site each: k guards, not k(k + 1) / 2). Making a node counts one guard put into a path
// (path-guards); every extension asked counts one step of the paths' work (path-steps).

#include "ObligationsAnalyzer.h"

#include <algorithm>
#include <cassert>
#include <memory>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::obligations {

std::vector<std::string> pathCondition(std::span<const Guard> guards, std::optional<std::size_t> innermostGuard) {
  std::vector<std::string> out;
  for (std::optional<std::size_t> at = innermostGuard; at.has_value();) {
    assert(*at < guards.size() && "an obligation names a guard of its own table");
    const Guard &guard = guards[*at];
    assert((!guard.within.has_value() || *guard.within < *at) && "a guard sits within an earlier entry");
    out.push_back(guard.text);
    at = guard.within;
  }
  std::ranges::reverse(out);
  return out;
}

std::vector<math::ExprId> guardsOf(const SharedPath *path) {
  std::vector<math::ExprId> out(path != nullptr ? path->depth : 0);
  for (std::size_t at = out.size(); path != nullptr; path = path->within) {
    out[--at] = path->guard;
  }
  return out;
}

const SharedPath *Analyzer::extended(const SharedPath *path, math::ExprId guard) {
  ++pathSteps_;
  const auto [found, added] = sharedPaths_.try_emplace(std::make_pair(path, guard.value()), nullptr);
  if (added) {
    ++pathGuards_;
    const SharedIds outer = path != nullptr ? path->guards : sharedIds_.getEmptySet();
    found->second =
        std::construct_at(sharedPathStorage_.Allocate(), SharedPath{.guard = guard,
                                                                    .within = path,
                                                                    .depth = path != nullptr ? path->depth + 1 : 1,
                                                                    .guards = sharedIds_.add(outer, guard.value())});
  }
  return found->second;
}

const SharedPath *Analyzer::extended(const SharedPath *path, std::span<const math::ExprId> guards) {
  for (const math::ExprId guard : guards) {
    path = extended(path, guard);
  }
  return path;
}

std::size_t Analyzer::guardEntry(std::optional<std::size_t> within, std::string text) {
  llvm::StringMap<std::size_t> &beside = within.has_value() ? guardsWithin_[*within] : outermostGuards_;
  const auto [found, added] = beside.try_emplace(text, guards_.size());
  const std::size_t entry = found->second;
  if (added) {
    guards_.push_back(Guard{.text = std::move(text), .within = within});
    guardsWithin_.emplace_back();
  }
  return entry;
}

std::optional<std::size_t> Analyzer::innermostGuard(const SharedPath *path) {
  ++guardTableSteps_;
  // the nodes not listed yet, innermost first, up to the first listed one (or the outermost)
  llvm::SmallVector<const SharedPath *> unlisted;
  std::optional<std::size_t> outer;
  for (const SharedPath *at = path; at != nullptr; at = at->within) {
    if (const auto listed = listedPaths_.find(at); listed != listedPaths_.end()) {
      outer = listed->second;
      break;
    }
    unlisted.push_back(at);
  }
  for (const SharedPath *at : llvm::reverse(unlisted)) {
    ++guardTableSteps_;
    if (!unwritten_.contains(at->guard.value())) { // a condition no one wrote: not the program's words, not listed
      outer = guardEntry(outer, text(at->guard));
    }
    listedPaths_.try_emplace(at, outer);
  }
  return outer;
}

} // namespace marble::obligations
