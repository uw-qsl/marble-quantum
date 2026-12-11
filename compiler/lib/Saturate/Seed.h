#pragma once

// Exploration's seeds: the program's result M, as written, and its normal form NF(M), imported into one term arena and
// added to an e-graph in one class, which is sound because normalization is. The arena, the program's queries and the
// e-graph live as long as the compilation, since the constructions read the terms through them.

#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "EGraph.h"
#include "Normalize/Build.h"
#include "Normalize/Driver.h"
#include "marble/math/Rational.h"

namespace marble::saturate {

struct Seeded {
  std::unique_ptr<normalize::Terms> terms;
  std::unique_ptr<normalize::Queries> queries;
  std::unique_ptr<normalize::Build> build;
  // The reduction host, with the compilation's options and the memo shared by the seed and exploration.
  std::unique_ptr<normalize::Driver> driver;
  std::unique_ptr<EGraph> graph;
  ClassId root;
  // The first class id created in exploration. Selection treats candidates from these classes as optional.
  std::uint32_t firstExplorationClass = 0;
  // The classes decided to be the zero matrix (ZeroClasses.h), by their ids when found; find() them.
  std::set<std::uint32_t> zero;
  // The classes of `zero` in the order they were decided during exploration (markZeroClass), each once; exploration
  // reads it to spell the members that hold them without them.
  std::vector<std::uint32_t> zeroLog;
  // Groups of classes, each with a rational coefficient, whose combination exploration has proved to be the zero
  // matrix (ZeroClasses.h, recordZeroGroup); listed by the class (found) of each group's newest member.
  std::vector<std::vector<std::pair<std::uint32_t, math::Rational>>> zeroGroups;
  std::map<std::uint32_t, std::vector<std::size_t>> zeroGroupsByNewest;
  // The same groups listed by the class (found) of every member: when two members of a group join, the group may be
  // left with one class, which is then the zero matrix.
  std::map<std::uint32_t, std::vector<std::size_t>> zeroGroupsByMember;
  // The number of e-nodes imported from the written program before adding its normal form.
  std::size_t writtenNodeCount = 0;
  normalize::TermId written; // M, written as it reads
  normalize::TermId normal;  // NF(M)
};

// The seeds of `program`, after --marble-unfold under the cut domain; failure() after a diagnostic.
mlir::FailureOr<std::unique_ptr<Seeded>> seed(ProgramOp program, const normalize::Options &options);

} // namespace marble::saturate
