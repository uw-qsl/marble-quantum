#pragma once

// The scalar part of a class, for compressed selection (SelectionCompressed.cpp): the closed rational s of its sums'
// summands s·I, nested sums looked into, or else of a comprehension's own top-level summands k·[x = y]. Memoized by
// class, so a shared DAG's sums are read once each rather than once per path.

#include <cstdint>
#include <optional>
#include <vector>

#include "Construct/Construction.h"
#include "Saturate/Seed.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::select {

class Scalars {
public:
  Scalars(saturate::Seeded &seeded, construct::MatchContext &match);

  // The scalar parts of the summands of the class's first sum that has any, nested sums flattened (a summand that is
  // not s·I, a sum among them, is looked into), else its comprehension's; 0 where there is none; an empty optional
  // where the class has no acyclic reading. nullopt follows a diagnostic.
  std::optional<std::optional<math::Rational>> part(saturate::ClassId c);
  // Class entries and operand edges visited by the two readers.
  [[nodiscard]] std::size_t steps() const { return classesRead_ + edgesRead_; }

private:
  // The closed rational factor of a scale term, nullopt where it is not fixed data or not rational.
  std::optional<math::Rational> factorOf(const normalize::Term &scale);
  // k where the comprehension is the diagonal k·[x = y] of a closed rational weight k; an empty optional where it is
  // not; nullopt after a diagnostic.
  std::optional<std::optional<math::Rational>> constantDiagonal(const normalize::Term &comp, const normalize::Env &env);
  // The sum of k over the formula's top-level summands (through +, − and negation) that are k·[x = y]; nullopt after
  // a diagnostic.
  std::optional<math::Rational> inFormula(const normalize::Term &comp, const normalize::Env &env);
  // s where class k holds s·I: a scale of such a class, an identity (1), or a sum of such classes; an empty optional
  // for another class; nullopt after a diagnostic.
  std::optional<std::optional<math::Rational>> pureOf(saturate::ClassId k);
  // part's and pureOf's steps on the shared frames: sums and scales nest as deep as the program's terms.
  Traversal<std::optional<std::optional<math::Rational>>> partStep(saturate::ClassId c);
  using Answer = std::optional<math::Rational>;
  std::optional<Answer> readPartFromNonSumMembers(saturate::ClassId root);
  Traversal<std::optional<Answer>> partOfSum(const saturate::ENode &node);
  Traversal<std::optional<Answer>> partComponent(saturate::ClassId root, llvm::ArrayRef<saturate::ClassId> component);
  Traversal<std::optional<Answer>> pureOfStep(saturate::ClassId k);
  Traversal<std::optional<Answer>> pureMember(saturate::NodeId member, saturate::ClassId owner);
  Traversal<std::optional<Answer>> pureComponent(saturate::ClassId root, llvm::ArrayRef<saturate::ClassId> component);

  saturate::Seeded &seeded_;
  construct::MatchContext &match_;
  llvm::DenseMap<std::uint32_t, Answer> parts_;
  llvm::DenseMap<std::uint32_t, Answer> pures_;
  llvm::DenseMap<std::uint32_t, math::Rational> componentParts_;
  llvm::DenseMap<std::uint32_t, math::Rational> componentPures_;
  std::size_t classesRead_ = 0;
  std::size_t edgesRead_ = 0;
};

} // namespace marble::select
