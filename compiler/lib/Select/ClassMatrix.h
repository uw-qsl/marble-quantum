#pragma once

// The exact rational matrix of an e-graph class over the stored values of its shapes, for compressed selection
// (SelectionCompressed.cpp). It comes from the first member that can be evaluated: a comprehension through the
// Denoter, or a sum, product, Kronecker product or scale of its children's matrices. Only classes on parameter-free
// shapes with rational entries have one. The size of every matrix made, the work of one class (entries scanned and
// multiplied) and the entries memoized across classes are each bounded by Budget::value_size.

#include <map>
#include <optional>
#include <tuple>
#include <variant>
#include <vector>

#include "Construct/Construction.h"
#include "Construct/Rationals.h"
#include "Saturate/Seed.h"
#include "SearchOutcome.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::select {

// An attempt that could not finish is distinct from a proved nonmatch, including in the matrix caches.
struct NoMatrix {};
using MatrixAnswer = std::variant<NotFinished, NoMatrix, construct::RMatrix>;

class ClassMatrices {
public:
  ClassMatrices(saturate::Seeded &seeded, construct::MatchContext &match);

  // The class's matrix in stored order, a proved nonmatch of this reader, or an unfinished evaluation with its
  // reason. Exact matrices are reused at this reader's fixed valuation. nullopt follows a diagnostic.
  std::optional<MatrixAnswer> of(saturate::ClassId c);
  // The largest entry count of any matrix made, at most Budget::value_size; reported as Compiled::Work::matrixEntries.
  [[nodiscard]] std::uint64_t peak() const { return peak_; }
  [[nodiscard]] std::size_t steps() const { return classesRead_ + edgesRead_; }

private:
  // of's step on the shared frames, and a member's matrix from its children's classes: classes nest as deep as the
  // program's terms.
  Traversal<std::optional<MatrixAnswer>> ofStep(saturate::ClassId c);
  Traversal<std::optional<MatrixAnswer>> readCyclicComponent(saturate::ClassId root,
                                                             llvm::ArrayRef<saturate::ClassId> component);
  void remember(saturate::ClassId owner, const MatrixAnswer &answer, bool dependsOnAttempt = false);
  Traversal<std::optional<MatrixAnswer>> memberStep(saturate::NodeId n, saturate::ClassId c);
  std::optional<MatrixAnswer> comprehension(const saturate::ENode &e);
  std::optional<MatrixAnswer> evaluated(const normalize::Term &comp); // each entry once
  // Budget helpers: whether a rows × cols matrix fits; charging work (false once past the budget); making a zero
  // matrix, which records the peak.
  [[nodiscard]] std::optional<NotFinished> pastNodes(math::SaturatingCount count) const;
  [[nodiscard]] std::optional<NotFinished> charge(math::SaturatingCount count);
  construct::RMatrix made(std::size_t rows, std::size_t cols);

  saturate::Seeded &seeded_;
  construct::MatchContext &match_;
  std::uint64_t budget_;
  math::SaturatingCount work_{0}; // entries scanned and multiplications so far
  std::uint64_t peak_ = 0;        // the most entries of one matrix made
  std::uint64_t held_ = 0;        // entries kept in memo_
  std::size_t graphRevision_ = 0;
  llvm::DenseMap<std::uint32_t, MatrixAnswer> memo_; // answers at this graph revision, by canonical class
  llvm::DenseMap<std::uint32_t, MatrixAnswer> attemptAnswers_;
  llvm::DenseMap<std::uint32_t, MatrixAnswer> componentAnswers_;
  std::size_t classesRead_ = 0;
  std::size_t edgesRead_ = 0;
  // a comprehension's matrix by what it reads: its formula, its variables, its row and column shapes
  using Written = std::tuple<std::uint32_t, std::string, std::string, const void *, const void *>;
  std::map<Written, MatrixAnswer> written_;
  std::uint64_t writtenHeld_ = 0; // entries kept in written_
};

} // namespace marble::select
