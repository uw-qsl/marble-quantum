#pragma once

// The terms normalization rewrites: a program's matrix terms as an immutable graph, each term made once (hash-consed),
// so that a rule builds and never edits, a term used twice is one node, and binders scope by name, as the formulas read
// them. Terms are imported from a program's operations and exported back once normal (Transfer.cpp), each into the
// region of the binders whose indices it reads.

#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"

#include "mlir/IR/Location.h"

#include "marble/Dialect/Marble/MarbleTypes.h"
#include "marble/math/Error.h"
#include "marble/math/Formula.h"

namespace marble::normalize {

enum class Kind : std::uint8_t { comp, add, matmul, kron, sum, dsum, scale };

// A term's id in its Terms, valid as long as they live.
struct TermId {
  std::uint32_t value = 0;
  friend bool operator==(TermId a, TermId b) { return a.value == b.value; }
  static constexpr std::uint64_t kWords = 1; // its value, where it is kept (Support/KeptWords.h)
};

// Σ or ⊕: a term over a family's index.
inline bool isFamily(Kind kind) { return kind == Kind::sum || kind == Kind::dsum; }

struct Term {
  Kind kind = Kind::comp;
  MatrixType type;
  llvm::SmallVector<TermId, 2> operands; // add, matmul, kron: two or more; scale: its operand; sum, dsum: the body
  math::ExprId formula;                  // comp: its body; scale: its factor
  std::string row, col;                  // comp: its variables
  std::string var;                       // sum, dsum: its index
  ShapeType shape;                       // sum, dsum: its index's shape
  bool keepsKroneckerGroups = false;     // kron: nested operands that are shared by a writer
};

class Terms {
public:
  // `origin` is where a term comes from until something says otherwise: the program's location.
  explicit Terms(mlir::Location origin) : here_(origin) {}
  ~Terms();
  Terms(const Terms &) = delete;
  Terms &operator=(const Terms &) = delete;
  Terms(Terms &&) = delete;
  Terms &operator=(Terms &&) = delete;

  // A term stays at its original address, so its operands can be borrowed while making more terms.
  mlir::FailureOr<TermId> make(Term term);
  [[nodiscard]] mlir::LogicalResult chargeOperands(std::size_t count) const;
  // A refusal of normalization's work, as its error at here(): an implementation fault is reported as one, and a
  // budget's refusal inside a development check is the check's (math::development_check_running), not the user's.
  [[nodiscard]] mlir::LogicalResult refusal(const math::Error &error) const;
  // `message` as normalization's error at here(), once: past its budget every charge answers the meter's one refusal,
  // which a user reads once.
  void writeRefusal(llvm::StringRef message) const;
  // While an attempt (a rule or a construction tried at a term) keeps what goes wrong in it as its own
  // (Queries::OptionalWorkScope), a refusal is written every time and not remembered as written: the attempt keeps
  // it, and the same refusal met later outside any attempt is still the compilation's, and written then.
  void holdRefusals() const { ++refusalsHeld_; }
  void releaseRefusals() const { --refusalsHeld_; }
  [[nodiscard]] const Term &at(TermId t) const { return terms_[t.value]; }
  [[nodiscard]] std::size_t size() const { return terms_.size(); }

  // The matrix with rows and columns exchanged, retaining the original lexical binders.
  mlir::FailureOr<TermId> transpose(TermId term);
  // The operands of every term asked of make(), made or found: the work of building terms, which grows quadratically
  // where a rule rebuilds a chain of n once for each of its operands.
  [[nodiscard]] std::uint64_t operandsBuilt() const { return operandsBuilt_; }

  // The indices of the families around it that t reads, by name, each term's found once.
  const std::set<std::string> &indices(TermId t);
  // The factors of the Kronecker product t in written order, read through the groups a writer kept for sharing
  // (Term::keepsKroneckerGroups): A ⊗ G with the group G = B ⊗ C reads A, B, C. A term that is no Kronecker product
  // is its own one factor.
  [[nodiscard]] llvm::SmallVector<TermId> kroneckerFactors(TermId t) const;

  // Where t comes from: the source location of the operation it was imported from, or the fused
  // location, with the rule's name, of the terms a rule matched to make it. Not part of a term's identity: a term made
  // again keeps the location it was first made with.
  [[nodiscard]] mlir::Location origin(TermId t) const { return origins_[t.value]; }
  // The location the terms made next take, and where normalization's diagnostics go.
  [[nodiscard]] mlir::Location here() const { return here_; }
  // here() is `loc` for this object's lifetime.
  class At {
  public:
    At(Terms &terms, mlir::Location loc) : terms_(terms), saved_(terms.here_) { terms.here_ = loc; }
    ~At() { terms_.here_ = saved_; }
    At(const At &) = delete;
    At &operator=(const At &) = delete;
    At(At &&) = delete;
    At &operator=(At &&) = delete;

  private:
    Terms &terms_;
    mlir::Location saved_;
  };

private:
  std::deque<Term> terms_;
  std::deque<mlir::Location> origins_; // by id, beside terms_
  mlir::Location here_;
  std::uint64_t operandsBuilt_ = 0;
  std::uint64_t nodesHeld_ = 0;
  std::map<std::uint32_t, std::set<std::string>> indices_;
  llvm::DenseMap<std::uint32_t, TermId> transposed_;
  llvm::DenseMap<std::uint64_t, llvm::SmallVector<std::uint32_t, 1>> index_; // by hash
  mutable llvm::StringSet<> written_;                                        // the refusals written, each once
  mutable unsigned refusalsHeld_ = 0;                                        // the attempts that keep refusals now
};

// t as text, for the trace (-debug-only=marble-normalize) and the fork check's report:
// ⟦body | x:[sizes], y:[sizes]⟧; +, @ and ⊗ in parentheses; s·M; Σ x:[sizes]. M and ⊕. An operation t reaches twice
// is written once, tN=…, and as tN after; a comprehension is written at each use.
std::string text(const Terms &terms, TermId t);

} // namespace marble::normalize

namespace llvm {
template <> struct DenseMapInfo<marble::normalize::TermId> {
  static marble::normalize::TermId getEmptyKey() { return {~0U}; }
  static marble::normalize::TermId getTombstoneKey() { return {~0U - 1}; }
  static unsigned getHashValue(marble::normalize::TermId t) {
    return DenseMapInfo<std::uint32_t>::getHashValue(t.value);
  }
  static bool isEqual(marble::normalize::TermId a, marble::normalize::TermId b) { return a == b; }
};
} // namespace llvm
