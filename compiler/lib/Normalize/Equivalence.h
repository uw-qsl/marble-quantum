#pragma once

// ≈, the equality up to which normal forms are compared: formula equality on formulas (marble_math's canonical forms,
// under the term's scope); + up to the order of its summands; @ and ⊗ up to their nesting; sharing unseen, as
// flattened trees; and the names of bound variables, a comprehension's and a family's. Formula equality is
// incomplete, so two terms are ≈ only where it shows them so. The fork check compares by it. The both-ways check
// compares by a stricter equality: the same terms up to the names of bound variables only (the same
// summands in the same order, the same nesting, the same formulas once renamed).

#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "Queries.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {

class Equivalence {
public:
  enum class Comparison : std::uint8_t { equivalent, upToBoundNames };
  explicit Equivalence(Queries &queries, Comparison comparison = Comparison::equivalent)
      : queries_(queries), comparison_(comparison) {}

  // a ≈ b (or a and b the same up to bound names), both under the families `env`.
  mlir::FailureOr<bool> equivalent(TermId a, TermId b, const Env &env);

private:
  // The names b's families bind, each given a's name for the family that matched it.
  using Renaming = std::vector<std::pair<std::string, std::string>>;
  mlir::FailureOr<bool> same(TermId a, TermId b, const Env &env, const Renaming &names);
  // same's step on the shared frames: terms nest as deep as the program.
  Traversal<mlir::FailureOr<bool>> sameStep(TermId a, TermId b, const Env &env, const Renaming &names);
  mlir::FailureOr<bool> sameFormula(const Term &scope, const Env &env, math::ExprId a, math::ExprId b,
                                    const Renaming &names);
  mlir::FailureOr<bool> sameShape(ShapeType a, ShapeType b);
  // t's operands through its operation's chains, all of them: + flattened, @ and ⊗ read flat.
  void flattened(TermId t, Kind kind, llvm::SmallVectorImpl<TermId> &out) const;

  // A verdict depends on the two terms, the names matched and the families around them (the formulas are read under
  // their shapes, direct or not), so all four key it; the last two by a number, each distinct one interned once.
  // The families as FamilyKeys (Queries.h), their reach left out: it never reads a formula. An Env is looked up as it
  // is, its names not copied; only a new one is made a key.
  struct EnvOrder {
    using is_transparent = void;
    bool operator()(const std::vector<FamilyKey> &a, const std::vector<FamilyKey> &b) const { return a < b; }
    bool operator()(const std::vector<FamilyKey> &a, const Env &b) const;
    bool operator()(const Env &a, const std::vector<FamilyKey> &b) const;
  };
  std::uint32_t intern(const Renaming &names);
  std::uint32_t intern(const Env &env);

  Queries &queries_;
  Comparison comparison_;
  std::map<Renaming, std::uint32_t> renamings_;
  std::map<std::vector<FamilyKey>, std::uint32_t, EnvOrder> envs_; // check_names: allow (names: no charge)
  std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>, bool> memo_;
  std::string unitRow_, unitCol_; // a scale's factor is a formula of a comprehension of no axis (Written.h)
};

} // namespace marble::normalize
