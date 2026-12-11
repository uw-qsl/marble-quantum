#pragma once

// What the rules build with (Rule.h): formulas, terms and fresh names, each made, never edited.

#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "Queries.h"
#include "Terms.h"

namespace marble::normalize {

// A term under the families around it, as far as it reads them: equal for the same term under families that are the
// same to its indices (FamilyKey::of), so that a term used twice is normalized once (Driver.cpp).
struct ScopedTerm {
  std::uint32_t term = 0;
  bool direct = false;             // it is its family's body (Family::direct)
  std::vector<FamilyKey> families; // those its indices name, each the nearest of its name (FamilyKey::of)
  friend bool operator==(const ScopedTerm &, const ScopedTerm &) = default;
  friend std::strong_ordering operator<=>(const ScopedTerm &, const ScopedTerm &) = default;
};
ScopedTerm scopedTerm(Terms &terms, TermId t, const Env &env);

// Formulas in the program's arena. Each is made once and never edited, so a side condition may make one to ask about
// it. failure() after a diagnostic (a budget refused one).
class FormulaBuilder {
public:
  explicit FormulaBuilder(Queries &queries) : queries_(queries) {}

  [[nodiscard]] Queries &queries() const { return queries_; }

  mlir::FailureOr<math::ExprId> formula(math::Formula node);
  // The product and the sum with their units left out (math::without_units): a product drops each factor 1, including
  // one the factors view gives as it reads, is 1 for no factors, and is 0 for a factor 0 (such as scale floating's
  // 2·0); a sum drops each summand 0 and is 0 for none.
  mlir::FailureOr<math::ExprId> product(llvm::ArrayRef<math::ExprId> factors);
  mlir::FailureOr<math::ExprId> sum(llvm::ArrayRef<math::ExprId> summands);
  mlir::FailureOr<math::ExprId> variable(const std::string &name, std::vector<std::uint32_t> path = {});
  mlir::FailureOr<math::ExprId> integer(const math::Integer &k);
  // [a = b].
  mlir::FailureOr<math::ExprId> pin(math::ExprId a, math::ExprId b);
  // [a = b] for two values over the same axes, as valueOfComponents writes them: 1 over no axes, where both are Unit's
  // one value.
  mlir::FailureOr<math::ExprId> pin(std::optional<math::ExprId> a, std::optional<math::ExprId> b);
  // [e ∈ σ] for e over σ's axes (its components, for several): each 0 <= e.k < σ_k.
  mlir::FailureOr<math::ExprId> member(math::ExprId e, ShapeType shape);
  // The value whose components, one for each axis, are `components`, as formulas write it: the component itself over
  // one axis, their tuple over two or more. Over no axes it is Unit's one value, the empty tuple, which no formula
  // writes or reads (a variable over Unit has no axis to read): nullopt. ($i over Range N; ($i.1, $i.2) over
  // Range 2 * Range N; nullopt over Unit.)
  mlir::FailureOr<std::optional<math::ExprId>> valueOfComponents(llvm::ArrayRef<math::ExprId> components);
  // Axis k (0 for the first) of the variable `name` over `axes` axes: $x where it has one, $x.(k + 1) where it has
  // several.
  mlir::FailureOr<math::ExprId> variableAxis(const std::string &name, std::size_t k, std::size_t axes);
  // The axes [first, first + count) of the variable `name` over `axes` axes, as one value (valueOfComponents).
  mlir::FailureOr<std::optional<math::ExprId>> valueOfAxes(const std::string &name, std::size_t axes, std::size_t first,
                                                           std::size_t count);
  // The variable `name` over `shape`, written by its axes (valueOfAxes, all of them): $x over one axis,
  // ($x.1, ..., $x.k) over k >= 2, nullopt over Unit.
  mlir::FailureOr<std::optional<math::ExprId>> whole(const std::string &name, ShapeType shape);

private:
  Queries &queries_;
};

class Build : public FormulaBuilder {
public:
  explicit Build(Queries &queries) : FormulaBuilder(queries) {}

  [[nodiscard]] Terms &terms() const { return queries().terms(); }
  [[nodiscard]] mlir::MLIRContext *context() const { return terms().here().getContext(); }

  // A name no variable of the program has: `base` and a number.
  [[nodiscard]] std::string fresh(const std::string &base) const { return queries().fresh(base); }

  mlir::FailureOr<TermId> comp(MatrixType type, const std::string &row, const std::string &col, math::ExprId body);
  // I on `shape` in its normal form: the ⊗ of one ⟦[x = y]⟧ for each axis, in the shape's order, so that the
  // Kronecker split has nothing to split; ⟦1⟧ on Unit, whose variables have no axis (as for a factor of a ⊗ under ⊕
  // with no rows).
  mlir::FailureOr<TermId> identity(ShapeType shape);
  // ⟦weight·[var = y]⟧ on `shape`, y a fresh name: the diagonal a query or a loading class reads a weight through.
  mlir::FailureOr<TermId> diagonal(ShapeType shape, const std::string &var, math::ExprId weight);
  // comp cut across @, ⟦left | x, y:κ⟧ @ ⟦right | x:κ, y⟧ for x and y comp's: the register between them read as the
  // column on the left, as the row on the right, so that no fresh name keeps alike pieces apart.
  mlir::FailureOr<TermId> cut(const Term &comp, ShapeType kappa, math::ExprId left, math::ExprId right);
  // An add, a matmul or a kron of `operands`; the operand itself for one.
  mlir::FailureOr<TermId> join(Kind kind, MatrixType type, llvm::ArrayRef<TermId> operands);
  // A matmul's or a kron's of `operands`, its type theirs: a chain's ends, or the shapes concatenated.
  mlir::FailureOr<TermId> joined(Kind kind, llvm::ArrayRef<TermId> operands, bool keepsKroneckerGroups = false);
  mlir::FailureOr<TermId> scale(math::ExprId factor, TermId operand);
  mlir::FailureOr<TermId> family(Kind kind, const std::string &var, ShapeType shape, TermId body);
  [[nodiscard]] MatrixType type(ShapeType rows, ShapeType cols) const { return MatrixType::get(context(), rows, cols); }
  [[nodiscard]] ShapeType shape(llvm::ArrayRef<math::ExprId> sizes) const { return ShapeType::get(context(), sizes); }
};

} // namespace marble::normalize
