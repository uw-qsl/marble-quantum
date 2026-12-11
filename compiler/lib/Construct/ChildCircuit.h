#pragma once

#include "Construct/Construction.h"

namespace marble::select {
struct Realization;
} // namespace marble::select

namespace marble::construct {

struct SelectedChild;

// An admitted circuit for a child matrix, for example the diagonal on an entry loader's pair of registers, or a
// circuit selection made for another class (SelectedChild). Copies share the immutable match, including the plan used
// by both file writers. The members below `selected()` read a matched child only.
class ChildCircuit {
public:
  explicit ChildCircuit(Leaf leaf) : leaf_(std::make_shared<const Leaf>(std::move(leaf))) {}
  explicit ChildCircuit(SelectedChild selected);

  // The same match, or the same selected circuit: one candidate, or the same product of equal children and scales.
  friend bool operator==(const ChildCircuit &, const ChildCircuit &);

  // The selection this child stands for, none for a matched child.
  [[nodiscard]] const SelectedChild *selected() const { return selected_.get(); }

  [[nodiscard]] math::XId subnormalization() const { return leaf_->alpha; }
  [[nodiscard]] const select::Inventory &inventory() const { return leaf_->inventory; }
  [[nodiscard]] const select::CountClaim &countClaim() const { return leaf_->countClaim; }
  [[nodiscard]] bool isFallback() const { return leaf_->fallback; }
  // Its subnormalization is the largest magnitude of a fixed diagonal, read from every entry.
  [[nodiscard]] bool provesFixedDiagonalNorm() const { return leaf_->provesFixedDiagonalNorm; }
  [[nodiscard]] std::string_view family() const { return leaf_->construction->name(); }
  [[nodiscard]] std::string_view detail() const { return leaf_->detail; }
  // The same circuit described within the use it is placed in: a step list describes it as
  // `within⟨its own description⟩` (a diagonal on the coordinates its weight reads: "mod 3⟨table⟩").
  [[nodiscard]] ChildCircuit describedWithin(std::string text) const {
    ChildCircuit within = *this;
    within.within_ = std::move(text);
    return within;
  }
  [[nodiscard]] std::string_view within() const { return within_; }
  // The circuit's subnormalization is the largest singular value of its matrix.
  [[nodiscard]] bool sigma1() const { return leaf_->sigma1; }

  [[nodiscard]] std::optional<std::string> cannotWriteAt(math::ExactExprs &exact, normalize::Queries &queries,
                                                         const math::Names &names) const {
    return leaf_->construction->refusal(exact, queries, names, *leaf_);
  }
  [[nodiscard]] std::optional<std::string> cannotFindBoundAt(math::ExactExprs &exact, normalize::Queries &queries,
                                                             const math::Names &names) const {
    return leaf_->construction->foundRefusal(exact, queries, names, *leaf_);
  }
  mlir::LogicalResult findBound(LowerContext &lower, math::Names &found) const {
    return leaf_->construction->foundBound(lower, *leaf_, found);
  }
  mlir::LogicalResult write(LowerContext &lower, llvm::ArrayRef<circuit::Qubit> input,
                            llvm::ArrayRef<circuit::Qubit> output) const {
    return leaf_->construction->lower(lower, *leaf_, input, output);
  }

private:
  std::shared_ptr<const Leaf> leaf_;
  std::string within_;
  std::shared_ptr<const SelectedChild> selected_;
};

// A circuit selection made for a class: one of its candidates (`member`) with the cost model's cost at the least size;
// or, where `member` is null, the Kronecker product of `factors` times each of `scales` in turn, which selection builds
// where it is used.
struct SelectedChild {
  std::shared_ptr<const select::Realization> member;
  math::Integer cost{0};
  std::vector<ChildCircuit> factors;
  std::vector<math::ExprId> scales;
};

inline ChildCircuit::ChildCircuit(SelectedChild selected)
    : selected_(std::make_shared<const SelectedChild>(std::move(selected))) {}

inline bool operator==(const ChildCircuit &a, const ChildCircuit &b) {
  std::vector<std::pair<const ChildCircuit *, const ChildCircuit *>> pending{{&a, &b}};
  while (!pending.empty()) {
    const auto [first, second] = pending.back();
    pending.pop_back();
    if (first->leaf_ != second->leaf_ || first->within_ != second->within_ ||
        (first->selected_ == nullptr) != (second->selected_ == nullptr))
      return false;
    if (first->selected_ == second->selected_)
      continue;
    const SelectedChild &one = *first->selected_;
    const SelectedChild &other = *second->selected_;
    if (one.member != other.member || one.cost != other.cost || one.scales != other.scales ||
        one.factors.size() != other.factors.size())
      return false;
    for (std::size_t k = 0; k < one.factors.size(); ++k)
      pending.emplace_back(&one.factors[k], &other.factors[k]);
  }
  return true;
}

} // namespace marble::construct
