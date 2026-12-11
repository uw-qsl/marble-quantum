#pragma once

// A set of candidates with the index of its members (Skyline.h). Only Selector::keep adds or removes members, and it
// updates the index with the vector, so the index matches the members and their positions by construction. A set
// built some other way is adopted (Selector::adopt), which indexes it once; a set that leaves is released as a plain
// vector.
//
// A Frontier is kept: it pays for each member as it enters (Skyline::pay), since what it keeps stays until the
// selection ends or a later member dominates it. A JoinSet is a join's working set: it holds the candidates one join of
// two partial results makes while that join runs. They are bounded by the sizes of the join's operands, whatever the
// program's size, and the join drops most of them (its filter, its thinning), so holding one is not paid for; the
// members the join hands on are, as they outlive it. A JoinSet's members leave only through Selector::handOn, which
// pays for them, never as a plain vector, so none is handed on unpaid.

#include <vector>

#include "Realization.h"
#include "Skyline.h"

namespace marble::select {

class Frontier {
public:
  Frontier() = default;
  [[nodiscard]] const std::vector<RealizationRef> &members() const & { return members_; }
  [[nodiscard]] std::size_t size() const { return members_.size(); }
  [[nodiscard]] bool empty() const { return members_.empty(); }
  [[nodiscard]] auto begin() const & { return members_.begin(); }
  [[nodiscard]] auto end() const & { return members_.end(); }
  [[nodiscard]] const RealizationRef &operator[](std::size_t k) const & { return members_[k]; }
  [[nodiscard]] const std::vector<RealizationRef> &members() const && = delete;
  [[nodiscard]] auto begin() const && = delete;
  [[nodiscard]] auto end() const && = delete;
  [[nodiscard]] const RealizationRef &operator[](std::size_t k) const && = delete;
  // Moves the members out, leaving the frontier and its index empty.
  [[nodiscard]] std::vector<RealizationRef> release() && {
    index_ = Skyline();
    return std::move(members_);
  }

protected:
  bool join_ = false; // a JoinSet's: its members are held while the join runs, not paid for as they enter

private:
  friend class Selector;
  std::vector<RealizationRef> members_;
  Skyline index_;
  bool pricedOnlyStandalone_ = false;
};

// A join's working set (above): a Frontier to Selector alone (keep fills it), so that its members leave only through
// Selector::handOn, which pays for those that outlive the join.
class JoinSet : private Frontier {
public:
  JoinSet() { join_ = true; }

private:
  friend class Selector;
};

} // namespace marble::select
