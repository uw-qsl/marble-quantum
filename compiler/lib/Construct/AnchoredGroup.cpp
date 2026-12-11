// The monomials of a reading grouped by the extents of their indices (Anchored.h): the sums Σ_v A_v + Σ_w B_w over
// indices of equal extents, in order, are Σ (A + B) over one tuple of indices, whatever the indices are called.

#include <map>

#include "Construct/Anchored.h"

namespace marble::construct {

namespace {

void renumber(Anchor &a, const std::map<std::size_t, std::size_t> &to) {
  for (AnchorDigit &d : a.digits) {
    d.slot = to.at(d.slot);
    if (d.shift.kind == ShiftKind::table) {
      d.shift.by = to.at(d.shift.by);
    }
  }
}

} // namespace

std::vector<FamilyGroup> groupMonomials(std::vector<Monomial> monomials) {
  std::vector<FamilyGroup> groups;
  for (Monomial &m : monomials) {
    std::vector<math::PolyId> extents;
    std::map<std::size_t, std::size_t> to;
    for (const IndexSlot &s : m.slots) {
      to.emplace(s.id, extents.size());
      extents.push_back(s.extent);
    }
    for (Factor &f : m.factors) {
      if (auto *local = std::get_if<Local>(&f)) {
        for (Anchor &a : local->anchors) {
          renumber(a, to);
        }
        if (local->earlierQubitSign) {
          renumber(*local->earlierQubitSign, to);
        }
      } else {
        renumber(std::get<Tail>(f).anchor, to);
      }
    }
    if (m.weight) {
      for (auto &[name, slot] : m.weight->vars) {
        slot = to.at(slot);
      }
      for (auto &[first, second] : m.weight->below) {
        first = to.at(first);
        second = to.at(second);
      }
    }
    std::vector<math::ExprId> sizes;
    sizes.reserve(m.slots.size());
    for (const IndexSlot &s : m.slots) {
      sizes.push_back(s.size);
    }
    for (std::size_t k = 0; k < m.slots.size(); ++k) {
      m.slots[k].id = k;
    }
    // a group is of one weight (the same formula of the same slots), or of none
    auto at = std::ranges::find_if(groups,
                                   [&](const FamilyGroup &g) { return g.extents == extents && g.weight == m.weight; });
    if (at == groups.end()) {
      groups.push_back(FamilyGroup{.extents = extents, .sizes = std::move(sizes), .weight = m.weight, .monomials = {}});
      at = std::prev(groups.end());
    }
    at->monomials.push_back(std::move(m));
  }
  return groups;
}

} // namespace marble::construct
