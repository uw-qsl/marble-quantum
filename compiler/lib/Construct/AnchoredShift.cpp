// The shifts of the family's index registers between the passes (AnchoredPlan.h): a table's cheap form, and the
// tracking of the shift each register holds, so that every sweep sees the shifts its anchor reads and every pass that
// reads the registers as they are knows them.

#include <algorithm>
#include <bit>
#include <ranges>

#include "Construct/AnchoredPlan.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::construct {

std::optional<TableForm> tableForm(const std::vector<std::int64_t> &entries) {
  const std::size_t k = entries.size();
  if (k < 2 || !std::has_single_bit(k)) {
    return std::nullopt;
  }
  const auto m = static_cast<unsigned>(std::bit_width(k) - 1);
  std::uint64_t all = k - 1;
  std::uint64_t any = 0;
  std::size_t support = 0;
  std::int64_t amount = 0;
  for (std::size_t u = 0; u < k; ++u) {
    if (entries[u] == 0) {
      continue;
    }
    const std::int64_t magnitude = entries[u] < 0 ? -entries[u] : entries[u];
    if (amount != 0 && magnitude != amount) {
      return std::nullopt;
    }
    amount = magnitude;
    all &= u;
    any |= u;
    ++support;
  }
  if (support == 0) {
    return std::nullopt;
  }
  TableForm form;
  form.amount = amount;
  std::uint64_t fixed = 0;
  for (unsigned i = 0; i < m; ++i) {
    if (((all >> i) & 1U) == ((any >> i) & 1U)) {
      form.cube.emplace_back(i, ((all >> i) & 1U) != 0);
      fixed |= std::uint64_t{1} << i;
    }
  }
  if (support != k >> form.cube.size()) {
    return std::nullopt;
  }
  if (std::ranges::none_of(entries, [](std::int64_t v) { return v < 0; })) {
    return form;
  }
  for (unsigned s = 0; s < m; ++s) {
    if (((fixed >> s) & 1U) != 0) {
      continue;
    }
    for (const bool when : {true, false}) {
      bool holds = true;
      for (std::size_t u = 0; u < k && holds; ++u) {
        holds = entries[u] == 0 || (entries[u] < 0) == ((((u >> s) & 1U) != 0) == when);
      }
      if (holds) {
        form.sign = s;
        form.negativeWhen = when;
        return form;
      }
    }
  }
  return std::nullopt;
}

std::optional<TableForm> writtenForm(const ShiftEvent &e) {
  std::optional<TableForm> form = tableForm(shiftAmounts(e));
  if (form && e.undoneAlike) {
    ShiftEvent undoing = e;
    undoing.subtract = !e.subtract;
    if (!tableForm(shiftAmounts(undoing))) {
      return std::nullopt; // a table of one sign: its negation has no form, so neither is written in one
    }
  }
  return form;
}

std::vector<std::int64_t> shiftAmounts(const ShiftEvent &e) {
  std::vector<std::int64_t> out = e.shift.amounts;
  if (e.subtract) {
    std::ranges::for_each(out, [](std::int64_t &v) { v = -v; }); // never INT64_MIN: the reader's tableAmounts
  }
  return out;
}

bool anchorHoldable(const Anchor &a) {
  const std::size_t n = a.digits.size();
  // the digit of `slot`'s table, if the anchor reads `slot` at a table's shift
  const auto tableOf = [&](std::size_t slot) -> const Shift * {
    const auto at = std::ranges::find(a.digits, slot, &AnchorDigit::slot);
    return at == a.digits.end() || at->shift.kind != ShiftKind::table ? nullptr : &at->shift;
  };
  // A register holds one shift at a time: no state serves an anchor that reads one index at two shifts, nor one whose
  // own tables read each other round a cycle (each would be added while the other's register holds its own value).
  for (std::size_t k = 0; k < n; ++k) {
    for (std::size_t l = k + 1; l < n; ++l) {
      if (a.digits[k].slot == a.digits[l].slot && !(a.digits[k].shift == a.digits[l].shift)) {
        return false;
      }
    }
    std::size_t at = a.digits[k].slot;
    for (std::size_t steps = 0; steps < n; ++steps) {
      const Shift *t = tableOf(at);
      if (t == nullptr) {
        break;
      }
      at = t->by;
      if (at == a.digits[k].slot) {
        return false;
      }
    }
  }
  return true;
}

std::expected<bool, math::Error> ShiftTracker::to(const Anchor &a, std::vector<ShiftEvent> &events) {
  const std::size_t n = a.digits.size();
  if (!anchorHoldable(a)) {
    return false;
  }
  // The digits in their order, except that a digit whose table reads another's index comes before it: a table is added
  // while its index's register holds its own value.
  std::vector<const AnchorDigit *> order;
  std::vector<bool> placed(n, false);
  while (order.size() < n) {
    for (std::size_t k = 0; k < n; ++k) {
      const bool ready = !placed[k] && std::ranges::none_of(std::views::iota(std::size_t{0}, n), [&](std::size_t l) {
        return !placed[l] && a.digits[l].shift.kind == ShiftKind::table && a.digits[l].shift.by == a.digits[k].slot;
      });
      if (ready) {
        placed[k] = true;
        order.push_back(&a.digits[k]);
        break;
      }
    }
  }
  // Each digit in turn: its register released (what its old table read first, where that is shifted), its table's
  // index released, its shift added. A release can undo a digit brought before it (the index of a table taken out or
  // added), so the turns repeat until every digit holds. They end: a register outside the anchor, once released, stays
  // so, and a digit of the anchor is undone only through a table that reads it, the anchor's own tables leading to no
  // cycle; so each turn after the first follows one table further, at most one turn per digit and per register.
  const std::size_t turns = 1 + n + state_.size();
  for (std::size_t turn = 0; turn < turns; ++turn) {
    bool holds = true;
    for (const AnchorDigit *d : order) {
      if (state_[d->slot] == d->shift) {
        continue;
      }
      holds = false;
      release(d->slot, events);
      if (d->shift.kind == ShiftKind::none) {
        continue;
      }
      if (d->shift.kind == ShiftKind::table) {
        release(d->shift.by, events);
      }
      events.push_back(ShiftEvent{.slot = d->slot, .shift = d->shift, .subtract = false});
      state_[d->slot] = d->shift;
    }
    if (holds) {
      return true;
    }
  }
  return math::internal_error(
      std::format("An anchor of {} digits over {} registers must settle within {} turns", n, state_.size(), turns));
}

void ShiftTracker::releaseAll(std::vector<ShiftEvent> &events) {
  std::vector<std::size_t> slots;
  slots.reserve(state_.size());
  for (const auto &[slot, shift] : state_) {
    slots.push_back(slot);
  }
  for (const std::size_t slot : slots) {
    release(slot, events);
  }
}

void ShiftTracker::release(std::size_t slot, std::vector<ShiftEvent> &events) {
  // the slots whose tables are each read at the next one's index, released from the last: a table is read at its
  // index's own value (its shift was added after this one's); the tables lead to no cycle, so the walk ends
  llvm::SmallVector<std::size_t, 8> held;
  for (std::size_t at = slot; state_[at].kind != ShiftKind::none;) {
    held.push_back(at);
    if (state_[at].kind != ShiftKind::table) {
      break;
    }
    at = state_[at].by;
  }
  for (const std::size_t at : llvm::reverse(held)) {
    events.push_back(ShiftEvent{.slot = at, .shift = state_[at], .subtract = true});
    state_[at] = Shift{};
  }
}

std::vector<Shift> ShiftTracker::hold(std::vector<std::size_t> &slots, const std::vector<std::size_t> &levels,
                                      std::vector<ShiftEvent> &events) {
  std::size_t begin = 0;
  for (const std::size_t end : levels) {
    std::vector<std::size_t> rest(slots.begin() + static_cast<std::ptrdiff_t>(begin),
                                  slots.begin() + static_cast<std::ptrdiff_t>(end));
    for (std::size_t at = begin; at < end; ++at) { // the first that waits on no index still to place
      auto next = std::ranges::find_if(rest, [&](std::size_t s) {
        const Shift &now = state_[s];
        return now.kind != ShiftKind::table || !std::ranges::contains(rest, now.by);
      });
      next = next == rest.end() ? rest.begin() : next; // not reached: the tables lead to no cycle
      slots[at] = *next;
      rest.erase(next);
    }
    begin = end;
  }
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const Shift &now = state_[slots[i]];
    if (now.kind == ShiftKind::table &&
        !std::ranges::contains(slots.begin(), slots.begin() + static_cast<std::ptrdiff_t>(i), now.by)) {
      release(slots[i], events);
    }
  }
  std::vector<Shift> out;
  out.reserve(slots.size());
  for (const std::size_t s : slots) {
    out.push_back(state_[s]);
  }
  return out;
}

Shift ShiftTracker::state(std::size_t slot) const {
  const auto at = state_.find(slot);
  return at == state_.end() ? Shift{} : at->second;
}

} // namespace marble::construct
