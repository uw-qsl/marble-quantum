// The tracker of an anchored family's index registers (Construct/AnchoredPlan.h): a pass that reads the registers as
// they are holds each one's shift, a constant or a table read at another index of the pass, and brings back first only
// a register whose table's index it does not read, that index before it where it is shifted; a sweep's anchor is
// reached from any state, a table added or taken out only where its index holds its own value, and refused only for
// an anchor that reads one index at two shifts or whose own tables read each other round a cycle. Random sequences of
// both, every tuple of the indices' values simulated, check all of it.

#include <map>
#include <random>

#include <gtest/gtest.h>

#include "Construct/AnchoredPlan.h"

namespace marble::construct {
namespace {

class Tracker : public ::testing::Test {
protected:
  Shift constant(std::int64_t c) {
    return Shift{
        .kind = ShiftKind::constant, .constant = ctx_.constant(math::Rational(c)), .table = {}, .by = 0, .amounts = {}};
  }
  static Shift table(std::size_t by) {
    return Shift{.kind = ShiftKind::table, .constant = {}, .table = "dx", .by = by, .amounts = {1, -1}};
  }
  // an anchor reading `slot` at `shift`
  static Anchor at(std::size_t slot, const Shift &shift) {
    return Anchor{.base = {}, .digits = {AnchorDigit{.slot = slot, .shift = shift}}, .stride = 1};
  }
  static void expectEvent(const ShiftEvent &e, std::size_t slot, const Shift &shift, bool subtract) {
    EXPECT_EQ(e.slot, slot);
    EXPECT_EQ(e.shift, shift);
    EXPECT_EQ(e.subtract, subtract);
  }

  // hold with the slots in the order given (each its own level)
  static std::vector<Shift> holdInOrder(ShiftTracker &t, std::vector<std::size_t> slots,
                                        std::vector<ShiftEvent> &events) {
    std::vector<std::size_t> levels;
    for (std::size_t k = 1; k <= slots.size(); ++k) {
      levels.push_back(k);
    }
    return t.hold(slots, levels, events);
  }

  math::Context ctx_;
  ShiftTracker tracker_;
};

TEST_F(Tracker, RegistersAsTheyAreAreHeld) {
  std::vector<ShiftEvent> events;
  EXPECT_EQ(holdInOrder(tracker_, {0, 1}, events), (std::vector<Shift>{Shift{}, Shift{}}));
  EXPECT_TRUE(events.empty());
  ASSERT_EQ(tracker_.to(at(0, constant(3)), events), true);
  events.clear();
  ASSERT_EQ(tracker_.to(at(1, table(0)), events), true); // its index brought back first, then the table added
  ASSERT_EQ(events.size(), 2U);
  expectEvent(events[0], 0, constant(3), true);
  expectEvent(events[1], 1, table(0), false);
  events.clear();
  // 1's table taken out while 0 holds its own value, then 0 shifted again
  ASSERT_EQ(tracker_.to(at(1, constant(-1)), events), true);
  ASSERT_EQ(tracker_.to(at(0, constant(3)), events), true);
  events.clear();
  // two constants: held, no event
  EXPECT_EQ(holdInOrder(tracker_, {0, 1}, events), (std::vector<Shift>{constant(3), constant(-1)}));
  EXPECT_TRUE(events.empty());
  EXPECT_EQ(holdInOrder(tracker_, {1}, events), (std::vector<Shift>{constant(-1)}));
  EXPECT_TRUE(events.empty());
}

TEST_F(Tracker, ATableReadInsideThePassIsHeld) {
  std::vector<ShiftEvent> events;
  ASSERT_EQ(tracker_.to(at(0, table(1)), events), true);
  events.clear();
  EXPECT_EQ(holdInOrder(tracker_, {1, 0}, events), (std::vector<Shift>{Shift{}, table(1)}));
  EXPECT_TRUE(events.empty());
}

TEST_F(Tracker, ATableReadOutsideThePassIsTakenOut) {
  std::vector<ShiftEvent> events;
  ASSERT_EQ(tracker_.to(at(0, table(1)), events), true);
  events.clear();
  EXPECT_EQ(holdInOrder(tracker_, {0}, events), (std::vector<Shift>{Shift{}}));
  ASSERT_EQ(events.size(), 1U);
  expectEvent(events[0], 0, table(1), true);
}

TEST_F(Tracker, ATablesShiftedIndexIsBroughtBackBeforeIt) {
  std::vector<ShiftEvent> events;
  ASSERT_EQ(tracker_.to(at(0, table(1)), events), true);
  ASSERT_EQ(tracker_.to(at(1, constant(1)), events), true); // 1 shifted while 0 holds the table read at it
  events.clear();
  // a sweep reading 0 as it is: 1 brought back before the table is taken out (this sweep is not refused)
  ASSERT_EQ(tracker_.to(at(0, Shift{}), events), true);
  ASSERT_EQ(events.size(), 2U);
  expectEvent(events[0], 1, constant(1), true);
  expectEvent(events[1], 0, table(1), true);
  events.clear();
  ShiftTracker fresh;
  ASSERT_EQ(fresh.to(at(0, table(1)), events), true);
  ASSERT_EQ(fresh.to(at(1, constant(1)), events), true);
  events.clear();
  EXPECT_EQ(holdInOrder(fresh, {0}, events), (std::vector<Shift>{Shift{}}));
  ASSERT_EQ(events.size(), 2U);
  expectEvent(events[0], 1, constant(1), true);
  expectEvent(events[1], 0, table(1), true);
  // both back: an anchor reading them as they are needs nothing more
  events.clear();
  EXPECT_EQ(fresh.to(at(1, Shift{}), events), true);
  EXPECT_TRUE(events.empty());
}

TEST_F(Tracker, ATablesShiftedIndexInsideThePassIsHeldToo) {
  std::vector<ShiftEvent> events;
  ASSERT_EQ(tracker_.to(at(0, table(1)), events), true);
  ASSERT_EQ(tracker_.to(at(1, constant(1)), events), true);
  events.clear();
  // a node below 1 knows index 1 (its register less 1), so the table read at it, so index 0
  EXPECT_EQ(holdInOrder(tracker_, {1, 0}, events), (std::vector<Shift>{constant(1), table(1)}));
  EXPECT_TRUE(events.empty());
}

TEST_F(Tracker, ATableReadAtALaterSlotIsTakenOut) {
  std::vector<ShiftEvent> events;
  ASSERT_EQ(tracker_.to(at(0, table(1)), events), true);
  events.clear();
  // a node at depth 1 of the order (0, 1) does not know index 1: the table is taken out first
  EXPECT_EQ(holdInOrder(tracker_, {0, 1}, events), (std::vector<Shift>{Shift{}, Shift{}}));
  ASSERT_EQ(events.size(), 1U);
  expectEvent(events[0], 0, table(1), true);
}

// Inside a level the order is free: a register holding a table goes after the table's index, and nothing is taken out
// (a fixed order that put the index after the register took the table out and added it again: 108 → 180 T).
TEST_F(Tracker, ALevelOrdersATableAfterItsIndex) {
  std::vector<ShiftEvent> events;
  ASSERT_EQ(tracker_.to(at(0, table(1)), events), true);
  events.clear();
  std::vector<std::size_t> slots{0, 1};
  EXPECT_EQ(tracker_.hold(slots, {2}, events), (std::vector<Shift>{Shift{}, table(1)}));
  EXPECT_EQ(slots, (std::vector<std::size_t>{1, 0}));
  EXPECT_TRUE(events.empty());
  // in a deeper level, the index cannot go first: the table is taken out
  slots = {0, 1};
  EXPECT_EQ(tracker_.hold(slots, {1, 2}, events), (std::vector<Shift>{Shift{}, Shift{}}));
  ASSERT_EQ(events.size(), 1U);
  expectEvent(events[0], 0, table(1), true);
}

// The registers of every tuple of the indices' own values, the tracker's events applied to them.
class Registers {
public:
  explicit Registers(std::vector<std::uint64_t> extents) : extents_(std::move(extents)) {
    std::uint64_t count = 1;
    for (const std::uint64_t e : extents_) {
      count *= e;
    }
    for (std::uint64_t t = 0; t < count; ++t) {
      std::vector<std::uint64_t> v(extents_.size());
      std::uint64_t rest = t;
      for (std::size_t s = extents_.size(); s-- > 0;) {
        v[s] = rest % extents_[s];
        rest /= extents_[s];
      }
      own_.push_back(v);
    }
    held_ = own_;
  }

  // The amount a shift adds at the tuple, its table read at the values `at` gives.
  [[nodiscard]] std::int64_t amount(const math::Context &ctx, const Shift &s,
                                    const std::vector<std::uint64_t> &at) const {
    if (s.kind == ShiftKind::constant) {
      const std::optional<math::Rational> c = ctx.constant_value(s.constant);
      return c ? c->numerator().as_int64_safe_to_add().value_or(0) : 0; // the test's constants are small integers
    }
    return s.kind == ShiftKind::table ? s.amounts[at[s.by]] : 0;
  }
  [[nodiscard]] std::uint64_t mod(std::int64_t a, std::size_t slot) const {
    const auto e = static_cast<std::int64_t>(extents_[slot]);
    return static_cast<std::uint64_t>(((a % e) + e) % e);
  }
  // Applies the events; false where a table is added or taken out while its index's register is not its own value.
  bool apply(const math::Context &ctx, const std::vector<ShiftEvent> &events) {
    for (const ShiftEvent &e : events) {
      for (std::size_t t = 0; t < own_.size(); ++t) {
        if (e.shift.kind == ShiftKind::table && held_[t][e.shift.by] != own_[t][e.shift.by]) {
          return false;
        }
        const std::int64_t a = amount(ctx, e.shift, held_[t]);
        held_[t][e.slot] = mod(static_cast<std::int64_t>(held_[t][e.slot]) + (e.subtract ? -a : a), e.slot);
      }
    }
    return true;
  }
  [[nodiscard]] const std::vector<std::vector<std::uint64_t>> &own() const { return own_; }
  [[nodiscard]] const std::vector<std::vector<std::uint64_t>> &held() const { return held_; }

private:
  std::vector<std::uint64_t> extents_;
  std::vector<std::vector<std::uint64_t>> own_;
  std::vector<std::vector<std::uint64_t>> held_;
};

// 2,000 seeded sequences of 6 operations on 3 indices of extents 5, 2 and 3: a sweep's anchor of 1 to 4 digits (each
// shift none, a constant in [−3, 3] or a table read at another index, entries in [−2, 2]) or a pass over a random
// subset of the indices cut into random levels. After a sweep's `to` every digit's register is (v + shift) mod extent;
// after `hold` the slots' order keeps the levels and decodes v in one forward pass (each register less the shift it
// holds, a table's read at an earlier slot), and nothing is taken out where every held table's index is in the pass
// at a level no deeper than its register's; a table event happens only where its index's register holds its own
// value; `to` refuses only an anchor that reads one index at two shifts or whose tables read each other round a cycle.
TEST_F(Tracker, RandomSequences) {
  const std::vector<std::uint64_t> extents{5, 2, 3};
  for (unsigned seed = 0; seed < 2000; ++seed) {
    std::mt19937 rng(seed);
    const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    ShiftTracker tracker;
    Registers regs(extents);
    for (int op = 0; op < 6; ++op) {
      std::vector<ShiftEvent> events;
      if (pick(0, 2) != 0) {
        Anchor a{.base = {}, .digits = {}, .stride = 1};
        for (int k = pick(1, 4); k > 0; --k) {
          const auto slot = static_cast<std::size_t>(pick(0, 2));
          Shift shift;
          if (const int kind = pick(0, 2); kind == 1) {
            shift = constant(pick(-3, 3));
          } else if (kind == 2) {
            const auto by = static_cast<std::size_t>((slot + static_cast<std::size_t>(pick(1, 2))) % 3);
            shift = Shift{.kind = ShiftKind::table, .constant = {}, .table = "t", .by = by, .amounts = {}};
            for (std::uint64_t u = 0; u < extents[by]; ++u) {
              shift.amounts.push_back(pick(-2, 2));
            }
          }
          a.digits.push_back(AnchorDigit{.slot = slot, .shift = shift});
        }
        bool twice = false;
        std::map<std::size_t, Shift> wanted;
        for (const AnchorDigit &d : a.digits) {
          const auto [it, fresh] = wanted.emplace(d.slot, d.shift);
          twice = twice || (!fresh && !(it->second == d.shift));
        }
        bool cycle = false;
        for (const auto &[slot, shift] : wanted) {
          std::size_t at = slot;
          for (std::size_t steps = 0; steps < wanted.size() && !cycle; ++steps) {
            const auto next = wanted.find(at);
            if (next == wanted.end() || next->second.kind != ShiftKind::table) {
              break;
            }
            at = next->second.by;
            cycle = at == slot;
          }
        }
        const std::expected<bool, math::Error> settled = tracker.to(a, events);
        ASSERT_TRUE(settled.has_value()) << settled.error().message;
        const bool reached = *settled;
        ASSERT_EQ(reached, !twice && !cycle) << "seed " << seed << " op " << op;
        ASSERT_TRUE(reached || events.empty()) << "seed " << seed << ": a refusal changes nothing";
        ASSERT_TRUE(regs.apply(ctx_, events)) << "seed " << seed << ": a table at a shifted index";
        if (!reached) {
          continue;
        }
        for (std::size_t t = 0; t < regs.own().size(); ++t) {
          for (const AnchorDigit &d : a.digits) {
            const std::int64_t want =
                static_cast<std::int64_t>(regs.own()[t][d.slot]) + regs.amount(ctx_, d.shift, regs.own()[t]);
            ASSERT_EQ(regs.held()[t][d.slot], regs.mod(want, d.slot)) << "seed " << seed << " op " << op;
          }
        }
        continue;
      }
      std::vector<std::size_t> slots{0, 1, 2};
      std::shuffle(slots.begin(), slots.end(), rng);
      slots.resize(static_cast<std::size_t>(pick(1, 3)));
      std::vector<std::size_t> levels;
      for (std::size_t k = 1; k < slots.size(); ++k) {
        if (pick(0, 1) == 1) {
          levels.push_back(k);
        }
      }
      levels.push_back(slots.size());
      const auto levelOf = [&](const std::vector<std::size_t> &order, std::size_t slot) {
        const auto place = static_cast<std::size_t>(std::ranges::find(order, slot) - order.begin());
        return static_cast<std::size_t>(std::ranges::upper_bound(levels, place) - levels.begin());
      };
      // no event is needed where every held table's index is in the pass at a level no deeper than its register's
      const std::vector<std::size_t> planned = slots;
      const std::vector<Shift> before{tracker.state(0), tracker.state(1), tracker.state(2)};
      const bool eventless = std::ranges::all_of(planned, [&](std::size_t s) {
        const Shift &h = before[s];
        return h.kind != ShiftKind::table ||
               (std::ranges::contains(planned, h.by) && levelOf(planned, h.by) <= levelOf(planned, s));
      });
      const std::vector<Shift> held = tracker.hold(slots, levels, events);
      ASSERT_EQ(held.size(), slots.size());
      ASSERT_TRUE(!eventless || events.empty()) << "seed " << seed << " op " << op << ": a needless release";
      for (std::size_t k = 0; k < slots.size(); ++k) {
        ASSERT_EQ(levelOf(slots, slots[k]), levelOf(planned, slots[k])) << "seed " << seed << ": a slot left its level";
      }
      ASSERT_TRUE(regs.apply(ctx_, events)) << "seed " << seed << ": a table at a shifted index";
      // one forward pass: each index its register less the shift it holds, a table's read at an earlier slot
      for (std::size_t t = 0; t < regs.own().size(); ++t) {
        std::vector<std::optional<std::uint64_t>> v(3);
        for (std::size_t i = 0; i < slots.size(); ++i) {
          const Shift &h = held[i];
          const std::size_t s = slots[i];
          std::vector<std::uint64_t> at(3);
          if (h.kind == ShiftKind::table) {
            ASSERT_TRUE(v[h.by].has_value()) << "seed " << seed << " op " << op << ": a table read at a later slot";
            at[h.by] = v[h.by].value_or(0);
          }
          v[s] = regs.mod(static_cast<std::int64_t>(regs.held()[t][s]) - regs.amount(ctx_, h, at), s);
        }
        for (const std::size_t s : slots) {
          ASSERT_EQ(v[s], std::optional(regs.own()[t][s]))
              << "seed " << seed << " op " << op << ": the leaf's index (none: a held shift it cannot undo)";
        }
      }
    }
  }
}

} // namespace
} // namespace marble::construct
