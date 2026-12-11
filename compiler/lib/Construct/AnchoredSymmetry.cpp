// The dense route's reindexing of a cyclic family (AnchoredSymmetry.h): the classes of monomials, each one's choices
// (itself, or itself averaged with its translate by ±1 along an index), and the group the ranked choice gives, built
// exactly.

#include "Construct/AnchoredSymmetry.h"
#include "marble/Support/Check.h"

namespace marble::construct {

// The slots that translate: every digit that reads one is plain or shifted by a constant, none is a table's index
bool Symmetry::translatable(std::vector<std::size_t> &slots) const {
  std::vector<std::size_t> used;
  std::vector<std::size_t> banned;
  const auto visit = [&](const Anchor &a) {
    for (const AnchorDigit &d : a.digits) {
      if (d.shift.kind == ShiftKind::table) {
        banned.push_back(d.shift.by);
        banned.push_back(d.slot);
      } else {
        used.push_back(d.slot);
      }
    }
  };
  for (const Monomial &m : g_.monomials) {
    for (const Factor &f : m.factors) {
      if (const auto *local = std::get_if<Local>(&f)) {
        std::ranges::for_each(local->anchors, visit);
      } else {
        visit(std::get<Tail>(f).anchor);
      }
    }
  }
  for (const std::size_t s : used) {
    if (!std::ranges::contains(banned, s) && !std::ranges::contains(slots, s)) {
      slots.push_back(s);
    }
  }
  return !slots.empty();
}

mlir::FailureOr<Anchor> Symmetry::shifted(const Anchor &a, const Translation &t) {
  Anchor out = a;
  for (AnchorDigit &d : out.digits) {
    const auto found = t.find(d.slot);
    if (found == t.end()) {
      continue;
    }
    const math::PolyId amount = ctx_.constant(math::Rational(found->second));
    std::optional<math::PolyId> total = d.shift.kind == ShiftKind::constant
                                            ? cx_.queries.answered(ctx_.add(d.shift.constant, amount))
                                            : std::optional<math::PolyId>(amount);
    if (!total) {
      return mlir::failure();
    }
    d.shift = Shift{.kind = ShiftKind::constant, .constant = *total, .table = {}, .by = 0, .amounts = {}};
  }
  return out;
}

mlir::FailureOr<std::optional<FamilyGroup>> Symmetry::best() {
  std::vector<std::size_t> slots;
  if (!translatable(slots)) {
    return std::optional<FamilyGroup>();
  }
  // the classes: monomials with the same anchors
  std::vector<std::vector<Anchor>> keys;
  std::vector<std::vector<std::size_t>> classes;
  for (std::size_t m = 0; m < g_.monomials.size(); ++m) {
    std::vector<Anchor> key;
    for (const Factor &f : g_.monomials[m].factors) {
      const auto *local = std::get_if<Local>(&f);
      if (local == nullptr) {
        return std::optional<FamilyGroup>();
      }
      key.insert(key.end(), local->anchors.begin(), local->anchors.end());
    }
    const auto at = std::ranges::find(keys, key);
    if (at == keys.end()) {
      keys.push_back(key);
      classes.push_back({m});
    } else {
      classes[static_cast<std::size_t>(at - keys.begin())].push_back(m);
    }
  }
  if (classes.size() < 2) {
    return std::optional<FamilyGroup>();
  }
  // each class's choices: itself, or itself and its translate by ±1 along a slot
  std::vector<std::vector<Translation>> choices{{Translation{}}};
  for (const std::size_t s : slots) {
    for (const std::int64_t d : {1, -1}) {
      choices.push_back({Translation{}, Translation{{s, d}}});
    }
  }
  std::uint64_t combos = 1;
  for (std::size_t c = 0; c < classes.size(); ++c) {
    if (!cx_.permitsNodes(math::SaturatingCount(combos) * choices.size(), "anchored symmetry")) {
      return std::optional<FamilyGroup>();
    }
    combos *= choices.size();
  }
  std::vector<Anchor> own; // the group's own window
  for (const std::vector<Anchor> &key : keys) {
    for (const Anchor &a : key) {
      if (!std::ranges::contains(own, a)) {
        own.push_back(a);
      }
    }
  }
  mlir::FailureOr<std::optional<std::vector<std::size_t>>> chosen = rank(classes, choices, own.size(), combos);
  if (mlir::failed(chosen) || !chosen->has_value()) {
    return mlir::failed(chosen) ? mlir::FailureOr<std::optional<FamilyGroup>>(mlir::failure())
                                : std::optional<FamilyGroup>();
  }
  if (std::ranges::all_of(**chosen, [](std::size_t k) { return k == 0; })) {
    return std::optional<FamilyGroup>(); // the group as it is
  }
  FamilyGroup out{.extents = g_.extents, .monomials = {}};
  for (std::size_t c = 0; c < classes.size(); ++c) {
    const std::vector<Translation> &set = choices[(**chosen)[c]];
    const math::XId share =
        x_.number(*math::Rational::fraction(math::Integer(1), math::Integer(static_cast<std::int64_t>(set.size()))));
    for (const std::size_t m : classes[c]) {
      for (const Translation &t : set) {
        Monomial copy = g_.monomials[m];
        copy.coef = x_.mul(copy.coef, share);
        for (Factor &f : copy.factors) {
          for (Anchor &a : std::get<Local>(f).anchors) {
            MARBLE_CHECK(moved, shifted(a, t));
            a = *moved;
          }
        }
        out.monomials.push_back(std::move(copy));
      }
    }
  }
  return std::optional(std::move(out));
}

mlir::FailureOr<std::optional<FamilyGroup>> symmetrized(MatchContext &cx, const FamilyGroup &g) {
  if (!complicationsOf(g.monomials).empty()) {
    return std::optional<FamilyGroup>(); // a reindexing would move a weight with it, and keeps no stride or sign: none
  }
  return Symmetry(cx, g).best();
}

} // namespace marble::construct
