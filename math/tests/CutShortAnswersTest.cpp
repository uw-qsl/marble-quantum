// An answer a budget cut short is the budget's, not the question's: no memo of the exact decisions keeps it, so the
// same question asked again with room is decided, and asked in either order it gets the same answer. The question:
// zero = √(3 + 2√2) − (1 + √2), which is 0 and which only the tower of square roots decides (ExactTower.cpp). A cut:
// the question asked first inside a candidate with too few steps left (MeterScope clips a decision's limits to
// what the meter around it has left), then outside; and a recipe's own limit too small for it until the tower has
// been built by other questions.

#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "marble/math/Circulant.h"
#include "marble/math/Dyadic.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

// A value's real ball as its two exact ends, none where it has none.
std::optional<std::pair<Dyadic, Dyadic>> endsOf(const std::optional<RealBall> &ball) {
  return ball ? std::optional(std::pair(Dyadic::lower_end(*ball), Dyadic::upper_end(*ball))) : std::nullopt;
}

// A fresh owner of the exact decisions, with the question built and nothing asked.
struct Owner {
  explicit Owner(const Budget &budget = {}) : ctx(Domain(), budget) {}
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  // A charge past any budget, inside a candidate: the candidate's refusal from here on, as after its last step.
  void refused() const {
    const std::expected<void, Error> charged =
        ctx.spend_ops(SaturatingCount::pastAnyBudget(), "a charge past any budget");
    EXPECT_FALSE(charged.has_value());
  }
  // √(3 + 2√2) − (1 + √2), which is 0
  XId zero() { return x.sub(x.sqrt(x.add(n(3), x.mul(n(2), x.sqrt(n(2))))), x.add(n(1), x.sqrt(n(2)))); }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

// The question asked inside a candidate of each size, doubling, until one decides it (asked of a fresh owner each
// time), then asked again outside with room: `outside` must hold every time, and at least one candidate must have been
// too small. `inside` returns whether the question was decided inside.
void asked_after_a_cut_and_again_with_room(const std::function<bool(Owner &)> &inside,
                                           const std::function<void(Owner &, std::uint64_t)> &outside) {
  std::uint64_t cut = 0;
  for (std::uint64_t steps = 1; steps <= Budget{}.attempt_steps; steps *= 2) {
    Owner owner;
    bool decided = false;
    {
      const MeterScope candidate(owner.ctx, ScopeKind::attempt, steps);
      decided = inside(owner);
    }
    outside(owner, steps);
    if (decided) {
      break;
    }
    ++cut;
  }
  EXPECT_GT(cut, 0U);
}

TEST(CutShortAnswers, AnEqualityCutShortIsDecidedWithRoom) {
  asked_after_a_cut_and_again_with_room([](Owner &o) { return o.x.equals(o.zero(), o.n(0)) != Truth::unknown; },
                                        [](Owner &o, std::uint64_t steps) {
                                          EXPECT_EQ(o.x.equals(o.zero(), o.n(0)), Truth::yes) << steps;
                                          EXPECT_EQ(o.x.equals(o.n(0), o.zero()), Truth::yes) << steps;
                                          EXPECT_EQ(o.x.is_zero(o.zero()), Truth::yes) << steps;
                                        });
}

TEST(CutShortAnswers, AnOrderCutShortIsDecidedWithRoom) {
  // 0 < zero and zero < 0 are both false; neither is decided by enclosures, which overlap at every precision
  asked_after_a_cut_and_again_with_room([](Owner &o) { return o.x.less(o.n(0), o.zero()) != Truth::unknown; },
                                        [](Owner &o, std::uint64_t steps) {
                                          EXPECT_EQ(o.x.less(o.n(0), o.zero()), Truth::no) << steps;
                                          EXPECT_EQ(o.x.less(o.zero(), o.n(0)), Truth::no) << steps;
                                        });
}

TEST(CutShortAnswers, AnEnclosureThatNeedsADecisionIsMadeAgainWithRoom) {
  // 1 / zero is 0 by the quotient's convention: its enclosure is the convention's 0 once zero is decided 0, and
  // indeterminate (no real ball) while it is not
  asked_after_a_cut_and_again_with_room(
      [](Owner &o) { return o.x.real_ball(o.x.quotient(o.n(1), o.zero())).has_value(); },
      [](Owner &o, std::uint64_t steps) {
        EXPECT_EQ(endsOf(o.x.real_ball(o.x.quotient(o.n(1), o.zero()))), std::optional(std::pair(Dyadic(), Dyadic())))
            << steps;
      });
}

TEST(CutShortAnswers, ARealFormThatNeedsADecisionIsWrittenAgainWithRoom) {
  // max(√(3 + 2√2), 1 + √2): the two are equal, which only the tower decides; once decided, its real form is the first
  // item, else it is kept as written
  const auto items = [](Owner &o) {
    return std::pair(o.x.sqrt(o.x.add(o.n(3), o.x.mul(o.n(2), o.x.sqrt(o.n(2))))), o.x.add(o.n(1), o.x.sqrt(o.n(2))));
  };
  asked_after_a_cut_and_again_with_room(
      [&](Owner &o) {
        const auto [a, b] = items(o);
        const std::expected<XId, Error> form = o.x.real_form(o.x.max(a, b));
        return form.has_value() && *form == a;
      },
      [&](Owner &o, std::uint64_t steps) {
        const auto [a, b] = items(o);
        const std::expected<XId, Error> form = o.x.real_form(o.x.max(a, b));
        ASSERT_TRUE(form.has_value()) << steps;
        EXPECT_EQ(*form, a) << steps;
      });
}

// 2·√(3 + 2√2) − (2 + 2√2), another 0 that the tower decides through the same root: asked first, it builds the part of
// the tower zero shares (√(3 + 2√2) as an element of Q(√2))
Truth warm(Owner &o) {
  const XId root = o.x.sqrt(o.x.add(o.n(3), o.x.mul(o.n(2), o.x.sqrt(o.n(2)))));
  return o.x.is_zero(o.x.sub(o.x.mul(o.n(2), root), o.x.add(o.n(2), o.x.mul(o.n(2), o.x.sqrt(o.n(2))))));
}

// The least recipe that decides zero = 0, by bisection: on a cold tower, and on one built first by warm.
std::uint64_t least_recipe(bool built) {
  std::uint64_t refused = 0;
  std::uint64_t decided = Budget{}.decision_steps;
  while (decided - refused > 1) {
    const std::uint64_t middle = refused + ((decided - refused) / 2);
    Owner o(Budget{.decision_steps = middle});
    if (built) {
      (void)warm(o);
    }
    (o.x.is_zero(o.zero()) == Truth::yes ? decided : refused) = middle;
  }
  return decided;
}

// A recipe's own limit too small for the question on a cold tower is a cut too: once another question has built the
// part of the tower it shares, the same question within the same limit is decided; and in the other order, built
// first, it is decided at once. A refusal is never a fact about the value.
TEST(CutShortAnswers, ARefusalAtTheRecipesOwnLimitIsAskedAgainOnceTheTowerIsBuilt) {
  const std::uint64_t cold = least_recipe(false);
  const std::uint64_t built = least_recipe(true);
  ASSERT_LT(built, cold);                       // the premise: the built tower makes the question cheaper
  Owner first(Budget{.decision_steps = built}); // refused cold, then asked again after the tower is built
  EXPECT_EQ(first.x.is_zero(first.zero()), Truth::unknown);
  (void)warm(first); // decided or not within the limit, it builds the tower the question shares
  EXPECT_EQ(first.x.is_zero(first.zero()), Truth::yes);
  EXPECT_EQ(first.x.equals(first.zero(), first.n(0)), Truth::yes);
  Owner second(Budget{.decision_steps = built}); // the other order
  (void)warm(second);
  EXPECT_EQ(second.x.is_zero(second.zero()), Truth::yes);
  EXPECT_EQ(second.x.equals(second.zero(), second.n(0)), Truth::yes);
}

// An enclosure a cut made, read back in its request, is a cut for its reader too: q = 1/zero, whose convention needs
// zero = 0 decided (beyond the recipe's own limit on a cold tower), read by q + 1 and sin q in one request. Each is
// worked out again once the tower is built, as a fresh owner works it out (1 and 0: 1/0 is 0 by the convention).
TEST(CutShortAnswers, AnEnclosureThatReadsACutOneIsMadeAgainWithRoom) {
  const auto readers = [](Owner &o) {
    const XId q = o.x.quotient(o.n(1), o.zero());
    return std::pair(o.x.add(q, o.n(1)), o.x.sin(q));
  };
  Owner fresh;
  const auto [one, nought] = readers(fresh);
  const std::uint64_t built = least_recipe(true);
  ASSERT_LT(built, least_recipe(false)); // the premise: on a cold tower the recipe cannot decide it
  Owner o(Budget{.decision_steps = built});
  const auto [sum, sine] = readers(o);
  (void)o.x.approx(o.x.mul(sum, sine)); // q made under the cut, then read again by the other
  (void)warm(o);
  EXPECT_TRUE(o.x.evaluable(sum));
  EXPECT_TRUE(o.x.evaluable(sine));
  EXPECT_EQ(o.x.approx(sum), fresh.x.approx(one));
  EXPECT_EQ(o.x.approx(sine), fresh.x.approx(nought));
}

// A circulant's symbol route (Circulant.h) is kept for every sum that reads its stencil: one a budget cut short is
// asked again. The six-term stencil of the fourth-order first difference, which has a route.
TEST(CutShortAnswers, ACirculantRouteCutShortIsMadeAgainWithRoom) {
  const auto stencil = [] {
    const auto q = [](std::int64_t p, std::int64_t r) { return *Rational::fraction(Integer(p), Integer(r)); };
    return Stencil{
        .terms = {{-3, q(-1, 60)}, {-2, q(3, 20)}, {-1, q(-3, 4)}, {1, q(3, 4)}, {2, q(-3, 20)}, {3, q(1, 60)}}};
  };
  Owner roomy;
  const std::expected<std::optional<SymbolRoute>, Error> want = symbol_route(roomy.x, stencil());
  ASSERT_TRUE(want.has_value() && want->has_value()); // the premise: it has a route
  asked_after_a_cut_and_again_with_room(
      [&](Owner &o) {
        const std::expected<std::optional<SymbolRoute>, Error> route = symbol_route(o.x, stencil());
        return route.has_value() && route->has_value();
      },
      [&](Owner &o, std::uint64_t steps) {
        const std::expected<std::optional<SymbolRoute>, Error> route = symbol_route(o.x, stencil());
        EXPECT_TRUE(route.has_value() && route->has_value()) << steps;
      });
}

// After a cut a request stops at once: it never works a shared subformula out again for each node that reads it, and
// a later request with room is worked out in full, as a fresh owner works it out. Counted by the enclosures worked out
// (ExactExprs::enclosures_made; the meter, refused, no longer counts them), at most one a node, at several depths d, on
// three graphs: each level read twice (a butterfly of the sine and the cosine of the level below: 3d + 1 nodes, 2^d
// paths), a chain of sines with no sharing (d + 1 nodes) and one wide level (d sines of numbers under one sum: 2d + 1
// nodes); with no cut, with the meter refused before the request, and with a candidate of one step, which refuses
// partway through the two larger graphs at depth 16.
TEST(CutShortAnswers, AnEnclosureAfterACutIsWorkedOutOncePerNode) {
  struct Graph {
    XId top;
    std::uint64_t nodes;
  };
  enum class Sharing : std::uint8_t { each_level_twice, none, one_wide_level };
  enum class Cut : std::uint8_t { none, before, partway };
  const auto build = [](Owner &o, Sharing sharing, std::uint64_t depth) {
    XId at = o.n(1);
    if (sharing == Sharing::one_wide_level) {
      std::vector<XId> leaves;
      for (std::uint64_t k = 1; k <= depth; ++k) {
        leaves.push_back(o.x.sin(o.n(static_cast<std::int64_t>(k))));
      }
      return Graph{.top = o.x.add(leaves), .nodes = (2 * depth) + 1};
    }
    for (std::uint64_t level = 0; level < depth; ++level) {
      at = sharing == Sharing::none ? o.x.sin(at) : o.x.butterfly(o.x.sin(at), o.x.cos(at), false);
    }
    return Graph{.top = at, .nodes = sharing == Sharing::none ? depth + 1 : (3 * depth) + 1};
  };
  for (const Sharing sharing : {Sharing::each_level_twice, Sharing::none, Sharing::one_wide_level}) {
    for (const std::uint64_t depth : {2, 4, 8, 12, 16}) {
      for (const Cut cut : {Cut::none, Cut::before, Cut::partway}) {
        const std::string where =
            std::format("sharing {}, depth {}, cut {}", static_cast<int>(sharing), depth, static_cast<int>(cut));
        Owner o;
        const Graph g = build(o, sharing, depth);
        const std::uint64_t before = o.x.enclosures_made();
        {
          std::optional<MeterScope> candidate;
          if (cut != Cut::none) {
            candidate.emplace(o.ctx, ScopeKind::attempt, cut == Cut::before ? 0 : 1);
          }
          if (cut == Cut::before) {
            o.refused();
          }
          (void)o.x.approx(g.top);
          if (cut == Cut::partway && depth == 16 && sharing != Sharing::none) { // the premise: they pass one step
            EXPECT_TRUE(candidate.has_value() && candidate->stopped()) << where;
          }
        }
        EXPECT_LE(o.x.enclosures_made() - before, g.nodes) << where;
        Owner fresh; // a later request with room, against a fresh owner's
        const Graph h = build(fresh, sharing, depth);
        EXPECT_TRUE(o.x.evaluable(g.top)) << where;
        EXPECT_EQ(o.x.approx(g.top), fresh.x.approx(h.top)) << where;
      }
    }
  }
}

// Requests one after another that share a graph, under a refusal that ends no recipe (the compilation's, or a size's),
// work each node out once in all, not once per request: the enclosures are worked out in full there, and a finite ball
// is a true one whatever the budget did. Each graph's levels asked one at a time, at d = 4, 8 and 16: the butterfly's
// a[1] … a[d] (3d + 1 nodes), the chain's (d + 1 nodes), and the wide level's partial sums sin 1 + … + sin i (at most
// 3d nodes: d numbers, d sines, the sums). At most one enclosure a node in all; each value a fresh owner's, under the
// compilation's refusal and once the size's scope has ended.
TEST(CutShortAnswers, RequestsUnderACompilationsRefusalShareTheirGraph) {
  enum class Sharing : std::uint8_t { each_level_twice, none, one_wide_level };
  enum class Refusal : std::uint8_t { compilation, size };
  struct Levels {
    std::vector<XId> roots;
    std::uint64_t nodes = 0;
  };
  const auto build = [](Owner &o, Sharing sharing, std::uint64_t depth) {
    Levels out{.roots = {}, .nodes = sharing == Sharing::none ? depth + 1 : 3 * depth};
    out.nodes += sharing == Sharing::each_level_twice ? 1 : 0;
    XId at = o.n(1);
    std::vector<XId> leaves;
    for (std::uint64_t level = 1; level <= depth; ++level) {
      if (sharing == Sharing::one_wide_level) {
        leaves.push_back(o.x.sin(o.n(static_cast<std::int64_t>(level))));
        out.roots.push_back(o.x.add(leaves));
        continue;
      }
      at = sharing == Sharing::none ? o.x.sin(at) : o.x.butterfly(o.x.sin(at), o.x.cos(at), false);
      out.roots.push_back(at);
    }
    return out;
  };
  for (const Sharing sharing : {Sharing::each_level_twice, Sharing::none, Sharing::one_wide_level}) {
    for (const std::uint64_t depth : {4, 8, 16}) {
      for (const Refusal refusal : {Refusal::compilation, Refusal::size}) {
        const std::string where = std::format("sharing {}, depth {}, refusal {}", static_cast<int>(sharing), depth,
                                              static_cast<int>(refusal));
        Owner o;
        const Levels g = build(o, sharing, depth);
        const std::uint64_t before = o.x.enclosures_made();
        {
          std::optional<MeterScope> size;
          if (refusal == Refusal::size) {
            size.emplace(o.ctx, ScopeKind::pricing, 0);
          }
          o.refused();
          for (const XId root : g.roots) {
            (void)o.x.approx(root);
          }
        }
        EXPECT_LE(o.x.enclosures_made() - before, g.nodes) << where;
        Owner fresh;
        const Levels h = build(fresh, sharing, depth);
        for (std::size_t k = 0; k < g.roots.size(); ++k) {
          EXPECT_TRUE(o.x.evaluable(g.roots[k])) << where << ", level " << k + 1;
          EXPECT_EQ(o.x.approx(g.roots[k]), fresh.x.approx(h.roots[k])) << where << ", level " << k + 1;
        }
      }
    }
  }
}

// r = √zero: real where zero ≥ 0 is decided, which only the tower decides. Its realness (Decider::reals) asked under a
// cut, then with room, is decided, as a fresh owner decides it; and in the other order. real_ball(r) asks it.
TEST(CutShortAnswers, ARealnessCutShortIsDecidedWithRoom) {
  Owner reference;
  const std::optional<std::pair<Dyadic, Dyadic>> want =
      endsOf(reference.x.real_ball(reference.x.sqrt(reference.zero())));
  ASSERT_TRUE(want.has_value()); // the premise: with room, r is real and has a ball
  for (const bool cut_first : {true, false}) {
    Owner o;
    const XId r = o.x.sqrt(o.zero());
    (void)o.x.real_ball(o.zero()); // zero's own realness and enclosure, which need no decision of zero ≥ 0
    if (!cut_first) {
      EXPECT_EQ(endsOf(o.x.real_ball(r)), want);
    }
    {
      const MeterScope candidate(o.ctx, ScopeKind::attempt, 0);
      o.refused();
      (void)o.x.real_ball(r);
    }
    EXPECT_EQ(endsOf(o.x.real_ball(r)), want) << (cut_first ? "cut first" : "room first");
  }
}

// arccos(1 + zero) is at least 0 where it is real (Decider::nonnegatives), which takes 1 + zero ≤ 1, a tie only the
// tower decides; its arg is then 0, and only that decides it. Asked under a cut, then with room, as a fresh owner; and
// in the other order.
TEST(CutShortAnswers, ANonnegativityCutShortIsDecidedWithRoom) {
  const auto angle = [](Owner &o) { return o.x.acos(o.x.add(o.n(1), o.zero())); };
  Owner reference;
  ASSERT_EQ(reference.x.rational(reference.x.arg(angle(reference))), std::optional(Rational(0))); // the premise
  for (const bool cut_first : {true, false}) {
    Owner o;
    const XId a = angle(o);
    if (!cut_first) {
      EXPECT_EQ(o.x.rational(o.x.arg(a)), std::optional(Rational(0)));
    }
    {
      const MeterScope candidate(o.ctx, ScopeKind::attempt, 0);
      o.refused();
      (void)o.x.arg(a);
    }
    EXPECT_EQ(o.x.rational(o.x.arg(a)), std::optional(Rational(0))) << (cut_first ? "cut first" : "room first");
  }
}

} // namespace
} // namespace marble::math
