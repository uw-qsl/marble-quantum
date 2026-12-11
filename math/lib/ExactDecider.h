#pragma once

// The decisions about closed exact expressions (ExactExpr.h, ExactDecide.cpp): their enclosures by ball arithmetic
// (Arb), memoized per precision. No computer-algebra system is asked: what the normal forms and the balls do not
// settle stays unknown, and the caller takes the safe branch.

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <flint/acb.h>

#include "Cost.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {

// The precisions, in bits, at which an enclosure is tried.
inline constexpr std::array<std::int64_t, 3> kEnclosureBits = {64, 256, 1024};

// The integers at a real ball's two ends: its lower end rounded `lowerWay` and its upper end `upperWay` (ARF_RND_FLOOR,
// ARF_RND_CEIL), each end rounded outward at the ball's precision `bits` first. So both cost that precision and at most
// `most` bits (the bits budget), never the distance between the midpoint's and the radius's exponents: the exact lower
// end of [1/2 ± 2^(−2^67)] has 2^67 bits, which FLINT aborted the process asking for. None where the ball is
// not finite or reaches 2^most. Example: [2.5 ± 0.75] at (floor, floor) is {1, 3}, at (ceil, floor) {2, 3}.
struct IntegerEnds {
  Integer lower;
  Integer upper;
};
std::optional<IntegerEnds> integer_ends(const arb_struct *ball, std::int64_t bits, std::uint64_t most,
                                        arf_rnd_t lowerWay, arf_rnd_t upperWay);

// A value's expansion over formal indeterminates (ExactFormal.cpp): each monomial its indeterminates ascending (a
// square root at most once), with its rational coefficient.
using FormalForm = std::map<std::vector<std::uint32_t>, Rational>;

// A value as a fraction of two expansions (ExactFormal.cpp). Its denominator's value is never 0.
struct FormalFraction {
  FormalForm numerator;
  FormalForm denominator;
  bool plain = false; // the node's own expansion over 1: nothing under it was read as a fraction or as 0
};

// An owned complex ball.
class Ball {
public:
  Ball() { acb_init(&value_); }
  Ball(const Ball &other) : Ball() { acb_set(&value_, &other.value_); }
  Ball &operator=(const Ball &other) {
    acb_set(&value_, &other.value_);
    return *this;
  }
  Ball(Ball &&other) noexcept : Ball() { acb_swap(&value_, &other.value_); }
  Ball &operator=(Ball &&other) noexcept {
    acb_swap(&value_, &other.value_);
    return *this;
  }
  ~Ball() { acb_clear(&value_); }
  acb_struct *get() { return &value_; }
  [[nodiscard]] const acb_struct *get() const { return &value_; }

private:
  acb_struct value_{};
};

struct ExactExprs::Decider {
  explicit Decider(ExactExprs &owner) : exprs(owner) {}

  std::map<std::tuple<XId, bool, bool>, ReducedAngle> reducedAngles;

  // c's enclosure at `bits` of precision; an indeterminate ball where a convention's operand is not decided.
  const Ball &enclose(XId c, std::int64_t bits);
  Truth zero(XId c);

  struct EnclosureRequest {
    XId value;
    std::int64_t bits;
  };
  struct ZeroRequest {
    XId value;
  };
  using DecisionRequest = std::variant<EnclosureRequest, ZeroRequest>;
  using DecisionAnswer = std::variant<const Ball *, Truth>;
  using DecisionFrame = TraversalFrame<DecisionRequest, DecisionAnswer>;
  DecisionAnswer decide(DecisionRequest request);
  DecisionFrame enclosure_frame(EnclosureRequest request);
  DecisionFrame zero_frame(ZeroRequest request);

  // Whether c is real by its form: numbers, π, and the operations that keep a real value real (ExactSigns.cpp).
  Truth real_by_form(XId c);
  // Whether c is at least 0 by its form: yes or unknown (ExactSigns.cpp).
  Truth nonnegative_by_form(XId c);

  ExactExprs &exprs;
  // By node and precision (key below). A node-based hash table, so that a ball stays where it is while its operands'
  // balls are made, and a transform's n·log₂ n nodes are found in constant time instead of by a tree search with a
  // cache miss at each level.
  using EnclosureKey = std::pair<std::uint32_t, std::int64_t>;
  std::unordered_map<EnclosureKey, Ball, ankerl::unordered_dense::hash<EnclosureKey>> balls;
  // The indeterminate balls made while a budget cut a decision short (BudgetCuts; a finite ball is true and goes to
  // balls), each with the request it was made in: read back only in that request, so that after a cut a request works
  // each node out once, and made again in the next, which may have room; a reader is then under that cut too
  // (detail::read_a_cut). A request is an enclosure asked while no other is being worked out, with the enclosures it
  // asks. Never erased: a caller may read a ball while it makes another request.
  struct CutBall {
    Ball ball;
    std::uint64_t request = 0; // enclosure_requests when it was made
  };
  std::unordered_map<EnclosureKey, CutBall, ankerl::unordered_dense::hash<EnclosureKey>> cut_balls;
  std::uint64_t enclosure_requests = 0; // the requests begun, so the current one's serial
  std::uint32_t enclosures_open = 0;    // the enclosures being worked out, one inside the next
  std::uint64_t made = 0;               // the balls worked out (ExactExprs::enclosures_made)
  // real_by_form's and nonnegative_by_form's, by node, except an unknown or a false a budget cut short (BudgetCuts):
  // each may be decided when asked again with room
  std::map<std::uint32_t, Truth> reals;
  std::map<std::uint32_t, bool> nonnegatives;
  // equals and less of two closed values, decided once each, undecided answers too, except one a budget cut short
  // (BudgetCuts), which may be decided when asked again with room: selection repeats comparisons, each of which would
  // build and enclose the difference at every precision again.
  std::map<std::pair<std::uint32_t, std::uint32_t>, Truth> equal;
  std::map<std::pair<std::uint32_t, std::uint32_t>, Truth> lessThan;
  // A certified rounding stays true when another request runs out of work. Only successes are kept, keyed by
  // value, digits and direction; an unavailable rounding is retried when a later scope has room.
  std::map<std::tuple<std::uint32_t, int, DecimalRounding>, RoundedDecimal> rounded;
  std::map<std::uint32_t, std::optional<FormalForm>> formal; // the expansions, by node: nullopt past the budget
  // One decision's (the outermost `decide` and every question it asks; cleared when it returns): whether each divisor
  // a fraction would take in is 0, asked once however many values hold it (a divisor inside a divisor inside a
  // divisor was asked again under every one above it: 2^depth questions), and each node's fraction over them. A
  // divisor is asked before any value that holds it is read as a fraction, so what a fraction was made from does not
  // change while it is kept.
  std::unordered_map<std::uint32_t, Truth> divisors;
  std::map<std::uint32_t, std::optional<FormalFraction>> fractions;
  int deciding = 0; // the decisions in progress, the outermost first
  // small_sign's answers by node, once each (lessOnce asks it of a gap, then is_zero of the same gap); one its limit
  // stopped is not kept
  std::map<std::uint32_t, std::optional<int>> small;
  // walsh_angle(L, m)'s enclosure at `bits` (ExactExprs::walsh_angles, ExactWalshAngles.cpp): the m-th of the Walsh
  // transform of L's angles' balls, each real, the transform worked out once for each list and precision and charged
  // then; nullopt for any other node, where an angle's ball is not finite or not real, or where the meter refuses.
  std::optional<RealBall> walsh_angle_ball(XId c, std::int64_t bits);
  // Whether walsh_angle(L, m)'s balls at every precision of kEnclosureBits hold a multiple of π/4 (or are not finite):
  // where they do not, its class is decided by them (rotation_by_enclosure finds no quarter in one), with no exact
  // question asked (ExactWalshAngles.cpp).
  bool walsh_angle_near_a_quarter(XId c);
  // walsh_angle and angle_list as registered (ExactWalshAngles.cpp), and each list's transforms by precision, by the
  // list's node: a list transformed again (by selection, then by lowering) is the same node and reads the same balls.
  std::optional<std::uint32_t> walsh_angle_function;
  std::optional<std::uint32_t> angle_list_function;
  std::map<std::uint32_t, std::map<std::int64_t, std::vector<RealBall>>> walsh_transforms;
};

} // namespace marble::math
