// The values of a multiplexed rotation's angles that are related exactly though their forms differ
// (GadgetsWalshForms.h: relatedValues): b = ±a + k·π/4, or b = k·π/4. Such relations hide zeros in the Walsh angles
// (arg(1 + i) at even codes and arg((2 + 2i)·3) at odd ones make every angle but the first 0), which no ball decides;
// read as one value, the zeros cancel by their form. Each value's ball gives its residue r = (b / (π/4)) mod 1: b = a +
// k·π/4 has a's residue, b = −a + k·π/4 its complement 1 − r, and k·π/4 the residue 0. So the residues are sorted once,
// each value is set beside its nearest neighbours in that order (for a residue, and for its complement), and only a
// pair whose residues' balls may agree, and whose b ∓ a has a ball holding a multiple of π/4, is asked of
// x.rotation (b ∓ a a multiple of π/4), which proves the relation or leaves it. Work: n·log n to sort, and at most four
// questions for each value, each an optional decision within its share of decision_steps, the search wasting at most
// what the angles have already cost (below).

#include <algorithm>
#include <bit>
#include <numeric>
#include <ranges>
#include <vector>

#include "GadgetsWalshForms.h"
#include "marble/math/Searching.h"
#include "marble/math/Sorting.h"

namespace marble::circuit {
namespace {

using math::Rational;
using math::RealBall;
using math::XId;

// The precision of the residues' balls: past the decider's first enclosure, so that each value's own ball decides.
constexpr long kResidueBits = 128;

// One value's residue mod π/4, in balls: its quarters q = b / (π/4), from b's ball, and r, q less the floor of its
// midpoint (about [0, 1)).
struct Residue {
  RealBall quarters;
  RealBall r;
  std::size_t index = 0;
};

// Whether two places past an integer may be one: their balls overlap, or do once one is moved by a whole turn.
bool mayAgree(const RealBall &r, const RealBall &s) {
  const RealBall one = RealBall::of(Rational(1), kResidueBits);
  return r.overlaps(s) || r.add(one, kResidueBits).overlaps(s) || r.sub(one, kResidueBits).overlaps(s);
}

// The relations proved, as a forest: each value related to its parent by value = sign·parent + piMultiple·π, a root
// related to nothing; the extra index `zero` stands for 0, the parent of a value that is a multiple of π/4.
class Relations {
public:
  explicit Relations(std::size_t values) : parent_(values + 1), sign_(values + 1, 1), offset_(values + 1) {
    std::ranges::iota(parent_, std::size_t{0});
  }
  [[nodiscard]] std::size_t zero() const { return parent_.size() - 1; }

  // i as sign·root + offset·π, with the path to its root shortened.
  struct Found {
    std::size_t root;
    int sign;
    Rational offset;
  };
  Found find(std::size_t i) {
    std::vector<std::size_t> path;
    while (parent_[i] != i) {
      path.push_back(i);
      i = parent_[i];
    }
    // from the node nearest the root outward, each made a child of the root
    for (const std::size_t node : std::views::reverse(path)) {
      const std::size_t up = parent_[node];
      if (up != i) {
        offset_[node] = offset_[node] + Rational(sign_[node]) * offset_[up];
        sign_[node] *= sign_[up];
        parent_[node] = i;
      }
    }
    return path.empty() ? Found{.root = i, .sign = 1, .offset = Rational(0)}
                        : Found{.root = i, .sign = sign_[path.front()], .offset = offset_[path.front()]};
  }

  // b = sign·a + offset·π, proved: their trees joined. False where they are one tree already.
  bool relate(std::size_t b, int sign, const Rational &offset, std::size_t a) {
    const Found fa = find(a);
    const Found fb = find(b);
    if (fa.root == fb.root) {
      return false;
    }
    // b = sb·rb + ob and a = sa·ra + oa, so rb = sb·(sign·(sa·ra + oa) + offset − ob)
    const Rational rest = Rational(sign) * fa.offset + offset - fb.offset;
    if (fb.root == zero()) { // rb is 0: ra = sa·sign·(ob − offset − sign·oa)
      parent_[fa.root] = fb.root;
      sign_[fa.root] = fa.sign * sign;
      offset_[fa.root] = Rational(static_cast<std::int64_t>(fa.sign) * sign) * -rest;
      return true;
    }
    parent_[fb.root] = fa.root;
    sign_[fb.root] = fb.sign * sign * fa.sign;
    offset_[fb.root] = Rational(fb.sign) * rest;
    return true;
  }

private:
  std::vector<std::size_t> parent_;
  std::vector<int> sign_;
  std::vector<Rational> offset_;
};

} // namespace

std::optional<std::map<std::uint32_t, RelatedValue>> relatedValues(math::ExactExprs &x, llvm::ArrayRef<XId> values,
                                                                   std::uint64_t credit) {
  const std::size_t count = values.size();
  if (!x.context().spend_ops(math::SaturatingCount(count) * (std::bit_width(count) + 1),
                             "relating the Walsh angles' values")) {
    return std::nullopt;
  }
  std::vector<Residue> residues;
  residues.reserve(count);
  const RealBall quarter = RealBall::pi(kResidueBits).mul_2exp(-2);
  for (std::size_t i = 0; i < count; ++i) {
    const std::optional<RealBall> ball = x.real_ball(values[i]);
    if (x.context().meter_refused()) {
      return std::nullopt;
    }
    if (!ball) {
      continue; // no finite ball: no relation shown
    }
    RealBall quarters = *ball->div(quarter, kResidueBits); // π/4's ball holds no 0
    RealBall r = quarters.past_floor_of_mid(kResidueBits);
    residues.push_back(Residue{.quarters = std::move(quarters), .r = std::move(r), .index = i});
  }
  // by the residues' midpoints: an order to set each beside its neighbours, every decision after it by the balls
  const auto byMid = [](const RealBall &a, const RealBall &b) { return a.compare_mids(b) < 0; };
  marble::sort(residues, byMid, &Residue::r);
  Relations relations(count);
  // b − sign·a (or b alone) asked of x.rotation, which proves it a multiple of π/4 or leaves it (its real form, its
  // collected angle terms and their turns, as for any angle), where the residues allow it
  const auto ask = [&](const Residue &b, int sign, const Residue *a) {
    const XId difference =
        a == nullptr ? values[b.index] : x.sub(values[b.index], x.mul(x.number(Rational(sign)), values[a->index]));
    const math::RotationClass found = x.rotation(difference);
    if (!found.decided || !found.pi_multiple) {
      return false;
    }
    relations.relate(b.index, sign, *found.pi_multiple, a == nullptr ? relations.zero() : a->index);
    return true;
  };
  // b − sign·a's quarters (b's alone where a is absent) may be an integer: the residues pick the candidates; this asks
  // it of the balls themselves, so that values whose difference is tiny but no ball's 0 (10^-320·√2 beside
  // 10^-320·√3) ask nothing.
  const auto mayBeRelated = [](const Residue &b, int sign, const Residue *a) {
    if (a == nullptr) {
      return b.quarters.holds_an_integer();
    }
    return (sign > 0 ? b.quarters.sub(a->quarters, kResidueBits) : b.quarters.add(a->quarters, kResidueBits))
        .holds_an_integer();
  };
  // The questions the residues allow, each a value b and the value a it may be ±a + k·π/4 of (none: k·π/4 alone).
  struct Question {
    const Residue *b;
    int sign;
    const Residue *a;
  };
  std::vector<Question> questions;
  for (std::size_t s = 0; s < residues.size(); ++s) {
    const Residue &b = residues[s];
    if (b.quarters.holds_an_integer()) { // a multiple of π/4 itself
      questions.push_back(Question{.b = &b, .sign = 1, .a = nullptr});
    }
    const Residue &previous = residues[(s + residues.size() - 1) % residues.size()];
    if (residues.size() > 1 && mayAgree(b.r, previous.r)) { // b = a + k·π/4
      questions.push_back(Question{.b = &b, .sign = 1, .a = &previous});
    }
    // b = −a + k·π/4: the value whose residue is nearest b's complement, on either side
    const RealBall complement = RealBall::of(Rational(1), kResidueBits).sub(b.r, kResidueBits);
    const auto at = marble::lower_bound(residues, complement, byMid, &Residue::r);
    for (const auto *a : {at == residues.end() ? &residues.front() : &*at,
                          at == residues.begin() ? &residues.back() : &*std::prev(at)}) {
      if (a != &b && mayAgree(complement, a->r)) {
        questions.push_back(Question{.b = &b, .sign = -1, .a = a});
      }
    }
  }
  // The search may waste at most as much as the angles have already cost. It has a credit, in steps: the steps charged
  // to the transform's angles before it (`credit`: their forms, balls and questions). A question it proves gives its
  // steps back (proving is the useful work and costs the credit nothing); one it does not prove spends its steps. Each
  // question runs within the credit left, and within its share of decision_steps (math::ScopeKind::decision, the
  // outer alarm), past which it is left unproved, as an undecided one is; once the credit is spent the search stops,
  // the relations proved stand (they are proofs), and every angle still open is written from the butterflies, as any
  // exact angle is. A question it proves costs 10 to 100 steps (arg(1 + i) beside arg(2 + 2i), a chain z·(1 + i)^k,
  // arccos(x) beside arccos(−x)); one it does not, on values that agree past every ball (2·arccos of values 10^-580
  // below 1, 10^400 + (10^400 + 1)·i beside 1 + i), about 35,000, in an algebraic number's exact arithmetic. What it
  // gives up: a proof that needs more than the credit left is not made, and its angle takes the exact path. That is
  // where the credit is small, a table of 16 or 64 codes (r-compl, t-chain at 16), whose angles are then written as
  // the butterflies write them, in about the steps of that path; past that the credit outlasts every loss.
  std::erase_if(questions, [&](const Question &q) { return !mayBeRelated(*q.b, q.sign, q.a); });
  const std::uint64_t share = questions.empty() ? 0 : x.context().budget().decision_steps / questions.size();
  for (const Question &q : questions) {
    const math::MeterScope scope(x.context(), math::ScopeKind::decision, std::min(share, credit));
    if (ask(*q.b, q.sign, q.a)) {
      continue;
    }
    credit -= std::min(credit, scope.spent());
    if (credit == 0) {
      break;
    }
  }
  if (x.context().meter_refused()) { // the compilation's own steps, not a question's
    return std::nullopt;
  }
  std::map<std::uint32_t, RelatedValue> out;
  for (std::size_t i = 0; i < count; ++i) {
    const Relations::Found f = relations.find(i);
    if (f.root == i) {
      continue;
    }
    out.emplace(values[i].value,
                RelatedValue{.root = f.root == relations.zero() ? std::nullopt : std::optional(values[f.root]),
                             .sign = f.sign,
                             .piMultiple = f.offset});
  }
  return out;
}

} // namespace marble::circuit
