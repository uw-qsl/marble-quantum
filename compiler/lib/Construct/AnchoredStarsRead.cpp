// Reads a star (Stars.h) from an anchored family's products of gates (ProductsOfGatesWithEarlierQubitSigns.h;
// physicists: Majorana words): each must be headed by an X (γ0), the head's tuple (lane, x, y) having extents
// (2, L, L). The products over that tuple and their inner indices (the bonds' d) expand into the members of one star,
// each product in the head's frame; the products over the sites alone are split evenly between a site's two lanes.
// Every member's gates must lie within the window as offsets from the head, its weight must be real, and the members
// must pairwise anticommute, so that α is the 2-norm of their weights.

#include "marble/Support/Check.h"
#include <map>
#include <set>

#include "Construct/Stars.h"
#include "Construct/StarsNetwork.h"

namespace marble::construct {

using math::XId;

namespace {

// The most members the window holds: pairwise anticommuting Pauli strings on n qubits are at most 2n + 1, and the
// window holds its sites' two lanes (StarsNetwork.h: 4 × 4 sites).
constexpr std::uint64_t kWindowModes = 2 * kWindow * kWindow;
constexpr std::uint64_t kMostMembers = (2 * kWindowModes) + 1;

class Reader {
public:
  explicit Reader(MatchContext &cx) : cx_(cx), x_(cx.exact) {}

  mlir::FailureOr<std::optional<TranslationsOfPauliMembers>> read(const std::vector<GateProduct> &products);

private:
  using Out = std::optional<TranslationsOfPauliMembers>;
  [[nodiscard]] XId n(std::int64_t v) const { return x_.number(math::Rational(v)); }
  // The head's tuple from the widest product: its digits unshifted, distinct, of extents (2, L, L) in that order.
  [[nodiscard]] bool tuple(const GateProduct &widest, TranslationsOfPauliMembers &plan);
  // A product's map from its first gate's digits' slots to the star's: each digit at its place (a product over the
  // sites alone skips the lane), its extent the star's there, no slot twice; none where the product is not in the
  // head's frame.
  [[nodiscard]] std::optional<std::map<std::size_t, std::size_t>>
  frame(const GateProduct &product, const TranslationsOfPauliMembers &plan, bool pinned) const;
  // `position`'s offsets from the head's digits (each digit the head's at its place, its shift a constant or an inner
  // index's table entry), nullopt where it is not the head shifted; a pinned product's lane read from its base by the
  // caller. The lane's offset is its parity, 0 or 1 (its digit has extent 2), a constant's read at any size, so that
  // two lanes are subtracted within int64.
  [[nodiscard]] std::optional<std::vector<std::int64_t>> offsets(const ConsecutiveQubitPosition &position,
                                                                 const std::map<std::size_t, std::size_t> &star,
                                                                 const IndexAssignment &inner, bool pinned) const;
  // One combination of the inner indices' values: the product's member, appended to the plan; false where it is none.
  mlir::FailureOr<bool> member(const GateProduct &product, const std::map<std::size_t, std::size_t> &star,
                               const IndexAssignment &inner, bool pinned, TranslationsOfPauliMembers &plan);

  MatchContext &cx_;
  math::ExactExprs &x_;
  ConsecutiveQubitPosition head_;
  math::PolyId laneWeight_; // L²: a lane's step in the mode, a pinned product's lane read from its base
};

// An integer constant mod 2, 0 or 1, at any size: a lane's shift.
std::optional<std::int64_t> laneParity(const math::Context &ctx, math::PolyId p) {
  const std::optional<math::Rational> v = ctx.constant_value(p);
  return v && v->denominator() == math::Integer(1) ? std::optional<std::int64_t>(math::bit(v->numerator(), 0) ? 1 : 0)
                                                   : std::nullopt;
}

bool Reader::tuple(const GateProduct &widest, TranslationsOfPauliMembers &plan) {
  std::set<std::size_t> slots;
  for (const AnchorDigit &d : head_.digits) {
    const auto slot = std::ranges::find_if(widest.slots, [&](const IndexSlot &s) { return s.id == d.slot; });
    if (d.shift.kind != ShiftKind::none || slot == widest.slots.end() || !slots.insert(d.slot).second) {
      return false;
    }
    plan.extents.push_back(slot->extent);
  }
  return plan.extents.size() == 3 && asIntegerConstant(cx_.queries.context(), plan.extents[kLaneDigit]) == 2 &&
         plan.extents[kXDigit] == plan.extents[kYDigit];
}

std::optional<std::map<std::size_t, std::size_t>>
Reader::frame(const GateProduct &product, const TranslationsOfPauliMembers &plan, bool pinned) const {
  const ConsecutiveQubitPosition &firstGatePosition = product.gates.front().at;
  std::map<std::size_t, std::size_t> star;
  std::set<std::size_t> onto;
  std::size_t at = 0;
  for (std::size_t k = pinned ? kLaneDigit + 1 : 0; k < head_.digits.size(); ++k) {
    const std::size_t slot = firstGatePosition.digits[at++].slot;
    const auto own = std::ranges::find_if(product.slots, [&](const IndexSlot &s) { return s.id == slot; });
    if (own == product.slots.end() || !(own->extent == plan.extents[k]) ||
        !star.emplace(slot, head_.digits[k].slot).second || !onto.insert(head_.digits[k].slot).second) {
      return std::nullopt;
    }
  }
  return star;
}

std::optional<std::vector<std::int64_t>> Reader::offsets(const ConsecutiveQubitPosition &position,
                                                         const std::map<std::size_t, std::size_t> &star,
                                                         const IndexAssignment &inner, bool pinned) const {
  std::vector<std::int64_t> out(head_.digits.size(), 0);
  std::size_t at = 0;
  for (std::size_t k = pinned ? kLaneDigit + 1 : 0; k < head_.digits.size(); ++k) {
    if (at >= position.digits.size()) {
      return std::nullopt;
    }
    const AnchorDigit &d = position.digits[at++];
    const auto mapped = star.find(d.slot);
    const bool lane = k == kLaneDigit;
    const std::optional<std::int64_t> shift = lane && d.shift.kind == ShiftKind::constant
                                                  ? laneParity(cx_.queries.context(), d.shift.constant)
                                                  : shiftIfKnownAt(cx_.queries.context(), d.shift, inner);
    if (mapped == star.end() || mapped->second != head_.digits[k].slot || !shift) {
      return std::nullopt;
    }
    out[k] = lane ? (*shift % 2 == 0 ? 0 : 1) : *shift; // a table's lane by its parity too
  }
  if (at != position.digits.size() || (!pinned && !(position.base == head_.base))) {
    return std::nullopt;
  }
  return out;
}

mlir::FailureOr<bool> Reader::member(const GateProduct &product, const std::map<std::size_t, std::size_t> &star,
                                     const IndexAssignment &inner, bool pinned, TranslationsOfPauliMembers &plan) {
  std::vector<StarSite> sitesOf;
  std::optional<std::int64_t> headLane;
  for (const GateWithEarlierQubitSign &signedGate : product.gates) {
    std::optional<std::vector<std::int64_t>> fromHead = offsets(signedGate.at, star, inner, pinned);
    if (!fromHead) {
      return false;
    }
    std::int64_t laneOf = (*fromHead)[kLaneDigit];
    if (pinned) { // the lane from the base: 0, or L² (a lane's step)
      const mlir::FailureOr<math::PolyId> diff =
          cx_.queries.answered(cx_.queries.context().sub(signedGate.at.base, head_.base));
      const mlir::FailureOr<math::PolyId> lane1 =
          mlir::failed(diff) ? diff : cx_.queries.answered(cx_.queries.context().sub(*diff, laneWeight_));
      MARBLE_CHECK_OK(lane1);
      if (asIntegerConstant(cx_.queries.context(), *diff) == 0) {
        laneOf = 0;
      } else if (asIntegerConstant(cx_.queries.context(), *lane1) == 0) {
        laneOf = 1;
      } else {
        return false; // the product's lanes are not the site's two
      }
    }
    if (!headLane) {
      headLane = laneOf;
    }
    const StarSite site{.dx = (*fromHead)[kXDigit],
                        .dy = (*fromHead)[kYDigit],
                        .lane = (((laneOf - *headLane) % 2) + 2) % 2,
                        .isY = signedGate.gate == XOrY::y};
    if (site.dx < -1 || site.dx >= kWindow - 1 || site.dy < -1 || site.dy >= kWindow - 1) {
      return false; // past the window [x − 1, x + 2]
    }
    sitesOf.push_back(site);
  }
  // a pinned product must be the lanes' symmetric product: its gates' lanes both, the same operator at each
  // (Z(↑)Z(↓) = Z(↓)Z(↑), each Z two gates, so they commute and the product may start at either lane)
  if (pinned) {
    const std::size_t half = sitesOf.size() / 2;
    bool symmetric = sitesOf.size() % 2 == 0 && half % 2 == 0;
    for (std::size_t k = 0; symmetric && k < half; ++k) {
      symmetric = sitesOf[k].dx == sitesOf[k + half].dx && sitesOf[k].dy == sitesOf[k + half].dy &&
                  sitesOf[k].isY == sitesOf[k + half].isY && sitesOf[k].lane == 0 && sitesOf[k + half].lane != 0;
    }
    if (!symmetric) {
      return false;
    }
  }
  if (sitesOf.front().dx != 0 || sitesOf.front().dy != 0 || sitesOf.front().lane != 0) {
    return false; // the head's own gate first
  }
  sitesOf.erase(sitesOf.begin());
  // The member i·c·share·R made Hermitian (P = phase·R, phase i where k(k − 1)/2 is odd), share being the even split
  // between the two lanes (1/2) for a pinned product. Its weight must be real at the consts, which have one value for
  // the whole compilation (as for the weight's sign).
  const std::size_t k = sitesOf.size();
  const XId phase = (k * (k - 1) / 2) % 2 == 0 ? n(1) : x_.imag();
  const XId share = pinned ? x_.quotient(n(1), n(2)) : n(1);
  const XId r = x_.quotient(x_.mul(std::vector<XId>{x_.imag(), product.coef, share}), phase);
  const std::expected<XId, math::Error> at = x_.at(r, cx_.fixed);
  if (!at || x_.is_real(*at) != math::Truth::yes || plan.sites.size() == kMostMembers) {
    return false;
  }
  const std::expected<XId, math::Error> real = x_.real_form(r);
  plan.sites.push_back(std::move(sitesOf));
  plan.weights.push_back(real ? *real : r);
  return true;
}

mlir::FailureOr<std::optional<TranslationsOfPauliMembers>> Reader::read(const std::vector<GateProduct> &products) {
  // the head: the X whose position has the most digits, its tuple (lane, x, y), its modes from qubit 0 (the
  // earlier-qubit signs below them its own)
  const auto widest = std::ranges::max_element(
      products, {}, [](const GateProduct &product) { return product.gates.front().at.digits.size(); });
  head_ = widest->gates.front().at;
  TranslationsOfPauliMembers plan;
  if (asIntegerConstant(cx_.queries.context(), head_.base) != 0 || !tuple(*widest, plan)) {
    return Out();
  }
  const mlir::FailureOr<math::PolyId> squared =
      cx_.queries.answered(cx_.queries.context().mul(plan.extents[kXDigit], plan.extents[kYDigit]));
  MARBLE_CHECK_OK(squared);
  laneWeight_ = *squared;
  for (const GateProduct &product : products) {
    const std::size_t digits = product.gates.front().at.digits.size();
    const bool pinned = digits + 1 == head_.digits.size(); // a product over the sites alone: split between the lanes
    std::optional<std::map<std::size_t, std::size_t>> star =
        digits == head_.digits.size() || pinned ? frame(product, plan, pinned) : std::nullopt;
    if (!star) {
      return Out();
    }
    // the inner indices' values: their extents constants, their combinations within the members the window holds
    std::vector<IndexSlot> innerSlots;
    std::ranges::copy_if(product.slots, std::back_inserter(innerSlots),
                         [&](const IndexSlot &s) { return !star->contains(s.id); });
    const std::optional<std::vector<IndexAssignment>> combinations =
        assignmentsOfIndicesIfWithinLimit(cx_.queries.context(), innerSlots, kMostMembers);
    if (!combinations) {
      return Out();
    }
    for (const IndexAssignment &inner : *combinations) {
      mlir::FailureOr<bool> made = member(product, *star, inner, pinned, plan);
      if (mlir::failed(made) || !*made) {
        return mlir::failed(made) ? mlir::FailureOr<Out>(mlir::failure()) : Out();
      }
    }
  }
  return Out(std::move(plan));
}

} // namespace

mlir::FailureOr<std::optional<TranslationsOfPauliMembers>>
readMembersInCommonFrame(MatchContext &cx, const std::vector<GateProduct> &products) {
  return Reader(cx).read(products);
}

} // namespace marble::construct
