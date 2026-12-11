// The reduction by minors' independent replay in ball arithmetic (DenseReplay.h).

#include "Construct/DenseReplay.h"

#include <algorithm>
#include <bit>
#include <format>
#include <map>
#include <numeric>
#include <ranges>
#include <utility>
#include <vector>

namespace marble::construct {

using math::Quadratic;
using math::QuadraticField;
using math::Rational;
using math::RealBall;
using math::XId;

namespace {

// The precision at which the replay certifies to 2^−kCertifiedBits. The balls' radii are at most Π_j √(m − j)·16·(the
// rotations, at most m·(n + 1), plus three for the start). A ball's radius grows by the absolute values of the
// rotations, and column j's chain on consecutive slots (relabelings, moves and sign fixes are signed permutations
// there) multiplies each entry by one path's product alone, so by its row's ℓ1 norm, at most √(m − j) (a unit row of
// m − j entries). A rotation adds at most 16 units of the precision to an entry: five roundings and its cosine's and
// sine's own radii (a root's and a conversion's), at magnitudes at most √2, about 11 at worst. The start, V's entries
// k·√(s·t) from three conversions of a + b√δ (up to 10 units each, RealBall::of), a product, a root and a product,
// adds at most 48. One bit makes the bound strict and one covers `within`'s twice the radius.
long replayBits(std::uint64_t m, std::uint64_t n) {
  std::uint64_t growth = 1; // ⌈Σ_j log₂(m − j)/2⌉, each log₂ bounded by its bit width
  for (std::uint64_t j = 0; j < n; ++j) {
    growth += static_cast<std::uint64_t>(std::bit_width(m - j));
  }
  return MinorsReplay::kCertifiedBits + static_cast<long>((growth / 2) + std::bit_width(16 * ((m * (n + 1)) + 3)) + 2);
}

// c read by its nodes alone as a sum of rational multiples of products, each product keyed by its factors' nodes (a
// number under no factor): through sums and a number's scaling of a product or of a sum, so that 2·(π − arccos a)
// and 2·π − 2·arccos a read alike. No node is made and no work charged.
std::map<std::vector<std::uint32_t>, Rational> linearForm(const math::ExactExprs &x, XId c) {
  std::map<std::vector<std::uint32_t>, Rational> out;
  std::vector<std::pair<XId, Rational>> pending{{c, Rational(1)}};
  while (!pending.empty()) {
    const auto [t, scale] = pending.back();
    pending.pop_back();
    const math::ExactExprs::Node &n = x.node(t);
    if (n.op == math::XOp::number) {
      out[{}] = out[{}] + (scale * n.number);
    } else if (n.op == math::XOp::add && !x.shared_sum(t)) {
      for (const XId term : n.args) {
        pending.emplace_back(term, scale);
      }
    } else if (n.op == math::XOp::mul && !n.args.empty() && x.node(n.args[0]).op == math::XOp::number) {
      const Rational times = scale * x.node(n.args[0]).number;
      if (n.args.size() == 2) {
        pending.emplace_back(n.args[1], times); // one factor: read in turn (a sum is scaled term by term)
      } else {
        std::vector<std::uint32_t> key;
        for (const XId f : n.args | std::views::drop(1)) {
          key.push_back(f.value);
        }
        out[key] = out[key] + times;
      }
    } else {
      std::vector<std::uint32_t> key;
      if (n.op == math::XOp::mul) {
        for (const XId f : n.args) {
          key.push_back(f.value);
        }
      } else {
        key.push_back(t.value);
      }
      out[key] = out[key] + scale;
    }
  }
  std::erase_if(out, [](const auto &term) { return term.second.is_zero(); });
  return out;
}

// Whether a is −b as their linear forms read it: no node made, no work charged. False where the forms do not show it
// (it may still hold).
bool negatedByForm(const math::ExactExprs &x, XId a, XId b) {
  std::map<std::vector<std::uint32_t>, Rational> negated = linearForm(x, b);
  for (auto &term : negated) {
    term.second = Rational(0) - term.second;
  }
  return linearForm(x, a) == negated;
}

} // namespace

MinorsReplay::MinorsReplay(math::ExactExprs &x, const FieldColumns &v, std::uint64_t m)
    : x_(x), v_(v), m_(m), n_(v.cols.size()), bits_(replayBits(m, v.cols.size())) {}

RealBall MinorsReplay::ball(const Quadratic &q) const { return RealBall::of(q.a, q.b, v_.delta, bits_); }

std::expected<void, std::string> MinorsReplay::start() {
  rows_.assign(m_, std::vector<RealBall>(n_));
  for (std::uint64_t r = 0; r < m_; ++r) {
    for (std::uint64_t c = 0; c < n_; ++c) {
      const std::optional<RealBall> root =
          ball(v_.rows[r]).mul(ball(QuadraticField::of(v_.cols[c])), bits_).sqrt(bits_);
      if (!root.has_value()) {
        return std::unexpected("the reduction by minors' V has a scale whose ball is negative");
      }
      rows_[r][c] = ball(v_.k[r][c]).mul(*root, bits_);
    }
  }
  return {};
}

bool MinorsReplay::agrees(std::uint64_t r, std::uint64_t c, const RealBall &want) const {
  return rows_[r][c].sub(want, bits_).within(-kCertifiedBits);
}

void MinorsReplay::turn(std::uint64_t lo, std::uint64_t hi, const RealBall &c, const RealBall &s) {
  rotate(lo, hi, c, s);
  units_.emplace_back(c, s);
}

void MinorsReplay::rotate(std::uint64_t lo, std::uint64_t hi, const RealBall &c, const RealBall &s) {
  for (std::uint64_t col = 0; col < n_; ++col) {
    const RealBall l = rows_[lo][col];
    const RealBall h = rows_[hi][col];
    rows_[lo][col] = c.mul(l, bits_).sub(s.mul(h, bits_), bits_);
    rows_[hi][col] = s.mul(l, bits_).add(c.mul(h, bits_), bits_);
  }
}

bool MinorsReplay::onItsRow(std::uint64_t c) const {
  for (std::uint64_t r = 0; r < m_; ++r) {
    if (!agrees(r, c, RealBall::of(Rational(r == c ? 1 : 0), bits_))) {
      return false;
    }
  }
  return true;
}

std::expected<void, std::string> MinorsReplay::certifiedAll(std::string_view what) const {
  for (std::uint64_t c = 0; c < n_; ++c) {
    if (!onItsRow(c)) {
      return std::unexpected(std::format("the reduction by minors' replay of its {} leaves column {} "
                                         "past 2^-{} of its own row's",
                                         what, c, kCertifiedBits));
    }
  }
  return {};
}

std::optional<bool> MinorsReplay::sameAngle(XId theta, const RealBall &c, const RealBall &s) const {
  const std::optional<RealBall> angle = x_.real_ball(theta, bits_);
  if (!angle.has_value()) {
    return std::nullopt;
  }
  const auto [sine, cosine] = angle->mul_2exp(-1).sin_cos(bits_);
  return c.overlaps(cosine) && s.overlaps(sine);
}

std::expected<bool, std::string> MinorsReplay::placed(const Placed &program, const std::vector<Turn> &turns) {
  if (program.rotations.size() != turns.size() || units_.size() != turns.size()) {
    return std::unexpected("a placement's rotations are not its turns");
  }
  const auto d = static_cast<unsigned>(std::countr_zero(m_));
  const auto valid = [&](const std::vector<std::pair<unsigned, unsigned>> &list) {
    return std::ranges::all_of(
        list, [&](const auto &cnot) { return cnot.first != cnot.second && cnot.first < d && cnot.second < d; });
  };
  if (!valid(program.after) || !std::ranges::all_of(program.rotations, [&](const TwoLevel &r) {
        return valid(r.before) && r.bit < d && r.at < m_;
      })) {
    return std::unexpected("a placement has a CNOT or a rotation off its register");
  }
  if (std::expected<void, std::string> started = start(); !started.has_value()) {
    return std::unexpected(started.error());
  }
  std::vector<std::uint64_t> label(m_); // V's row r on the register's row label[r]
  std::ranges::iota(label, std::uint64_t{0});
  const auto cnots = [&](const std::vector<std::pair<unsigned, unsigned>> &list) {
    for (const auto &[control, target] : list) {
      const auto moved = [&](std::uint64_t r) { return r ^ (((r >> control) & 1U) << target); };
      std::vector<std::vector<RealBall>> next(m_);
      for (std::uint64_t r = 0; r < m_; ++r) {
        next[moved(r)] = std::move(rows_[r]);
      }
      rows_ = std::move(next);
      for (std::uint64_t &l : label) {
        l = moved(l);
      }
    }
  };
  for (std::size_t k = 0; k < turns.size(); ++k) {
    const TwoLevel &r = program.rotations[k];
    cnots(r.before);
    const std::uint64_t lo = r.at;
    const std::uint64_t hi = r.at | (std::uint64_t{1} << r.bit);
    const std::uint64_t first = label[turns[k].first];
    const std::uint64_t second = label[turns[k].second];
    if (((r.at >> r.bit) & 1U) != 0 || !((first == lo && second == hi) || (first == hi && second == lo))) {
      return std::unexpected(std::format("placed rotation {} is not on its turn's rows", k));
    }
    // The written angle is its turn's exactly: the same node where the turn's first row is the lower, else the turn's
    // exact negation (placeTurns's pair the other way round), so the turn's cosine and sine replayed below are the
    // written gate's; never compared through the angle's double. The negation is read from the forms first, so that
    // the check makes no node and charges no work; only a form that does not show it is negated in the arena.
    const XId turn = turns[k].angle;
    if (first == lo ? r.angle != turn : !negatedByForm(x_, r.angle, turn) && r.angle != x_.neg(turn)) {
      return std::unexpected(std::format("placed rotation {}'s angle is not its turn's", k));
    }
    const RealBall &c = units_[k].first;
    const RealBall s = first == lo ? units_[k].second : units_[k].second.neg();
    const std::optional<bool> same = sameAngle(r.angle, c, s);
    if (!same.has_value()) {
      return false;
    }
    if (!*same) {
      return std::unexpected(std::format("placed rotation {}'s angle is not its turn's", k));
    }
    rotate(lo, hi, c, s);
  }
  cnots(program.after);
  for (std::uint64_t r = 0; r < m_; ++r) {
    if (label[r] != r) {
      return std::unexpected("a placement's CNOTs do not multiply to the identity");
    }
  }
  if (std::expected<void, std::string> all = certifiedAll("placed program"); !all.has_value()) {
    return std::unexpected(all.error());
  }
  return true;
}

} // namespace marble::construct
