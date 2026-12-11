// The permute–act–unpermute network as one list of involutive steps (the group trees with their frozen-chain toggles,
// the root network, the lanes' exchange), so the list applied in reverse undoes it. Its counts are in StarsLemma.cpp.

#include <bit>
#include <ranges>

#include "Construct/StarsNetwork.h"
#include <format>

namespace marble::construct {

using circuit::Control;
using circuit::Qubit;

namespace {

// The rows of `column` that hold targets.
std::vector<std::uint64_t> rowsOf(const std::vector<Site> &targets, std::uint64_t column) {
  std::vector<std::uint64_t> rows;
  for (const Site &t : targets) {
    if (t.x == column && !std::ranges::contains(rows, t.y)) {
      rows.push_back(t.y);
    }
  }
  return rows;
}

} // namespace

std::expected<StarsNetwork, math::Error> StarsNetwork::forSide(std::uint64_t side, std::vector<Site> targets) {
  if (!std::has_single_bit(side) || side < static_cast<std::uint64_t>(kWindow)) {
    return math::internal_error(
        std::format("A star network needs a power-of-two side of at least {}, received {}", kWindow, side));
  }
  return StarsNetwork(side, std::move(targets));
}

StarsNetwork::StarsNetwork(std::uint64_t L, std::vector<Site> targets) : L_(L), targets_(std::move(targets)) {
  m_ = static_cast<unsigned>(std::bit_width(L) - 1) - 2;
  build();
}

std::vector<StarsNetwork::Step> StarsNetwork::rootSteps(const std::vector<Site> &targets) {
  std::vector<Step> steps;
  const auto exchange = [&](Site a, Site b, int axis, unsigned bit, bool value) {
    steps.push_back(Step{.kind = Kind::exchange, .a = a, .b = b, .axis = axis, .bit = bit, .value = value});
  };
  // a rotation by (z0 − 1) mod 4 toward the lower index: bit 0 is ¬z0₀, bit 1 is ¬(z0₀ ⊕ z0₁), the parity put in z0₁
  // by a CNOT around it
  const auto rotate = [&](int axis, const std::function<Site(std::uint64_t)> &at) {
    for (const auto &[a, c] : {std::pair{0, 1}, std::pair{1, 2}, std::pair{2, 3}}) {
      exchange(at(a), at(c), axis, 0, false);
    }
    for (const auto &[a, c] : {std::pair{0, 2}, std::pair{1, 3}}) {
      exchange(at(a), at(c), axis, 1, false);
    }
  };
  steps.push_back(Step{.kind = Kind::cnot, .axis = 0});
  for (std::uint64_t j = 0; j < 4; ++j) {
    rotate(0, [&](std::uint64_t i) { return Site{.x = i, .y = j}; });
  }
  steps.push_back(Step{.kind = Kind::cnot, .axis = 0});
  for (std::uint64_t c = 0; c < 4; ++c) {
    const std::vector<std::uint64_t> rows = rowsOf(targets, c);
    const auto at = [&](std::uint64_t r) { return Site{.x = c, .y = r}; };
    if (rows.empty()) {
      continue;
    }
    if (rows == std::vector<std::uint64_t>{1}) { // row y0 to row 1: (1, 0), (3, 2) under ¬y0₀, then (1, 3) under y0₁
      exchange(at(1), at(0), 1, 0, false);
      exchange(at(3), at(2), 1, 0, false);
      exchange(at(1), at(3), 1, 1, true);
      continue;
    }
    steps.push_back(Step{.kind = Kind::cnot, .axis = 1});
    rotate(1, at);
    steps.push_back(Step{.kind = Kind::cnot, .axis = 1});
  }
  for (const Site &t : targets) { // the lanes, where the lane is 1
    steps.push_back(Step{.kind = Kind::laneExchange, .a = t});
  }
  return steps;
}

void StarsNetwork::build() {
  const std::uint64_t q = L_ / 4;
  const std::uint64_t leaves = q * q;
  const auto move = [&](int axis, int group) {
    const auto at = std::ranges::find(kMoving, group);
    if (m_ > 0 && at != kMoving.end()) {
      steps_.push_back(
          Step{.kind = Kind::move, .axis = axis, .toggle = static_cast<std::size_t>(at - kMoving.begin())});
    }
  };
  // the trees, X moved for each gx and Y for each gy inside it
  for (const int gx : kGroups) {
    move(0, gx);
    for (const int gy : kGroups) {
      move(1, gy);
      const auto leaf = [&](std::uint64_t a) {
        return Site{.x = (4 * (a % q)) + static_cast<std::uint64_t>(gx),
                    .y = (4 * (a / q)) + static_cast<std::uint64_t>(gy)};
      };
      for (unsigned t = 0; t < 2 * m_; ++t) { // the address's bit t: X's bit t, or Y's bit t − m
        for (std::uint64_t v = 0; v < leaves; v += std::uint64_t{2} << t) {
          steps_.push_back(Step{.kind = Kind::exchange,
                                .a = leaf(v),
                                .b = leaf(v + (std::uint64_t{1} << t)),
                                .axis = t < m_ ? 0 : 1,
                                .bit = 2 + (t < m_ ? t : t - m_),
                                .value = true});
        }
      }
      move(1, gy);
    }
    move(0, gx);
  }
  const std::vector<Step> root = rootSteps(targets_);
  steps_.insert(steps_.end(), root.begin(), root.end());
}

// q_i ↔ q_j with the sign (−1)^(c·[q_i q_j + (q_i ⊕ q_j)·Σ_{between} q_k]): CNOT q_j → q_i; ω = c·q_i; CZ(c, q_j),
// CZ(q_j, ω) and CZ(ω, q_k) for each mode between; CNOT ω → q_j; ω closed (it is still c·q_i); CNOT q_j → q_i
void StarsNetwork::transposition(circuit::CircuitBuilder &b, const TorusRegisters &regs, Control c, std::uint64_t i,
                                 std::uint64_t j) {
  const Qubit qi = regs.modes[i];
  const Qubit qj = regs.modes[j];
  const Control onJ{.qubit = qj, .value = true};
  b.x(qi, {onJ});
  const mlir::Value w = b.temporary(1);
  const Qubit omega{.reg = w, .bit = 0};
  const Control onI{.qubit = qi, .value = true};
  b.andGate(omega, c, onI);
  b.z(qj, {c});
  b.z(omega, {onJ});
  const Control onOmega{.qubit = omega, .value = true};
  for (std::uint64_t k = std::min(i, j) + 1; k < std::max(i, j); ++k) {
    b.z(regs.modes[k], {onOmega});
  }
  b.x(qj, {onOmega});
  b.unand(omega, c, onI);
  b.free(w);
  b.x(qi, {onJ});
}

void StarsNetwork::apply(circuit::CircuitBuilder &b, const TorusRegisters &regs, const Step &s) {
  const llvm::ArrayRef<Qubit> axis = s.axis == 0 ? regs.x : regs.y;
  switch (s.kind) {
  case Kind::exchange: {
    const Control c{.qubit = axis[s.bit], .value = s.value};
    for (std::uint64_t lane = 0; lane < 2; ++lane) {
      transposition(b, regs, c, regs.mode(lane, s.a.x, s.a.y), regs.mode(lane, s.b.x, s.b.y));
    }
    return;
  }
  case Kind::laneExchange:
    transposition(b, regs, Control{.qubit = regs.lane, .value = true}, regs.mode(0, s.a.x, s.a.y),
                  regs.mode(1, s.a.x, s.a.y));
    return;
  case Kind::cnot: // the low bits' parity into bit 1, and back
    b.x(axis[1], {Control{.qubit = axis[0], .value = true}});
    return;
  case Kind::move: { // the field moved by its group's step: CNOT γ_k → f_k
    const std::vector<Qubit> &gamma = chains_[static_cast<std::size_t>(s.axis)][s.toggle];
    for (unsigned k = 0; k < m_; ++k) {
      b.x(axis[2 + k], {Control{.qubit = gamma[k], .value = true}});
    }
    return;
  }
  }
}

// each axis: r3 = [z0 = 0] and r1 = [z0 = 3] by an AND each, r0 = bit 1 of z0; the chains γ_k = γ_{k−1}·f_{k−1} up,
// γ_{k−1}·¬f_{k−1} down
void StarsNetwork::openChains(circuit::CircuitBuilder &b, const TorusRegisters &regs) {
  chains_.assign(2, std::vector<std::vector<Qubit>>(3));
  opened_.clear();
  if (m_ == 0) {
    return;
  }
  const auto andInto = [&](Control a, Control c) {
    const mlir::Value reg = b.temporary(1);
    const Qubit t{.reg = reg, .bit = 0};
    b.andGate(t, a, c);
    opened_.push_back(Opened{.target = t, .a = a, .b = c, .reg = reg});
    return t;
  };
  for (std::size_t axis = 0; axis < 2; ++axis) {
    const llvm::ArrayRef<Qubit> z = axis == 0 ? regs.x : regs.y;
    const Qubit r3 = andInto(Control{.qubit = z[0], .value = false}, Control{.qubit = z[1], .value = false});
    const Qubit r1 = andInto(Control{.qubit = z[0], .value = true}, Control{.qubit = z[1], .value = true});
    const std::array<std::pair<Qubit, bool>, 3> starts{std::pair{r3, false}, std::pair{r1, true},
                                                       std::pair{z[1], true}};
    for (std::size_t g = 0; g < 3; ++g) {
      std::vector<Qubit> &gamma = chains_[axis][g];
      gamma.push_back(starts[g].first);
      for (unsigned k = 1; k < m_; ++k) {
        gamma.push_back(andInto(Control{.qubit = gamma.back(), .value = true},
                                Control{.qubit = z[2 + k - 1], .value = starts[g].second}));
      }
    }
  }
}

void StarsNetwork::closeChains(circuit::CircuitBuilder &b) {
  for (const Opened &o : std::views::reverse(opened_)) {
    b.unand(o.target, o.a, o.b);
    b.free(o.reg);
  }
  opened_.clear();
}

void StarsNetwork::forward(circuit::CircuitBuilder &b, const TorusRegisters &regs) {
  openChains(b, regs);
  for (const Step &s : steps_) {
    apply(b, regs, s);
  }
}

void StarsNetwork::backward(circuit::CircuitBuilder &b, const TorusRegisters &regs) {
  for (const Step &s : std::views::reverse(steps_)) {
    apply(b, regs, s);
  }
  closeChains(b);
}

} // namespace marble::construct
