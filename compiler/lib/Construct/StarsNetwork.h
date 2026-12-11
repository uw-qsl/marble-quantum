#pragma once

// Permute–act–unpermute on a two-dimensional torus of sites (Stars.h): the steps that bring the star's window, the
// 4 × 4 sites [x − 1, x + 2] × [y − 1, y + 2] of the anchor (x, y), onto the fixed sites [0, 4)² and its targets into
// place (the anchor at (1, 1)). Each step is an involution (a controlled site exchange, a field's move, a CNOT), so
// the inverse is the steps reversed. The sites are blocks of two modes, the lanes; a site exchange is a controlled
// fermionic transposition on each lane.
//
// - Group trees (gx, gy) = (x mod 4, y mod 4), leaves (4X + gx, 4Y + gy), leaf a = X + Q·Y (Q = L/4): layer t exchanges
//   leaf v (its t + 1 lowest bits 0) with v + 2^t under the address's bit t, so that leaf a ends at the root, the site
//   (gx, gy). The address is the window's member of the group, (X + d(gx, x0), Y + d(gy, y0)) mod Q: the anchor's high
//   bits, moved in place by frozen-chain toggles (each step's carry chain computed once from the field: up by
//   [x0 = 3] for the group 1 and by bit 1 of x0 for the group 0, down by [x0 = 0] for the group 3).
// - The root network: every row of [0, 4)² rotated toward the lower index by (x0 − 1) mod 4, then each column holding
//   targets rotated likewise by (y0 − 1) mod 4, or, holding only the anchor's row, that row brought there by three
//   exchanges. Its controls are affine in the anchor's bits: CNOTs only.
// - The lanes: where the lane is 1, the two modes of each target site exchanged.

#include <array>
#include <functional>
#include <vector>

#include "marble/Circuit/Builder.h"

namespace marble::construct {

// The window's side: a star's sites [x − 1, x + 2] × [y − 1, y + 2], the four groups of x mod 4.
inline constexpr std::int64_t kWindow = 4;

// A site of the torus: (column, row).
struct Site {
  std::uint64_t x = 0;
  std::uint64_t y = 0;
  friend bool operator==(const Site &, const Site &) = default;
};

// The torus's registers at lowering: the modes (mode(lane, x, y) a qubit of the system), the anchor's x and y
// registers (little-endian, log₂ L qubits each) and its lane qubit.
struct TorusRegisters {
  llvm::ArrayRef<circuit::Qubit> modes;
  llvm::ArrayRef<circuit::Qubit> x;
  llvm::ArrayRef<circuit::Qubit> y;
  circuit::Qubit lane;
  std::function<std::uint64_t(std::uint64_t, std::uint64_t, std::uint64_t)> mode; // (lane, x, y) → mode
};

class StarsNetwork {
public:
  // L sites a side (a power of 2, at least 4); `targets` the sites the local action reads (the anchor's at (1, 1)).
  static std::expected<StarsNetwork, math::Error> forSide(std::uint64_t side, std::vector<Site> targets);

  // forward opens the chains and brings the window into place; backward undoes the steps and closes the chains.
  // Neither takes the controls in force: where the star's action does not run, the network and its inverse cancel.
  void forward(circuit::CircuitBuilder &b, const TorusRegisters &regs);
  void backward(circuit::CircuitBuilder &b, const TorusRegisters &regs);

  // The lemma's counts, at any L = 2^b ≥ 4: one direction's site exchanges of the root network (20 for the rows, 5 or 3
  // a column holding targets; the trees' are L² − 16), each two lane transpositions, one AND each; the chains' ANDs,
  // for the whole U (opened once, closed by measurement); one direction's Cliffords: the transpositions' CNOTs and CZs
  // (5 each, one more CZ for each mode between), the moves' CNOTs and the root network's parity CNOTs.
  static std::uint64_t rootExchanges(const std::vector<Site> &targets);
  // one direction's trees' site exchanges: each group's (L/4)² − 1, L² − 16 in all
  static math::XId treeExchanges(math::ExactExprs &x, math::XId L);
  static math::XId chainAnds(math::ExactExprs &x, math::XId L);
  static math::XId cliffords(math::ExactExprs &x, math::XId L, const std::vector<Site> &targets);

private:
  StarsNetwork(std::uint64_t side, std::vector<Site> targets);
  // The trees' order (the toggles' nesting). The group g's member of the window [z − 1, z + 2] is the group index of z
  // moved by −[z0 = 0] for g = 3, 0 for g = 2, +[z0 = 3] for g = 1, +[z0 ≥ 2] for g = 0.
  static constexpr std::array<int, kWindow> kGroups{3, 2, 1, 0};
  // the groups whose member moves (the group 2's does not), in their chains' order (openChains)
  static constexpr std::array<int, 3> kMoving{3, 1, 0};
  // a transposition's CNOTs and CZs, beside the CZs on the modes between (transposition)
  static constexpr std::int64_t kTransposition = 5;

  enum class Kind : std::uint8_t { exchange, laneExchange, move, cnot };
  struct Step {
    Kind kind = Kind::exchange;
    Site a;
    Site b;
    // the control: an address bit (axis 0 x, 1 y; bit), the anchor's low bits, or the lane
    int axis = 0;
    unsigned bit = 0;
    bool value = true;
    std::size_t toggle = 0; // a move: its group's toggle, the index of its chains (kMoving's order)
  };
  // the root network's and the lanes' steps, the same at every L
  static std::vector<Step> rootSteps(const std::vector<Site> &targets);
  void build();
  void apply(circuit::CircuitBuilder &b, const TorusRegisters &regs, const Step &s);
  static void transposition(circuit::CircuitBuilder &b, const TorusRegisters &regs, circuit::Control c, std::uint64_t i,
                            std::uint64_t j);
  void openChains(circuit::CircuitBuilder &b, const TorusRegisters &regs);
  void closeChains(circuit::CircuitBuilder &b);

  std::uint64_t L_;
  unsigned m_ = 0; // the fields' bits: log₂ L − 2
  std::vector<Site> targets_;
  std::vector<Step> steps_;
  // each axis's chains: for the groups 3, 1, 0, the qubits γ_0 … γ_{m−1} (γ_0 of the group 0 is bit 1 of x0)
  std::vector<std::vector<std::vector<circuit::Qubit>>> chains_; // [axis][3, 1, 0]
  struct Opened {
    circuit::Qubit target;
    circuit::Control a;
    circuit::Control b;
    mlir::Value reg;
  };
  std::vector<Opened> opened_; // the ANDs the chains opened, in order
};

} // namespace marble::construct
