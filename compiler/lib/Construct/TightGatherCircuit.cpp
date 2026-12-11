// The tight gather (Gather.h's tightGather). Per dimension d, the node's flags lo = [x_d ≥ 1] and hi = [x_d ≥ m_d] are
// computed from x_d, b_d is (un)prepared under them (|1⟩ at hi by an X, (|0⟩ + |1⟩)/√2 inside by an H under lo and
// not hi, |0⟩ at the start), and the flags are uncomputed, all while x_d is on its register. Forward: b_d added into
// e_d (e_d + b_d is x_d), then b_d un-prepared: ⟨0|P_x†|b⟩ = 1/√μ_x for every (e, b) of the mesh, μ_x the node's
// element count, since b_d is 0 at x_d = 0 and 1 at x_d = m_d. The mirror: b_d prepared on a fresh qubit, then
// subtracted from x_d (never below 0: b_d = 1 only where x_d ≥ 1); its nodes are m_d + 1 exactly (a node past m_d
// would reach the padding row x_d − 1 ≥ m_d), so that every corner prepared is one of an element of the mesh and no
// padding flag is needed.

#include "Construct/TightGatherCircuit.h"
#include "marble/Support/Check.h"

#include "Construct/Arithmetic.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::construct {
namespace {

using circuit::Control;
using circuit::Qubit;
using math::Integer;
using math::Rational;
using math::XId;

// b_d's state at the node from |0⟩, or back to |0⟩: its own inverse (an X and an H under exclusive controls).
void corner(circuit::CircuitBuilder &b, Qubit bd, Qubit lo, Qubit hi) {
  {
    const circuit::CircuitBuilder::Controlled under(b, {Control{.qubit = hi, .value = true}});
    b.x(bd);
  }
  const circuit::CircuitBuilder::Controlled under(
      b, {Control{.qubit = lo, .value = true}, Control{.qubit = hi, .value = false}});
  b.h(bd);
}

} // namespace

mlir::LogicalResult writeRegisterCircuit(const TightGatherCircuit &d, LowerContext &lx, llvm::ArrayRef<Qubit> in,
                                         llvm::ArrayRef<Qubit> out) {
  circuit::CircuitBuilder &b = lx.builder;
  std::optional<std::vector<Integer>> wide = extentsAt(lx, d.wide);
  std::optional<std::vector<Integer>> narrow = extentsAt(lx, d.narrow);
  if (!wide || !narrow) {
    return mlir::failure();
  }
  const std::size_t dims = d.widths.size();
  std::vector<unsigned> widths;
  for (const XId w : d.widths) {
    MARBLE_CHECK(at, indexAt(lx, w, "a tight gather"));
    widths.push_back(static_cast<unsigned>(*at));
  }
  std::vector<std::vector<Qubit>> x; // the nodes' components, on their working registers
  std::vector<Qubit> bits;
  if (!d.mirror) {
    paddingFlags(lx, in, *wide);
    std::vector<std::vector<Qubit>> parts = components(in, *wide);
    bits = parts.back();
    parts.pop_back();
    x = std::move(parts);
  } else {
    paddingFlags(lx, in, *narrow);
    x = components(in, *narrow);
    bits = circuit::CircuitBuilder::qubits(b.alloc(static_cast<unsigned>(dims)));
  }
  for (std::size_t k = 0; k < dims; ++k) {
    if (widths[k] > x[k].size()) { // the sum's high bits (forward), |0⟩
      const std::vector<Qubit> high =
          circuit::CircuitBuilder::qubits(b.alloc(widths[k] - static_cast<unsigned>(x[k].size())));
      x[k].insert(x[k].end(), high.begin(), high.end());
    }
  }
  const auto step = [&](std::size_t k) { // e_d + b_d (forward) or x_d − b_d (mirror)
    const circuit::CircuitBuilder::Controlled under(b, {Control{.qubit = bits[k], .value = true}});
    const Integer size = math::power2(x[k].size());
    circuit::addConstant(b, x[k], d.mirror ? size - Integer(1) : Integer(1));
  };
  if (!d.mirror) {
    for (std::size_t k = 0; k < dims; ++k) {
      step(k);
    }
  }
  const mlir::Value held = b.alloc(static_cast<unsigned>(2 * dims));
  const std::vector<Qubit> flags = circuit::CircuitBuilder::qubits(held);
  const auto compare = [&] { // computed, or |0⟩ again: the identity, which the corners read in between
    const circuit::CircuitBuilder::Uncontrolled none(b);
    for (std::size_t k = 0; k < dims; ++k) {
      endFlags(b, x[k], (*wide)[k], flags[2 * k], flags[2 * k + 1]);
    }
  };
  compare();
  for (std::size_t k = 0; k < dims; ++k) {
    corner(b, bits[k], flags[2 * k], flags[2 * k + 1]);
  }
  compare();
  b.postselect(held);
  std::vector<Qubit> result; // the output register: the last component lowest
  if (!d.mirror) {
    for (std::size_t k = dims; k-- > 0;) {
      result.insert(result.end(), x[k].begin(),
                    x[k].begin() + static_cast<std::ptrdiff_t>(math::register_width((*narrow)[k])));
    }
  } else {
    for (std::size_t k = 0; k < dims; ++k) {
      step(k);
    }
    result = bits; // b the low component, e above it
    for (std::size_t k = dims; k-- > 0;) {
      result.insert(result.end(), x[k].begin(),
                    x[k].begin() + static_cast<std::ptrdiff_t>(math::register_width((*wide)[k])));
    }
  }
  transfer(b, result, out);
  return mlir::success();
}

// The lemma: the padding flags of the input, per dimension the adder under b_d, the end flags (computed and
// uncomputed), b_d's X and H, the fresh qubits (the sum's high bits, the flags, the mirror's b) and the swaps onto
// `out`.
mlir::FailureOr<declaration::RegisterCircuitPrice> priceRegisterCircuit(const TightGatherCircuit &data,
                                                                        MatchContext &match) {
  auto &x = match.exact;
  const auto &wide = data.wideExtents;
  const auto &narrow = data.narrowExtents;
  const auto &narrowWidths = data.widths;
  const std::size_t dims = data.widths.size();
  const XId zero = x.number(Rational(0));
  const XId one = x.number(Rational(1));
  const XId two = x.number(Rational(2));
  std::vector<XId> wideWidths;
  wideWidths.reserve(dims);
  for (std::size_t k = 0; k < dims; ++k) {
    wideWidths.push_back(x.width(x.size(wide[k])));
  }
  const XId bitsWidth = x.number(Rational(static_cast<std::int64_t>(dims)));
  const XId wideTotal = x.add(x.add(wideWidths), bitsWidth);
  select::Inventory inventory{.width = x.max(wideTotal, x.add(narrowWidths)), .ancillas = zero, .temporaries = zero};
  paddingLemma(x, llvm::ArrayRef<math::PolyId>(data.mirror ? narrow : wide), inventory);
  std::vector<XId> peaks{inventory.temporaries};
  std::vector<XId> fresh{zero};
  for (std::size_t k = 0; k < dims; ++k) {
    select::Inventory a{.width = zero, .ancillas = zero, .temporaries = zero};
    const XId step = data.mirror ? x.sub(x.pow(two, narrowWidths[k]), one) : one;
    peaks.push_back(adderLemma(x, narrowWidths[k], step, one, a));
    const select::Inventory under = select::controlled(a, 1);
    inventory.groups.insert(inventory.groups.end(), under.groups.begin(), under.groups.end());
    inventory.ancillas = x.add(inventory.ancillas, a.ancillas);
    peaks.push_back(endFlagsLemma(x, narrowWidths[k], x.size(wide[k]), inventory));
    // b_d's corner: an X under hi, an H under lo and not hi
    inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::x, .controls = 1, .count = one});
    inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::h, .controls = 2, .count = one});
    fresh.push_back(data.mirror ? zero : x.max(zero, x.sub(narrowWidths[k], wideWidths[k]))); // the sum's high bits
  }
  fresh.push_back(x.number(Rational(static_cast<std::int64_t>(2 * dims)))); // the flags
  fresh.push_back(data.mirror ? bitsWidth : zero);                          // the mirror's b, fresh
  fresh.push_back(inventory.ancillas);
  inventory.ancillas = x.add(fresh);
  inventory.temporaries = x.max(peaks);
  // the result moved onto `out` by swaps: forward x's bits onto `in`'s lowest; the mirror (b, e) onto `out`
  inventory.groups.push_back(
      select::GateGroup{.kind = select::GateKind::swap,
                        .count = data.mirror ? x.add(bitsWidth, x.add(wideWidths)) : x.add(narrowWidths)});
  return declaration::RegisterCircuitPrice{.inventory = std::move(inventory), .claim = select::CountBound{}};
}

// Corner z's offset bits (bit d dimension d's, T_d[z] each 0 or 1, z itself where there is one dimension of two
// corners), every corner of the box {0,1}^D once; none otherwise.
std::optional<std::vector<std::size_t>> cornerBits(const marble::declaration::OffsetCoordinates &g) {
  const std::size_t dims = g.dims.size();
  // With more than one dimension, the corner index includes 2. An offset equal to that index cannot
  // encode a bit. Every remaining table has one stored entry per corner.
  if (dims > 1 && llvm::any_of(g.dims, [](const marble::declaration::OffsetCoordinate &dim) { return !dim.tabled; }))
    return std::nullopt;
  const std::size_t c = std::size_t{1} << dims;
  std::vector<std::size_t> bits;
  std::vector<bool> seen(c, false);
  for (std::size_t z = 0; z < c; ++z) {
    std::size_t v = 0;
    for (std::size_t k = 0; k < dims; ++k) {
      const math::Integer t = g.dims[k].tabled ? g.dims[k].offsets[z] : math::Integer(static_cast<std::int64_t>(z));
      if (t != math::Integer(0) && t != math::Integer(1)) {
        return std::nullopt;
      }
      v |= static_cast<std::size_t>(t == math::Integer(1)) << k;
    }
    if (seen[v]) {
      return std::nullopt;
    }
    seen[v] = true;
    bits.push_back(v);
  }
  return bits;
}

} // namespace marble::construct
