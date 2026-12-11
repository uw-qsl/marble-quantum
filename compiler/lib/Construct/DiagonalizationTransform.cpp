// R(V) of the diagonalization (Diagonalization.h): V the reversed quantum Fourier transform on each coordinate of the
// site register (stage q = 0 … b − 1: the controlled phases onto bit q from the bits below it, merged into one phase
// per mode, then H on bit q), as a fermionic Gaussian unitary on the Jordan–Wigner register. A phase diag(e^(iφ_m)) is
// the one-mode phases P(φ_m). H on mode-index bit j is, on every pair of modes (m0, m1 = m0 + 2^j), Z on m1 and then
// the Givens rotation by π/4 with the sign of the modes between them: CZ(w, m0)·G·CZ(w, m0), w the parity of those
// modes (an accumulator slid along the layer, a window of 2^j − 1 modes: two CNOTs a pair),
// G = CNOT(m1→m0)·CRy(π/2)(m0→m1)·CNOT(m1→m0). The inverse is the gates reversed with negated angles.

#include <algorithm>
#include <bit>

#include "Construct/Diagonalization.h"

namespace marble::construct {

using circuit::Control;
using circuit::Qubit;
using math::XId;

namespace {

class Writer {
public:
  Writer(circuit::CircuitBuilder &b, llvm::ArrayRef<Qubit> system, std::uint64_t side, Qubit parity)
      : b_(b), x_(b.exact()), sys_(system), side_(side), parity_(parity),
        bits_(static_cast<unsigned>(std::countr_zero(side))) {}

  void run(bool inverse);

private:
  // One stage's phases onto coordinate bit q (the coordinate's field starting at mode-index bit `low`).
  void phases(unsigned low, unsigned q, bool inverse);
  // H on mode-index bit j for every pair of modes.
  void layer(unsigned j, bool inverse);
  void pair(Qubit m0, Qubit m1, std::optional<Qubit> w, bool inverse);
  [[nodiscard]] XId quarterTurn() const {
    return x_.mul(x_.number(*math::Rational::fraction(math::Integer(1), math::Integer(4))), x_.pi());
  }

  circuit::CircuitBuilder &b_;
  math::ExactExprs &x_;
  llvm::ArrayRef<Qubit> sys_;
  std::uint64_t side_;
  Qubit parity_;
  unsigned bits_;
};

void Writer::pair(Qubit m0, Qubit m1, std::optional<Qubit> w, bool inverse) {
  const XId a = quarterTurn();
  const auto cnot = [&](Qubit c, Qubit t) { b_.x(t, {Control{.qubit = c, .value = true}}); };
  if (!inverse) {
    b_.z(m1);
  }
  if (w) {
    b_.z(m0, {Control{.qubit = *w, .value = true}});
  }
  cnot(m1, m0);
  cnot(m0, m1);
  b_.ry(m1, inverse ? a : x_.neg(a));
  cnot(m0, m1);
  b_.ry(m1, inverse ? x_.neg(a) : a);
  cnot(m1, m0);
  if (w) {
    b_.z(m0, {Control{.qubit = *w, .value = true}});
  }
  if (inverse) {
    b_.z(m1);
  }
}

void Writer::layer(unsigned j, bool inverse) {
  const std::uint64_t step = std::uint64_t{1} << j;
  const bool windowed = step > 1;
  const std::uint64_t n = sys_.size();
  const auto cnot = [&](std::uint64_t from) { b_.x(parity_, {Control{.qubit = sys_[from], .value = true}}); };
  for (std::uint64_t base = 0; base < n; base += 2 * step) {
    for (std::uint64_t q = base + 1; windowed && q < base + step; ++q) {
      cnot(q); // the window of the first pair: the modes strictly between
    }
    for (std::uint64_t r = 0; r < step; ++r) {
      pair(sys_[base + r], sys_[base + r + step], windowed ? std::optional(parity_) : std::nullopt, inverse);
      if (windowed && r + 1 < step) { // the window slides: m0 + 1 leaves, this pair's m1 enters
        cnot(base + r + 1);
        cnot(base + r + step);
      }
    }
    for (std::uint64_t r = 0; windowed && r + 1 < step; ++r) {
      cnot(base + r + step); // the window's modes out
    }
  }
}

void Writer::phases(unsigned low, unsigned q, bool inverse) {
  if (q == 0) {
    return;
  }
  for (std::uint64_t m = 0; m < sys_.size(); ++m) {
    const std::uint64_t field = (m >> low) & (side_ - 1);
    const std::uint64_t below = field & ((std::uint64_t{1} << q) - 1);
    if (((field >> q) & std::uint64_t{1}) == 0 || below == 0) {
      continue;
    }
    // 2π·below / 2^(q+1) = π·below / 2^q
    XId angle =
        x_.mul(x_.number(*math::Rational::fraction(math::Integer(static_cast<std::int64_t>(below)),
                                                   math::Integer(static_cast<std::int64_t>(std::uint64_t{1} << q)))),
               x_.pi());
    b_.phase(sys_[m], inverse ? x_.neg(angle) : angle);
  }
}

void Writer::run(bool inverse) {
  struct Item {
    bool layer = false;
    unsigned low = 0;
    unsigned q = 0;
  };
  std::vector<Item> items;
  for (const unsigned low : {0U, bits_}) { // the lower digit's coordinate, then the higher
    for (unsigned q = 0; q < bits_; ++q) {
      items.push_back(Item{.layer = false, .low = low, .q = q});
      items.push_back(Item{.layer = true, .low = low, .q = q});
    }
  }
  if (inverse) {
    std::ranges::reverse(items);
  }
  for (const Item &it : items) {
    if (it.layer) {
      layer(it.low + it.q, inverse);
    } else {
      phases(it.low, it.q, inverse);
    }
  }
}

} // namespace

void transform(circuit::CircuitBuilder &b, llvm::ArrayRef<Qubit> system, std::uint64_t side, Qubit parity,
               bool inverse) {
  Writer(b, system, side, parity).run(inverse);
}

} // namespace marble::construct
