#pragma once

// The exact Fourier transform's operations at the constants of one size (StepFormsTransformsBases.cpp, FourierOdd.cpp):
// the constant adders, controlled adders and modular adders of the Chinese remainder maps and the odd transform add 2^j
// mod K, K·2^j, c·2^j mod K and their inverses, and each operation's gates depend on its constant's trailing zeros and
// ones. No formula in N gives their sum, so the lemma calls this tally (an ExactExprs function, Fourier.h) at the size,
// and counts each operation exactly.

#include <expected>
#include <optional>
#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Integer.h"

namespace marble::construct {

// What the tally returns, by slot: the gates of every constant operation by the controls in force around them (held 0
// or 1), the swaps of the multipliers, and for each stretch of the circuit 1 + the most carries (temporary ANDs) one of
// its operations holds at once, 0 where the stretch has none.
enum class FourierSlot : std::uint8_t {
  ands,     // temporary ANDs, held 0
  xs,       // X with no control of their own, held 0
  cnots,    // X with one control of their own, held 0
  andsHeld, // the same with one control of a combinator's in force around each
  xsHeld,
  cnotsHeld,
  swaps,       // the multipliers' register swaps, no control
  multiplyIn,  // stretches: P_in's product by 2^a mod K (its modular adders)
  addIn,       // P_in's additions of the bits of x_lo
  multiplyOut, // P_out's product by K mod 2^a
  addOut,      // P_out's additions of k_lo
  estimate,    // the estimator's additions of ±2^j mod K
  accumulate,  // the accumulator's additions of K·2^j
};
inline constexpr std::size_t kFourierSlots = static_cast<std::size_t>(FourierSlot::accumulate) + 1;

// The tally's unit of work: one operation's gates at its constant, or one step along an orbit of 2 mod K (a
// trailing-zero count, a popcount, a doubling mod K, a few sums and maxima), operations on the numbers' limbs each.
inline constexpr std::uint64_t kFourierEvaluationOps = 16;

// The slots at N = 2^a·K (K odd) and the odd part's twist u (F_K after y ↦ u·y mod K, folded into P_in: Fourier.h), all
// 0 where K ≤ 1, the work charged to `ctx`'s meter as it is done: the a additions of P_in (u·2^j mod K) and of P_out
// follow the powers of 2 mod K, which repeat with the order d of 2, so that each of the min(a, d) classes of j < a is
// counted once and weighted by its share of the a; P_out's product by K mod 2^a is a sum over K's bits and −1/K's
// 2-adic digits (which repeat with d too). nullopt for K < 0, K even past 0, a < 0, u no unit mod K, or past the
// meter; an error where the tally's own check fails (an inverse mod K it needs does not exist).
struct FourierTally {
  std::vector<math::Integer> slots;
};
std::expected<std::optional<FourierTally>, math::Error>
fourierConstants(const math::Integer &k, const math::Integer &a, const math::Integer &u, const math::Context &ctx);

// One operation's gates at its constant (Gadgets.h), the tally's terms: the temporary ANDs, the X with no control and
// with one, and the carries (temporaries) live at once.
struct FourierGates {
  math::Integer ands;
  math::Integer xs;
  math::Integer cnots;
  math::Integer carries;
};
// x ← x + [ctl]·k mod 2^w (circuit::addConstantControlled), k reduced; x ← x + k mod M for M odd past 1, 0 < k < M,
// w = w(M) (addConstantModulo with a temporary flag).
FourierGates fourierControlledAdder(std::uint64_t w, const math::Integer &k);
FourierGates fourierModularAdder(std::uint64_t w, const math::Integer &k, const math::Integer &m);

} // namespace marble::construct
