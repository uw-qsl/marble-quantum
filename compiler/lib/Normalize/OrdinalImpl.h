#pragma once

// The state of one ordinal comparison (Ordinal.h), shared by the Ordinal implementation files and private to them.

#include <memory>
#include <optional>
#include <queue>
#include <utility>
#include <vector>

#include "marble/math/Budget.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseMap.h"

#include "Ordinal.h"

namespace marble::normalize {

// Whether the value is made of others, so that two of them can share something.
inline bool compound(const Ordinal &a) {
  return !a.isZero() && (a.node()->kind == OrdinalKind::sum || a.node()->kind == OrdinalKind::product ||
                         a.node()->kind == OrdinalKind::minus);
}
// A lower bound on what reading a value, or taking it apart, costs: the number of its parts, plus one.
inline std::uint64_t width(const Ordinal &a) {
  return a.isZero() ? 0 : (a.node()->kind == Ordinal::Node::Kind::sum ? a.node()->parts.size() : 1) + 1;
}

// One comparison: its pool, its work against a limit, the terms read so far, and the reductions made
// (OrdinalReduce.cpp). Work is charged before it is done, so the run stops as soon as it passes the limit.
class Run {
public:
  struct Term {
    Ordinal exponent;
    math::Integer coefficient;
  };

  Run(Ordinals &pool, std::uint64_t limit, std::uint64_t bits);
  ~Run();
  Run(const Run &) = delete;
  Run &operator=(const Run &) = delete;

  // The order of a and b; nullopt once the run is over, so no order is ever reported past the limit. Their terms are
  // first read in lockstep for as many steps as cancelling what they share would cost; past that the shared part is
  // cancelled (reduced) and the reading goes on, so the reduction is paid only where reading alone did not settle it.
  std::optional<std::strong_ordering> compare(const Ordinal &a, const Ordinal &b);
  // The i-th term of a in decreasing exponent order; null at the end, or once the run is over.
  const Term *term(const Ordinal &a, std::size_t i);
  // The value of a as a number where it has no ω and is within the bits budget; null otherwise, or where the run ends
  // while it is computed (a number, once made, is whole and kept).
  const math::Integer *number(const Ordinal &a);

  // The work, one step at a time (a term read, a monomial reduced). The run is over past its limit; past the end of a
  // comparison's phase (`phaseUntil_`) term production unwinds the same way, so that the comparison that set the phase
  // can go on another way.
  // A number costs its limbs, at least one (FLINT's word is 64 bits), and limb operations convert to steps at
  // math::kStepOps per step, as marble_math's meter counts them.
  static std::uint64_t limbs(const math::Integer &n) { return n.bits() / 64 + 1; }
  static std::uint64_t stepsOf(std::uint64_t limbOps) { return limbOps / math::kStepOps + 1; }
  void step(std::uint64_t n = 1) {
    steps_ += n;
    if (steps_ > limit_) {
      over_ = true;
      why_ = Why::limit;
    } else if (phaseUntil_ != 0 && steps_ > phaseUntil_ && !over_) {
      over_ = true;
      why_ = Why::phase;
    }
  }
  [[nodiscard]] bool over() const { return over_; }
  [[nodiscard]] std::uint64_t steps() const { return steps_; }
  [[nodiscard]] std::uint64_t remaining() const { return steps_ < limit_ ? limit_ - steps_ : 0; }
  [[nodiscard]] Ordinals &pool() const { return pool_; }
  void hold(std::uint64_t weight); // counts what the pool keeps, so that it stays bounded
  // A natural wider than the bits budget is never read: the run stops. The comparison that asked may then cancel what
  // the two sides share and go on; where it cannot, it is exhausted.
  bool fits(const math::Integer &n) {
    if (!fitsQuietly(n) && !over_) {
      over_ = true;
      why_ = Why::size;
    }
    return !over_;
  }
  [[nodiscard]] bool fitsQuietly(const math::Integer &n) const { return n.bits() <= bits_; }

  // a and b with what they share cancelled, in at most `budget` steps (OrdinalReduce.cpp); `done` is false where that
  // was not enough, and the pair comes back as it is where nothing is shared. A pair with a zero side settles the
  // comparison: (0, 0) equal, (0, x) less, (x, 0) greater.
  struct Reduction {
    Ordinal x;
    Ordinal y;
    bool done = true;
  };
  Reduction reduced(const Ordinal &a, const Ordinal &b, std::uint64_t budget);

private:
  // number's step on the shared frames: parts nested at any depth.
  Traversal<const math::Integer *> numberStep(const Ordinal &a);
  // compare's step on the shared frames, and the comparison it makes (exponents nested at any depth).
  Traversal<std::optional<std::strong_ordering>> compareStep(const Ordinal &a, const Ordinal &b);
  Traversal<std::optional<std::strong_ordering>> comparedStep(const Ordinal &a, const Ordinal &b);
  std::optional<std::strong_ordering> asNumbers(const Ordinal &a, const Ordinal &b, std::uint64_t budget);
  void dropCaches(bool all); // defined in OrdinalTerms.cpp, where Source is complete

  Ordinals &pool_;
  std::uint64_t limit_;
  std::uint64_t bits_;
  std::uint64_t steps_ = 0;
  bool over_ = false;
  enum class Why : std::uint8_t { limit, size, phase }; // the cause of over_: the limit, a number past the bits budget,
  Why why_ = Why::limit;                                // or the end of a phase of the comparison reading
  std::uint64_t phaseUntil_ = 0;                        // the step the reading unwinds past, 0 for none
};

} // namespace marble::normalize
