#pragma once

// Anchored families: a sum over the indices of a Σ (or over none: a single member) of products of local operators,
// each acting on a few qubits whose positions are functions of the indices (a bit-local comprehension: Z, X or Y on
// one qubit, a window of several, a prefix parity). A family is read from the terms (AnchoredRead.cpp,
// AnchoredEntry.cpp, AnchoredAnchor.cpp) and built as an LCU over the indices: since a position is a function of the
// index, unary iteration over the index reaches it (AnchoredLower.cpp), applying a Pauli word per monomial, one pass
// for the anchors that read the same indices (route "words"), or the fused window's dense core (route "dense").

#include <array>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "Construct/Construction.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::construct {

// How a digit's register differs from the family index it holds: (v + shift) mod M.
enum class ShiftKind : std::uint8_t { none, constant, table };
struct Shift {
  ShiftKind kind = ShiftKind::none;
  math::PolyId constant; // constant: the amount, closed in the parameters
  std::string table;     // table: an index table over one axis, read at the family index `by`
  std::size_t by = 0;    // table: the slot of the index it is read at
  // table: the amount at each value of `by`, whose extent is a constant: the table's entry, 0 past its entries (a
  // lookup outside the table), decided once where it is read, so that the lemma and the circuit read the same shifts
  std::vector<std::int64_t> amounts;
  friend bool operator==(const Shift &, const Shift &) = default;
};

// One digit of an anchor's position: the family index (a slot) read as (v + shift) mod its extent.
struct AnchorDigit {
  std::size_t slot = 0;
  Shift shift;
  friend bool operator==(const AnchorDigit &, const AnchorDigit &) = default;
};

// The qubit an operator acts on as a function of the family's indices: base + stride times the mixed-radix value of the
// digits (the first highest, each digit's extent its index's), which is the position the unary iteration visits. A
// stride other than 1 is the dense route's (its gather is a swap network, which reaches any qubit) and the words
// route's passes' (they compute each qubit at the leaf), never a sweep's (it steps by 1).
struct Anchor {
  math::PolyId base;
  std::vector<AnchorDigit> digits;
  // the weight of the lowest digit: positions base, base + stride, … (a window's bits at a stride)
  std::int64_t stride = 1;
  friend bool operator==(const Anchor &, const Anchor &) = default;
};

// An operator on the c qubits at `anchors`: a 2^c × 2^c matrix of closed entries, bit m of an index the qubit of anchor
// m (c = 0: a scalar).
// With an earlier-qubit sign at p it is also multiplied by the parity sign of the qubits below p,
// (−1)^parity(j & (1 << p) − 1) (physicists: Jordan–Wigner's string before a gate at p). The sign commutes with the
// gates only if none of them is below p (then they act on different qubits), so fuseEarlierQubitSigns moves its Z's
// past the gates only then and declines otherwise. The sign covers the whole register below p, so an operand of a ⊗
// that is not the lowest has none (Walker::kron).
struct Local {
  std::vector<Anchor> anchors;
  std::vector<std::vector<math::XId>> core;
  std::optional<Anchor> earlierQubitSign; // p, where the factor is multiplied by the sign of the qubits below p
};
// coef·(−1)^(parity of the qubits below the anchor): an earlier-qubit sign as a factor of its own (physicists:
// Jordan–Wigner's string).
struct Tail {
  Anchor anchor;
  math::XId coef;
};
using Factor = std::variant<Local, Tail>;

// A family index while the terms are read: its slot (unique in a reading), the name it is read by, its extent.
struct IndexSlot {
  std::size_t id = 0;
  std::string name;
  math::PolyId extent;
  math::ExprId size; // the extent as the program writes it (the shape of the sum a weight is totalled over)
  friend bool operator==(const IndexSlot &, const IndexSlot &) = default;
};
// The indices a formula may read: the sums around it (the scalar sum that is a comprehension's body, opened, among
// them), innermost last.
struct Scope {
  std::vector<IndexSlot> slots;
  // The slot a variable node reads: the nearest of its name; null for another (i, j, a bound variable).
  [[nodiscard]] const IndexSlot *find(const math::Formula &node) const;
};

// The qubits of a shape whose components are all registers of 2^k values, Σ k over the components (the first component
// highest, as the registers concatenate); nullopt for another component, or an empty shape. failure() after a
// diagnostic.
mlir::FailureOr<std::optional<math::PolyId>> systemWidth(MatchContext &cx, ShapeType shape);

// The width k of a register of 2^k values (Qubits k): the exponent of the size polynomial p; nullopt for a size that is
// not a power of 2. failure() after a diagnostic (the meter).
mlir::FailureOr<std::optional<math::PolyId>> registerWidth(MatchContext &cx, math::PolyId p);

// The anchor of the position formula `f`, read in `comp` under `env`: a base plus the stride times digits, a digit an
// index or (index + shift) mod its extent, whose weights are a mixed-radix run (the stride, then the stride times the
// extent of the digit before, ...) and whose positions all lie inside a register of `width` qubits (decided). Digits
// of extent 1 are dropped. nullopt where it is not of that form. failure() after a diagnostic.
mlir::FailureOr<std::optional<Anchor>> readAnchor(MatchContext &cx, const normalize::Term &comp,
                                                  const normalize::Env &env, math::ExprId f, const Scope &scope,
                                                  math::PolyId width);

// A factor of a monomial's coefficient that reads the family's indices: a real scalar formula of the index variables
// `vars` name (each the nearest of its name at the factor, its slot in the monomial's `slots`), w(v₀, v₁, …) (a
// periodic table read at the index, `hz[p mod 10]`, or a formula of the index: a modular hash).
struct Weight {
  math::ExprId formula;
  std::vector<std::pair<std::string, std::size_t>> vars; // sorted by name
  // Where the weight is not 0: the value of the slot `first` is below the slot `second`'s (a factor [k < l] of the
  // weight)
  std::vector<std::pair<std::size_t, std::size_t>> below;
  friend bool operator==(const Weight &, const Weight &) = default;
};

// coef·w(indices)·F₁·F₂…, summed over the indices `slots` (the order of the sums around it).
struct Monomial {
  normalize::TermId comp; // some comprehension of it, for the scope of a question about closed formulas
  std::vector<IndexSlot> slots;
  math::XId coef;
  std::optional<Weight> weight;
  std::vector<Factor> factors; // in matrix order, leftmost first
};

// What a term of the family may do beyond operators on consecutive qubits with one coefficient: each one a consumer
// of the monomials handles completely or declines, since a consumer that reads the term as something simpler drops it.
// The members and their meaning: Construct/Complications.def, from which the enum and kComplications are both made.
enum class Complication : std::uint8_t {
#define MARBLE_COMPLICATION(name) name,
#include "Construct/Complications.def"
#undef MARBLE_COMPLICATION
};
// Every complication, in the enum's order.
inline constexpr std::array kComplications{
#define MARBLE_COMPLICATION(name) Complication::name,
#include "Construct/Complications.def"
#undef MARBLE_COMPLICATION
};

// The complications the monomials have between them, each once, in the order of the enum.
std::vector<Complication> complicationsOf(const std::vector<Monomial> &monomials);

// The complications a consumer handles completely. A consumer declares them in the contract it is described by: a type
// with `static constexpr HandledComplications handles`, whose fields are those of the complications it handles and no
// other (ProductsOfGatesWithEarlierQubitSigns.h: none), and a private maker `of` that describeIfHandled alone may call.
class HandledComplications {
public:
  constexpr HandledComplications() = default;
  constexpr HandledComplications(std::initializer_list<Complication> handled) {
    for (const Complication c : handled) {
      bits_ |= bit(c);
    }
  }
  [[nodiscard]] constexpr bool contains(Complication c) const { return (bits_ & bit(c)) != 0; }

private:
  using Bits = std::uint64_t;
  static_assert(kComplications.size() <= 8 * sizeof(Bits), "a complication with no bit of its own");
  static constexpr Bits bit(Complication c) { return Bits{1} << static_cast<unsigned>(c); }
  Bits bits_ = 0;
};

// The monomials as the consumer's contract describes them; none where they have a complication the contract does not
// handle, or are not of its form (Contract::of declines). The only way to a contract's description, so a consumer
// cannot skip the check, and cannot name what its contract does not handle.
template <class Contract>
std::optional<Contract> describeIfHandled(math::ExactExprs &x, const std::vector<Monomial> &monomials) {
  for (const Complication c : complicationsOf(monomials)) {
    if (!Contract::handles.contains(c)) {
      return std::nullopt;
    }
  }
  return Contract::of(x, monomials);
}

// A polynomial that is a number (an extent, a base, a shift) as an integer below 2^63 in magnitude, so that its
// negation is one too (a shift's mirror; math::Integer::as_int64_safe_to_negate); none for a fraction, a polynomial in
// the parameters or an integer past that. A question about a value alone: its owner is marble_math, where it goes with
// the other narrowings of an integer (phase 4); kept here until then, the family's only asker.
// A caller that needs the number itself (a lane count, a shift) passes its search outcome and attempt: an integer
// past that range leaves the attempt unfinished, recorded there as a number limit. A caller that only compares it
// (with 0, 2 or a window) passes none, since an integer past that range proves the comparison false.
std::optional<std::int64_t> asIntegerConstant(const math::Context &ctx, math::PolyId p,
                                              select::SearchOutcome *outcome = nullptr, std::string_view attempt = {});

// The weight's one value at a size where it is the same at every value of its indices, or none: the math library's
// canonical form of its formula (math::canonical) with each index ranging over its extent at the size (`names`: the
// size's parameters; `slots`: its monomial's indices), read as a number. A weight that the canonical form leaves
// reading an index, or that reads a parameter or a const, has none (declined, not guessed). Example: 1 − [x = 2] at
// L = 2, x ranging over 0 and 1, is 1; at L = 3 it has none. No value of an index is enumerated.
std::optional<math::Rational> weightIfConstantAt(math::ExactExprs &x, const Weight &weight,
                                                 const std::vector<IndexSlot> &slots, const math::Names &names);

// One value for each of some of the family's indices: slot → value.
using IndexAssignment = std::map<std::size_t, std::int64_t>;

// Every assignment of values to the indices `slots`, in mixed radix with the last fastest (two indices of extents 2
// and 3: (0, 0), (0, 1), (0, 2), (1, 0), …); none where an extent is no integer of at least 1 or there are more than
// `most` assignments. Where `most` is the caller's own limit (the diagonalization's terms), the caller passes its
// search outcome and attempt, and more than `most` assignments is recorded there as a size limit; where it is a bound
// the caller's lemma proves (the star's members), it passes none.
std::optional<std::vector<IndexAssignment>>
assignmentsOfIndicesIfWithinLimit(const math::Context &ctx, const std::vector<IndexSlot> &slots, std::uint64_t most,
                                  select::SearchOutcome *outcome = nullptr, std::string_view attempt = {});

// What `shift` adds to its digit where the indices hold `values`: 0 for none, a constant's value, a table's entry at
// its index's value; none where the constant is no integer below 2^63 in magnitude (asIntegerConstant, which records
// such an integer in `outcome` as the attempt's number limit) or `values` gives the table's index no value within the
// table.
std::optional<std::int64_t> shiftIfKnownAt(const math::Context &ctx, const Shift &shift, const IndexAssignment &values,
                                           select::SearchOutcome *outcome = nullptr, std::string_view attempt = {});

// The monomials that sum over the same indices (extents equal in order): one family, its slots renumbered 0, 1, ….
struct FamilyGroup {
  std::vector<math::PolyId> extents;
  std::vector<math::ExprId> sizes; // the extents as the program writes them
  std::optional<Weight> weight;    // the weight every monomial has (a group is of one weight, or of none)
  std::vector<Monomial> monomials;
};

// The factor a comprehension's entry is: an operator on the few qubits at positions that are anchors, or a prefix
// parity; nullopt where it is not bit-local. `width` is the register's qubits. failure() after a diagnostic.
mlir::FailureOr<std::optional<Factor>> readEntry(MatchContext &cx, const normalize::Term &comp,
                                                 const normalize::Env &env, math::ExprId entry, const Scope &scope,
                                                 math::PolyId width);

// The monomials of `t` read under `env`: the sums, scales, sums of terms and products distributed; nullopt where some
// part is not of the form (a scale reading an index, a comprehension that is not bit-local). failure() after a
// diagnostic.
mlir::FailureOr<std::optional<std::vector<Monomial>>> readMonomials(MatchContext &cx, normalize::TermId t,
                                                                    const normalize::Env &env);
// m's adjacent factors fused where an earlier-qubit sign is to cancel or move (AnchoredFuse.cpp; physicists: a
// Jordan–Wigner string): anchors of equal digits and stride and bases a constant apart, S_(<a)·S_(<b) = Z^[a, b), so
// that c(2l + 1)c(2l) is a gate on two qubits.
void fuseEarlierQubitSigns(MatchContext &cx, Monomial &m);
// m's Locals whose every gate is at or above the anchor of its earlier-qubit sign, each written as the sign's Tail
// before it, as Zbelow(p) @ Z(p) reads: S_(<p) acts on the qubits below p alone, so it commutes with such gates, and
// (−1)^(parity(j & (2^p − 1)) + bit(j, p)) in one comprehension is the same factors as in two. A sign with a gate
// below its anchor (or one not decided at or above it) stays the Local's: a sign attached to its gates.
void separateEarlierQubitSigns(MatchContext &cx, Monomial &m);

// The monomials grouped by their indices' extents, the slots of each renumbered 0, 1, … in order.
std::vector<FamilyGroup> groupMonomials(std::vector<Monomial> monomials);

// The group as the consumer's contract describes it (a consumer that reads one family group, its weight and indices
// included): none where its monomials have a complication the contract does not handle, or the group is not of its
// form (Contract::of declines). The only way to such a contract's description.
template <class Contract> std::optional<Contract> describeIfHandled(math::ExactExprs &x, const FamilyGroup &group) {
  for (const Complication c : complicationsOf(group.monomials)) {
    if (!Contract::handles.contains(c)) {
      return std::nullopt;
    }
  }
  return Contract::of(x, group);
}

} // namespace marble::construct
