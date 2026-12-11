#pragma once

// The constructions: library entries with a pattern over the normal pieces, a side condition, and four
// lemmas (encodes, α, gates, widths), each an expression in the parameters. A construction's match prices a piece
// without visiting a stored value; its lowering writes the circuit at one target size.
//
// Registers. A piece τ_out ← τ_in reads the column's value on `in` (w(τ_in) qubits, little-endian, a product's first
// component highest) and leaves the row's on `out`, which its caller gives: the first min(w_in, w_out) qubits of
// `in`, then |0⟩ ones (outOf). The qubits of `in` not in `out` must end in |0⟩ (they are postselected), and every
// ancilla a leaf allocates is postselected. One convention for every leaf, so that a sum's branches agree. The qubits
// of `out` past `in` hold |0⟩, so that a piece builds its rows there in place: a product whose middle is narrower than
// its rows gives its left factor fresh qubits where its right factor left what it postselects, and moves them by its
// own counted swaps (Lower.cpp, Combinators.h's matmul).

#include "Construct/StateTerm.h"
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <source_location>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "marble/Circuit/Builder.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/ExactExpr.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include "Normalize/Build.h"
#include "Normalize/Queries.h"
#include "Select/CountClaim.h"
#include "Select/Inventory.h"
#include "Select/SearchOutcome.h"
#include "Support/KeptWords.h"

namespace marble::construct {

class Construction;
class ChildCircuit;
class FixedVectorAngleCache;
class PredicateReads;
struct DiagonalReads;
namespace declaration {
class ConstructionHost;
}

// Exact entries by register code for the two factors of a separable matrix.
// An empty side is uniform. The owning plan keeps any fixed values alive.
struct FixedStateFactors {
  llvm::ArrayRef<math::XId> rows;
  llvm::ArrayRef<math::XId> columns;
  friend bool operator==(const FixedStateFactors &, const FixedStateFactors &) = default;
};

// What a construction keeps of a match for its lowering.
class LeafData {
public:
  LeafData() = default;
  LeafData(const LeafData &) = delete;
  LeafData &operator=(const LeafData &) = delete;
  LeafData(LeafData &&) = delete;
  LeafData &operator=(LeafData &&) = delete;
  virtual ~LeafData() = default;
};

// A construction's leaf for one piece: its α and its gates as expressions in the parameters, whether it is a fallback
// and what its lowering needs.
struct Leaf {
  const Construction *construction = nullptr;
  math::XId alpha;
  select::Inventory inventory;
  std::shared_ptr<const LeafData> data;
  bool fallback = false;
  // For the report: the loading class or the form matched (e.g. "table", "x >> 2"), and for a fallback the route to
  // an efficient construction when one is known.
  std::string detail;
  std::string route;
  // What its lemma's counts are of the circuit `lower` writes (CountClaim.h), stated by the construction that makes the
  // leaf; it has no default. ExactCount where the lemma counts each gate the circuit writes; CountBound where it bounds
  // some: swaps that move a permuted layout onto `out` (free alone, an AND each under a control), counted one per qubit
  // of `out`, or rotations whose angles are not classified, counted R each (the bit product's s^x on a parametric
  // register for an s it cannot prove R), so that T + R and the qubits are bounds, not T alone; ExactCountWhere where
  // the lemma counts the circuit at some sizes and bounds it at others.
  select::CountClaim countClaim;
  // α is the piece's σ₁ exactly (dense, the fused core or compression at σ₁, not a bound A ≥ σ₁): lo = α and r = 1
  bool sigma1 = false;
  // That σ₁ = α was read off the circuit, not stated by the header: the circuit acts on the matrix's own qubits
  // alone and projects nothing (steps::unitaryBlock), so the matrix is α times a unitary. The certificate says so.
  bool unitaryCircuit = false;
  // The two fixed states of a separable piece, where its construction read them.
  std::optional<FixedStateFactors> fixedStateFactors;
  // The piece is an isometry, UᴴU = I (its columns orthonormal), or a co-isometry, VVᴴ = I (its rows): σ₁ = 1, and a
  // product keeps the other factor's σ₁
  bool isometry = false;
  bool coisometry = false;
  // Every row (column) summing to the value: a multiple c of a map with an entry in every row (column) and no other is
  // c in every row (column) (the uniform vector's lower bound: Certify/Facts.h)
  std::optional<math::XId> rowSum;
  std::optional<math::XId> colSum;
  // Lower bounds on σ₁ its construction knows at every size, each a value and the rule that gave it (an entry of a
  // diagonal at a point: |M[x, x]| ≤ σ₁).
  struct Bound {
    math::XId value;
    std::string rule;
  };
  std::vector<Bound> lower;
  // The matrix as a sum of copies of one small window matrix on distinct qubits each: what a product state's
  // expectation is taken from; empty where it is not.
  std::vector<StateTerm> state;
  // A closed scalar recovered from a comprehension by the declaration adapter. Selection puts it around the body
  // with the scale combinator. The legacy loading interface also uses the body and its factor.
  std::optional<math::ExprId> outsideScale;
  std::optional<normalize::TermId> representedPiece;
  // The exact norm was computed over all stored values of a fixed diagonal.
  bool provesFixedDiagonalNorm = false;
};

using MatchCandidates = select::AttemptResult<std::vector<Leaf>>;

// a·b, or the other where one is the number 1 (a product with 1 is the other's own form, so nothing is folded): a
// product of many factors, mostly 1, multiplies one at a time (an expansion's terms' coefficients, a product's α from
// its parts'), and each alternative of an entry with k comparisons holds such a product of about k factors. A product
// of numbers is folded again, at its own cost, every time it is asked.
inline math::XId multiplyUnlessOne(math::ExactExprs &x, math::XId a, math::XId b) {
  const math::XId one = x.number(math::Rational(1));
  return a == one ? b : b == one ? a : x.mul(a, b);
}

enum class LoaderOffers : std::uint8_t { withFallbacks, withoutFallbacks };

// What matching a piece reads: the program's questions (formulas, ranges, reads), the formulas it may build, the
// exact expressions its costs are made of, and the program's fixed data (its tables and its consts' values, which no
// target size changes: no parameter has a value there), which a class on a parameter-free shape evaluates.
struct MatchContext {
  normalize::Queries &queries;
  normalize::Build &build;
  math::ExactExprs &exact;
  const math::Names &fixed;
  // Non-owning while the selector lives. A cached leaf belongs to that same selector and cannot erase its outcome.
  select::SearchOutcome *searchOutcome = nullptr;
  // Exercise the repeatability check in the generated tests in both builds.
#ifdef NDEBUG
  bool checkConstructionRepeatability = false;
#else
  bool checkConstructionRepeatability = true;
#endif
  // Completed fixed table preparations shared by rank-one matches in this compilation.
  std::shared_ptr<FixedVectorAngleCache> fixedVectorAngles;
  // What was read of each factor of a diagonal's weight (PredicatePlan.cpp), kept for the compilation: every header
  // that matches a comprehension reads its factors' comparisons, and one factor is read once, not once per header.
  std::shared_ptr<PredicateReads> predicateReads;
  // The diagonals read (Diagonal.cpp's diagonalOf), kept the same way: one comprehension is read once.
  std::shared_ptr<DiagonalReads> diagonalReads;
  // Queries over the completed candidates of the current class, when the caller has a class.
  using CertificatePredicate = llvm::function_ref<bool(const Leaf &)>;
  using ClassWitness = llvm::function_ref<const Leaf *(CertificatePredicate)>;
  using ClassDominance = llvm::function_ref<mlir::FailureOr<bool>(math::XId, const select::Inventory &)>;
  ClassWitness firstClassWitness;
  ClassDominance dominatedInClass;
  bool classIsRequested = false;
  // Set while the entry loader's child matrix is matched: a child is offered as it is, never with a closed constant
  // factor taken out as an outside scale (the scale-extracted child is a separate improvement,
  // FINDING-scale-extracted-child).
  bool matchingLoaderChild = false;
  // The entry loader's two private coordinate names, made once and used by every entry-loader reading of the
  // compilation, whatever its formula and shape: they are binders, and each reading's scope keys their ranges, so
  // sharing the names shares the interned formulas of equal readings and never confuses two shapes.
  std::optional<std::pair<std::string, std::string>> entryLoaderCoordinates;
  // The ids of the values found at the target (ExactExprs::found), one for each key that names what a value reads: the
  // reading at the match and the reading at the attach of one construction make the same id, and two different values
  // never share one. The id is the number of nodes the arena held at the key's first reading (a number no node has
  // yet), as the loaders name it.
  [[nodiscard]] std::uint32_t foundId(const std::string &key) {
    return foundIds.try_emplace(key, static_cast<std::uint32_t>(exact.size())).first->second;
  }
  std::map<std::string, std::uint32_t> foundIds;
  // A failed check of the construction's own while it matches (`check`: what must hold, with the values found),
  // reported as a compiler fault at queries.terms().here() (the place normalization last set; during selection, the
  // program's), `stage` naming what it was doing (marble::reportInternalError). A check that fails after the meter in
  // force refused is the stop's and no fault: nothing read after a refusal is an answer (Context::meter_refused), so
  // what the check asks for was never promised. The refusal is then reported instead, the plain error it is, which
  // the scope of an optional attempt absorbs as it absorbs every refusal.
  [[nodiscard]] mlir::LogicalResult
  reportInternalError(std::string_view stage, std::string_view check,
                      std::source_location where = std::source_location::current()) const {
    if (const std::optional<math::Error> &stopped = queries.context().meter_refusal()) {
      return marble::reportInternalError(queries.terms().here(), stage, *stopped, {}, {},
                                         std::format("cannot finish {}: ", stage));
    }
    return marble::reportInternalError(queries.terms().here(), stage, math::internal_error(check, where).error());
  }
  [[nodiscard]] bool permits(bool condition, std::string_view attempt, select::UnfinishedReason reason) const {
    return searchOutcome == nullptr ? condition : searchOutcome->permits(condition, attempt, reason);
  }
  [[nodiscard]] bool permitsWidth(std::uint64_t bits, std::uint64_t maximum, std::string_view attempt) const {
    if (bits <= maximum)
      return true;
    if (searchOutcome)
      searchOutcome->include({.attempt = std::string(attempt),
                              .reason = select::UnfinishedReason::sizeLimit,
                              .remedy = {.kind = math::BudgetRemedy::Kind::fixed,
                                         .limit = "register width in bits",
                                         .need = std::to_string(bits),
                                         .maximum = maximum}});
    return false;
  }
  [[nodiscard]] bool permitsNodes(math::SaturatingCount need, std::string_view attempt) const {
    return select::SearchOutcome::permitsNodes(searchOutcome, attempt, need,
                                               queries.context().budget().construction_plan_size);
  }
  // The offers for the entry loader's diagonal under an env.
  // Selection sets it while it runs; empty elsewhere.
  std::function<mlir::FailureOr<std::vector<ChildCircuit>>(const normalize::Term &, const normalize::Env &,
                                                           LoaderOffers)>
      loads;
};

// A family around a piece at lowering: its index's name, its shape, and the register that holds its value.
struct FamilyRegister {
  std::string name;
  ShapeType shape;
  std::vector<circuit::Qubit> qubits;
};

// What lowering at one target size has: the circuit being written, the parameters' and consts' values there, and the
// families around the piece (a family's index, read as a register), innermost last.
struct LowerContext {
  circuit::CircuitBuilder &builder;
  math::ExactExprs &exact;
  normalize::Queries &queries;
  const math::Names &names;
  std::string_view model;
  // A failed check of the construction's own while it lowers (`check`: what must hold, with the values found), reported
  // at the term being lowered as a compiler fault with this size and cost model, `stage` naming what it was doing
  // (marble::reportInternalError). A check that fails after the meter in force refused is the stop's and no fault
  // (MatchContext::reportInternalError): the circuit is declined at this size with the meter's refusal
  // (declineOrReportFault).
  [[nodiscard]] mlir::LogicalResult reportInternalError(std::string_view stage, std::string_view check,
                                                        std::source_location where = std::source_location::current()) {
    if (const std::optional<math::Error> &stopped = queries.context().meter_refusal()) {
      return declineOrReportFault(stage, std::format("cannot finish {}", stage), *stopped);
    }
    return marble::reportInternalError(queries.terms().here(), stage, math::internal_error(check, where).error(), model,
                                       {&names, 1});
  }
  // What lowering could not read or write at this size (`what` starts the message: "cannot lower a phase"), by one
  // rule: a budget's refusal (ErrorCode::budget_exceeded: an extent of 2^(2^25) is no number within number_bits)
  // declines this circuit at this size (`declined`), its report and the other sizes kept; any other error is the
  // compiler's own fault, reported as one at `where` (the term being lowered by default) with this size and cost
  // model: an internal error as itself, and a misuse, a domain or a parse error, met where the selected construction
  // promised a circuit (a parameter with no value at the target, an undecided answer), named by its code. Always
  // failure().
  [[nodiscard]] mlir::LogicalResult declineOrReportFault(std::string_view stage, std::string_view what,
                                                         const math::Error &error,
                                                         std::optional<mlir::Location> where = std::nullopt);
  std::vector<FamilyRegister> families;
  // The branch controls of the square sums around the piece, through ⊗, scales, Σ, ⊕ and products' right factors
  // (Realization::branchesOf): a padding flag on the piece's input, written first, takes none of them (Inventory.h's
  // tolerant).
  std::vector<circuit::Control> branches;
  // Why the circuit was declined at this size: a loader whose angles' graph would cost more than the work left
  // (Loader.h: angleRefusal), or a budget's refusal met reading or writing it (declineOrReportFault). The circuit is
  // then not written at this size, as the gates budget's refusal is, and lowering fails without a diagnostic of its
  // own (Lower.h).
  std::optional<std::string> declined;
  // The values read at a code of a register (a stored value read at each of them), kept while this circuit is
  // written, by the code: the binders in scope by name with their values, and how powers are made. The loaders of
  // one circuit read the same stored values at the same codes (a matrix beside its neighbour in a chain), and each
  // is then read once. The names are this circuit's throughout, so a code has one answer; no copy of them is held.
  std::map<std::string, math::PointValues, std::less<>> readAtCodes;
};

// A construction's decided reason for excluding a target, with an optional suggestion for another size.
class SizeExclusion {
public:
  [[nodiscard]] const std::string &reason() const { return reason_; }
  [[nodiscard]] const std::string &sizeHint() const { return hint_; }

private:
  friend class MissingPrice;
  SizeExclusion(std::string reason, std::string hint) : reason_(std::move(reason)), hint_(std::move(hint)) {}
  std::string reason_;
  std::string hint_;

public:
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords = kKeptWords<decltype(reason_)> + kKeptWords<decltype(hint_)>;
};

class MissingPrice {
public:
  static MissingPrice unknown(std::string why) { return MissingPrice(std::move(why)); }
  // A false premise proves an exclusion. An undecided premise may explain a missing price but supplies no size hint.
  static std::optional<MissingPrice> forPremise(math::Truth holds, std::string why, std::string hint = {}) {
    switch (holds) {
    case math::Truth::yes:
      return std::nullopt;
    case math::Truth::unknown:
      return unknown(std::move(why));
    case math::Truth::no:
      return MissingPrice(SizeExclusion(std::move(why), std::move(hint)));
    }
    // Only the compiler and math deciders produce Truth, and each of its three enumerators is handled above.
    llvm_unreachable("unknown premise");
  }
  [[nodiscard]] const SizeExclusion *exclusion() const { return std::get_if<SizeExclusion>(&cause_); }
  [[nodiscard]] const std::string &reason() const {
    if (const auto *proved = exclusion())
      return proved->reason();
    return std::get<std::string>(cause_);
  }

private:
  using Cause = std::variant<std::string, SizeExclusion>;
  explicit MissingPrice(Cause cause) : cause_(std::move(cause)) {}
  Cause cause_;

public:
  static constexpr std::uint64_t kWords = kKeptWords<Cause>; // where it is kept (Support/KeptWords.h)
};

class Construction {
public:
  Construction() = default;
  Construction(const Construction &) = delete;
  Construction &operator=(const Construction &) = delete;
  Construction(Construction &&) = delete;
  Construction &operator=(Construction &&) = delete;
  virtual ~Construction() = default;

  [[nodiscard]] virtual std::string_view name() const = 0;
  [[nodiscard]] virtual const declaration::ConstructionHost *declaredHeader() const { return nullptr; }
  enum class MatchUse : std::uint8_t { candidate, required };
  // The leaves it builds for `comp`, a comprehension under the families `env`: none where its pattern or its side
  // condition fails. failure() after a diagnostic (a refused query). None by default: a construction that selection
  // makes at a product, a sum or a class, never for a piece.
  mlir::FailureOr<std::vector<Leaf>> match(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                           MatchUse use = MatchUse::candidate) const {
    const math::MeterSite site(cx.queries.context(),
                               {.stage = "selection", .ruleOrConstruction = name(), .target = &cx.fixed});
    select::SearchOutcome::Attempt attempt(cx.searchOutcome, cx.queries.context(), name());
    mlir::FailureOr<MatchCandidates> result = matchCandidates(cx, comp, env);
    const auto &context = cx.queries.context();
    const auto &error = context.meter_refusal();
    // A required loader can have finished from known data after optional work
    // used the compilation's remaining steps. Completed values remain available.
    const bool keepsCompleted = use == MatchUse::required && error && error->code == math::ErrorCode::budget_exceeded &&
                                error->resource() &&
                                error->resource()->name == math::knobName(math::Knob::compilation_steps);
    if (mlir::failed(result) || (error && !keepsCompleted)) {
      attempt.failed();
      return mlir::failure();
    }
    auto candidates = std::move(*result).take(cx.searchOutcome);
    attempt.finished();
    return candidates ? std::move(*candidates) : std::vector<Leaf>{};
  }
  virtual mlir::FailureOr<MatchCandidates> matchCandidates(MatchContext &cx, const normalize::Term &comp,
                                                           const normalize::Env &env) const {
    (void)cx;
    (void)comp;
    (void)env;
    return MatchCandidates::notApplicable();
  }
  // The leaf's circuit at the target size, from `in` into `out` (Registers, above).
  virtual mlir::LogicalResult lower(LowerContext &lx, const Leaf &leaf, llvm::ArrayRef<circuit::Qubit> in,
                                    llvm::ArrayRef<circuit::Qubit> out) const = 0;
  // Why the leaf's circuit is not written at the target size, where the construction knows before writing it: a size at
  // which its exact angles cost more than the whole work budget (the per-value loader's). The report says so like the
  // lowering budget's refusal (LowerAll.cpp); nullopt where the circuit can be written.
  virtual std::optional<std::string> refusal(math::ExactExprs &exact, normalize::Queries &queries,
                                             const math::Names &names, const Leaf &leaf) const {
    (void)exact;
    (void)queries;
    (void)names;
    (void)leaf;
    return std::nullopt;
  }
  // Why the leaf's found bound (foundBound) cannot be given at the target size: the default is `refusal`'s (a bound is
  // given wherever the circuit could be written); a construction whose bound is cheaper than its circuit says its own
  // (the diagonalization's closed form: no refusal at a side whose circuit would have too many gates).
  virtual std::optional<std::string> foundRefusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                  const math::Names &names, const Leaf &leaf) const {
    return refusal(exact, queries, names, leaf);
  }
  // A known exclusion or an unresolved premise that prevents pricing at this target. A construction with no
  // missing price here proceeds to pricing. A limit on writing an otherwise priced circuit belongs to refusal().
  virtual std::optional<MissingPrice> missingPrice(math::ExactExprs &exact, const math::Names &names,
                                                   const Leaf &leaf) const {
    (void)exact;
    (void)names;
    (void)leaf;
    return std::nullopt;
  }
  // A leaf whose α is found by lowering (XOp::found: a fallback with no bound by its form): the largest modulus of its
  // values at the target size, exact, into `found` by its id. It runs before the circuit is written, so that every
  // angle reading α (a sum's prepare) has it. Nothing for any other leaf.
  virtual mlir::LogicalResult foundBound(LowerContext &lx, const Leaf &leaf, math::Names &found) const {
    (void)lx;
    (void)leaf;
    (void)found;
    return mlir::success();
  }
};

// The catalogue in selection order.
// The direct fallbacks can price a piece without asking selection to price its components.
std::vector<const Construction *> catalogue();
std::vector<const Construction *> fallbacks();
llvm::ArrayRef<const Construction *> dependentFallbacks();
std::vector<std::string> constructionNames();

// The qubits `out` of a piece of width `outWidth` read from `in` (Registers): the first of `in`, then fresh ones.
std::vector<circuit::Qubit> outOf(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> in, unsigned outWidth);
// The same, taking the qubits past `in` from the front of `pool` (|0⟩ ones the caller holds: its rows' own past its
// columns) before fresh ones, so that a combinator's intermediate registers take no more qubits than its lemma's widths
std::vector<circuit::Qubit> registerOf(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> in,
                                       std::vector<circuit::Qubit> &pool, unsigned width);
// Moves the value on `from` onto `to`, the same number of qubits, by swaps (free): where a qubit of `to` is not in
// `from` it holds |0⟩, or a qubit that must end in |0⟩, which then moves to where `from` held it.
void transfer(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> from, llvm::ArrayRef<circuit::Qubit> to);

} // namespace marble::construct
