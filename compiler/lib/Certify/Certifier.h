#pragma once

// The σ₁ certificate's analysis: bounds on each class's largest singular value, by which the report judges how far α
// is from σ₁. A class's facts are its members' joined; a member's come from its parts' classes by the transfer rules
// (Certifier.cpp), a leaf's from its construction. Every rule is a lemma:
// - a leaf at σ₁ (Leaf::sigma1): lo = α; an isometry or a co-isometry: lo = 1;
// - a scale by s: |s|·lo; a ⊗: the product of its factors' lo; a ⊕: its block's lo;
// - a product U·A·V with U an isometry and V a co-isometry: lo(A);
// - a sum A + B: lo(A) − α(B), and lo(B) − α(A) (the reverse triangle inequality; a negative bound is a true one);
// - the weighted blocks Σ_k E(r_k, s_k) ⊗ X_k: the compression to one pair (r, s), lo(Σ_{k at (r, s)} X_k), where one
//   term is there;
// - a circulant (CertifierSymbols.cpp, CertifierCharacters.cpp): its symbol's modulus at the characters t = 0, t = π
//   and 2π·p/2^j, and its mean square over the frequencies (Parseval); its symbol's supremum is an hi;
// - an entry (CertifierEntries.cpp): σ₁ ≥ |M[p, q]|, at a comprehension's corners;
// - the result's class only: the Rayleigh quotient |xᴴMx|/‖x‖² of
//   witness vectors (CertifierWitnesses.cpp: tensors of uniform, alternating and plane-wave profiles, plain, tapered or
//   on a box; yᴴMx a fold over one e-node of each class, CertifierForms.cpp, else x pushed through the class's
//   matrix, CertifierApply.cpp), and the Ritz bound over two or three of them (CertifierRitz.cpp, Ritz.h);
// - an upper bound below α: a symbol's supremum (CertifierCharacters.cpp, SymbolSup.h).
// A rule takes each part's strongest bound, at least 0 (best()).

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string_view>

#include "Certify/Facts.h"
#include "Certify/Failures.h"
#include "Certify/Ordering.h"
#include "Certify/Ring.h"
#include "Certify/SharedAnswers.h"
#include "Certify/Vector.h"
#include "Certify/WitnessForm.h"
#include "Construct/StateTerm.h"
#include "Select/Selection.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::certify {

// What the certificates of one compile's sizes share: the answers that read no size (yᴴMx's closed forms by class and
// witness, a class's extents, a comprehension's entries with some components given, the vectors pushed through a
// class's matrix, the decider's interval orders and the classes' circulant symbols). A completed answer serves every
// size on this domain. A cut leaves the question open.
struct CertifierMemos {
  CertifierMemos(select::Selector &selector, math::ExactExprs &x)
      : symbolReader(selector.graph(), selector.queries(), x), symbols(x.context()), forms(x.context()),
        extents(x.context()), fixedEntries(x.context()), through(x.context()), orders(x.context()) {}

  using CornerBounds = llvm::DenseMap<std::uint32_t, std::vector<Bound>>;
  // The symbolic corner readings use the compilation allowance before any target certificate starts.
  void prepareCorners(select::Selector &selector, math::ExactExprs &exact);
  std::optional<CornerBounds> cornerBounds;

  Failures failures; // the first error of the algebra that was no refusal (Failures.h)
  saturate::ClassSymbols symbolReader;
  SharedAnswers<std::uint32_t, std::optional<saturate::ClassSymbol>> symbols; // by class
  SharedAnswers<std::pair<std::uint32_t, std::string>, std::optional<Form>> forms;
  SharedAnswers<std::uint32_t, std::optional<std::vector<math::PolyId>>> extents;
  SharedAnswers<std::pair<std::uint32_t, Fixed>, std::optional<Entries>> fixedEntries; // by node and fixed values
  // push's results, by class and vector (key): a success is the class's matrix times the vector whatever node gave it,
  // so a summand shared by several sums (X + X, a chain of them) is pushed once; a failure is kept where it read no
  // push still being made (SharedAnswers::Making::keep: asked from outside that cycle, the class may push)
  SharedAnswers<std::pair<std::uint32_t, std::string>, std::optional<Vector>> through;
  OrderMemo orders; // the decider's answers about the sizes of intervals, shared by every push
};

// The certificate at one requested size: every class's and every realization's facts, and every choice among bounds,
// made at that size (BoundValues). It reads symbolic answers from the compile's CertifierMemos.
class Certifier {
public:
  // `cap`: the most bounds a class keeps of each kind (Budget::candidates_per_class); `size`: the size certified.
  Certifier(select::Selector &selector, math::ExactExprs &x, std::uint64_t cap, const math::Names &names,
            std::size_t sizeSlot, CertifierMemos &memos)
      : selector_(selector), x_(x), cap_(cap), values_(x, memos.failures, names, selector.sizes().fixedNames()),
        sizeSlot_(sizeSlot), failures_(memos.failures), symbolReader_(memos.symbolReader), symbols_(memos.symbols),
        forms_(memos.forms), extents_(memos.extents), fixedEntries_(memos.fixedEntries), through_(memos.through),
        orders_(memos.orders), cornerBounds_(memos.cornerBounds) {}
  Certifier(const Certifier &) = delete;
  Certifier &operator=(const Certifier &) = delete;
  Certifier(Certifier &&) = delete;
  Certifier &operator=(Certifier &&) = delete;

  // The witnesses tried: components of the matrix's index at most this many (2^4 vectors of the uniform and the
  // alternating profile), tapered ones only up to this many components (4^2 combinations); of those, the best this many
  // kept as bounds (Ritz over at most 8 candidates).
  static constexpr std::size_t kWitnessComponents = 4;
  static constexpr std::size_t kTaperedComponents = 2;
  static constexpr std::size_t kRitzCandidates = 8;
  // The combinations of profiles tried at most (a push through a product of finite elements costs a few reads each).
  static constexpr std::size_t kMostWitnesses = 64;
  // The Ritz bound is tried over subsets of this many of the best candidates of one kind (C(4, 2) + C(4, 3) = 10
  // subsets, each a determinant of at most 3 × 3).
  static constexpr std::size_t kRitzPool = 4;

  // The finest fraction of the turn a character is taken at: 2^−8, fine enough that a derivative stencil's bound loses
  // under a part in a hundred.
  static constexpr unsigned kCharacterBits = 8;
  // The trace bounds of a Toeplitz matrix with ends (CertifierTrace.cpp): the powers k = 1 … kTraceOrders of A^H A, for
  // offsets up to kTraceReach (the exact traces are those of matrices of 2k·reach, +1 and +2 rows: 74 at the most).
  static constexpr unsigned kTraceOrders = 3;
  static constexpr std::int64_t kTraceReach = 12;
  // The frequencies' starts are the extremes {0, π}^r: all of them while there are at most this many components
  // (2^6 = 64 starts), else the two uniform ones.
  static constexpr std::size_t kExhaustiveStarts = 6;

  // The rules, by name, for a result whose lo is unknown (the report's `tried`).
  static constexpr std::array<std::string_view, 17> kRules{
      "a leaf at σ₁",
      "an isometry",
      "a scale",
      "⊗",
      "⊕",
      "a product with isometric factors",
      "a sum's reverse triangle",
      "the blocks' compression to a pair",
      "a circulant's symbol at a character (t = 0, t = π or a fraction of the turn), and its mean square",
      "a product state's expectation (windows of distinct qubits)",
      "an entry at a comprehension's corner",
      "a whole row or column of unit-modulus entries",
      "the entry total between uniform vectors",
      "the uniform vector of a matrix with constant row and column sums",
      "the trace bound of a Toeplitz matrix with ends, k = 1, 2, 3",
      "the Rayleigh quotient of a witness vector",
      "Ritz over two or three witness vectors"};

  // The facts of c's class: its members' (its frontier), joined.
  const Facts &of(saturate::ClassId c);
  // A cut root witness search can use answers other sizes completed, within the remainder of this size's guard.
  [[nodiscard]] bool witnessesWereCut() const { return witnessesCut_; }
  // Add the root's completed witness proofs. Returns whether any new proofs were added.
  bool findWitnesses(saturate::ClassId root);
  // The members of c's frontier this size keeps on its own (Selector::frontierAtSize), whose facts are the class's.
  const std::vector<select::RealizationRef> &frontierOf(saturate::ClassId c);
  // One member's: the rule of its operator on its parts' classes' facts.
  Facts member(const select::Realization &p);
  // The bounds' values at the size, which the facts were joined by.
  [[nodiscard]] BoundValues &values() { return values_; }
  // The first error of the algebra that was no refusal (Failures.h): an internal error to report.
  [[nodiscard]] Failures &failures() { return failures_; }

private:
  // of's and member's steps on the shared frames, with those of the walkers below, a part's or a class's facts asked
  // as a child: a product's realization nests one level per factor, and its classes with it. `outermost`: c is the
  // class of() was asked for, not a part's.
  Traversal<const Facts *> ofStep(saturate::ClassId c, bool outermost);
  Traversal<Facts> memberStep(const select::Realization &p);
  // The product over the parts of their row (or column) sums, `sum`, none unless every part has one.
  Traversal<std::optional<math::XId>> productOfSumsStep(const select::Realization &p,
                                                        std::optional<math::XId> Facts::*sum);
  // A part's facts: its own, and its class's where it is a member of the class's frontier (a part a combinator built
  // in its parent's class, a prefix of an n-ary ⊗ or a blocks' term, denotes less than the class's matrix)
  Traversal<Facts> partStep(const select::Realization &p);
  // `other`'s facts into `into`: a bound kept unless one there dominates it at the size, and those it dominates
  // dropped, at most `cap_` (Budget::candidates_per_class).
  void join(Facts &into, const Facts &other);
  // True when the whole-row or whole-column proof also covers every corner.
  bool readEntryMass(const normalize::Term &term, const normalize::Env &env, Facts &out);
  void uniformBound(saturate::ClassId c, Facts &out);
  // The strongest of the lower bounds (Facts.h; each is a bound, the choice is only which to carry on), as max(0, lo)
  // where it is not at least 0 by its form, so that every rule's parts' bounds are at least 0 (σ₁ is: a product of
  // two reverse triangles below 0 would be above it); none where none is positive at any target.
  std::optional<Bound> best(const std::vector<Bound> &lo);
  // The window forms of a realization (Leaf::state) a product state's expectation is taken from: a leaf's own, a
  // scale's multiplied, a sum's both (none if either part has none); none for the other operators.
  Traversal<std::vector<construct::StateTerm>> statesStep(const select::Realization &p);
  // The weighted blocks Σ_k E(r_k, s_k) ⊗ X_k of a sum of c (nothing else summed): the compression to each pair.
  Traversal<std::monostate> blocksStep(saturate::ClassId c, Facts &out);
  // The boxes the program's predicates cut (a bound of a pairing that is no end of the range): their upper ends, each
  // with the extent of the component it bounds, and the longest shift of any pairing (a witness on a
  // box).
  struct Boxes {
    std::vector<math::PolyId> uppers;
    std::map<std::uint32_t, math::PolyId> extents; // by upper
    math::Integer reach;                           // the largest |offset|, exactly: an offset may be any integer
  };
  Boxes boxesOf(saturate::ClassId c);
  void collectBoxes(saturate::ClassId c, std::set<std::uint32_t> &seen, Boxes &into);
  // A witness and its Rayleigh quotient |xᴴMx|/‖x‖² as a bound.
  struct Candidate {
    Witness w;
    std::string name; // the witness's, for the report
    Bound bound;
  };
  // A class all of whose nodes are scales denotes s times the matrix below them, and σ₁(s·A) = |s|·σ₁(A): a witness's
  // quotient and a Ritz value of s·A are |s| times those of A. `cls`: the class below c's scales, reached through the
  // first scale of each class (c itself where it holds another node; a class met again ends the walk); `modulus`:
  // |s|, the product of the factors' moduli (none where c holds another node).
  struct BelowScales {
    saturate::ClassId cls;
    std::optional<math::XId> modulus;
  };
  BelowScales belowScales(saturate::ClassId c);
  // Whether every node of c is a scale (s·A for some class A).
  [[nodiscard]] bool holdsOnlyScales(saturate::ClassId c) const;
  // A bound of the matrix below the scales as one of the scaled matrix: times the modulus.
  math::XId scaledBack(const BelowScales &below, math::XId value);
  // The Ritz bounds (Ritz.h) over two and three of the `found` candidates of one turn on each component, their forms
  // read below the scales: the best of each size, ranked there (one modulus for all), as the scaled matrix's bound
  // (times the modulus; χ the matrix's below, ritzModulus beside it), each noted as it is found
  // (BoundValues::noteBound) (CertifierRitz.cpp).
  std::vector<Bound> ritzBounds(const BelowScales &below, const std::vector<math::PolyId> &extents,
                                const std::vector<Candidate> &found);
  // c's matrix's quotient |xᴴMx|/‖x‖² for the candidate witnesses (CertifierWitnesses.cpp): the Rayleigh quotients of
  // the uniform and the alternating vector on each component, plain and tapered; the strongest at the size kept.
  void witnesses(saturate::ClassId c, Facts &out);
  void witnessesIn(saturate::ClassId c, Facts &out, const std::vector<math::PolyId> &extents,
                   const std::optional<Symbol> &shifts);
  // The witness search's decision scope, on one account of decision_steps: closed while a bound it found is noted
  // (noteFound) and opened again on the same account after (CertifierWitnesses.cpp).
  struct WitnessSearch;
  // A lower bound the witness search found, noted now (BoundValues::noteBound) with the search's decision scope
  // closed: ranking it against the strongest noted is the certificate's work and none of the search's
  // decision_steps, so that what the search finds within an allowance of decision_steps is what it would find with
  // nothing noted. A search already cut notes nothing more (its scope stays closed to further work).
  void noteFound(const Bound &bound);
  // yᴴMx for the witnesses y = left and x = right, folded over one e-node of c's class that sums in closed form, else
  // x pushed through the class's matrix where a member is a product or a comprehension that reads only with its small
  // components given values (memoized by class and witness); none otherwise.
  std::optional<Form> form(saturate::ClassId c, const Witness &left, const Witness &right);
  // form's steps on the shared frames, and the form made (a scale's or a sum's of its children's, at any depth)
  Traversal<std::optional<Form>> formStep(saturate::ClassId c, const Witness &left, const Witness &right);
  Traversal<std::optional<Form>> makeFormStep(saturate::ClassId c, const Witness &left, const Witness &right);
  // c's matrix as a Toeplitz matrix with ends, Σ_d c_d·S^d truncated to the range (a plain shift over the whole range
  // in each term of a comprehension node), as the symbol of its shifts; none otherwise.
  std::optional<Symbol> toeplitz(saturate::ClassId c, math::PolyId extent);
  // The trace bounds σ₁ ≥ (tr((AᴴA)^k)/N)^(1/2k) of a Toeplitz matrix with ends A on N rows: tr is exactly a·N + b from
  // N = 2k·reach on, its coefficients those of three small matrices (CertifierTrace.cpp); appended to out.lo.
  void traceBounds(const Symbol &symbol, Ordering &order, Facts &out);
  // The fraction p/2^kCharacterBits of the turn where the symbol is largest at the size: the tapered plane
  // wave's frequency.
  std::optional<math::Rational> symbolTurn(const Symbol &symbol);
  // v pushed through the matrices of class c (CertifierApply.cpp; Vector.h): a comprehension with its small components
  // enumerated, a scale, a sum, a product from its last factor; none where no member does.
  std::optional<Vector> push(saturate::ClassId c, const Vector &v);
  // push's steps on the shared frames, and push's made: v through the first of c's nodes that gives it
  Traversal<std::optional<Vector>> pushStep(saturate::ClassId c, const Vector &v);
  Traversal<std::optional<Vector>> pushThroughNodesStep(saturate::ClassId c, const Vector &v);
  std::optional<Vector> pushComp(saturate::NodeId n, const Vector &v);
  // One large row component's profile out of a column's: through a pairing (shifted, wrapped where periodic) or a
  // separation (summed, a power out); the factor the term's coefficient takes (its phase, its sums), or that the term
  // vanishes where an interval it lives on is empty (decided, its thresholds joined into `from`).
  std::optional<Through> throughPairing(const Pairing &g, const Support &f, math::PolyId rowExtent,
                                        math::PolyId colExtent, Ordering &order, Thresholds &from);
  // yᴴMx for c's matrix M as ⟨y, Mx⟩, x pushed through M (push: a product A₁(⋯A_k x), a comprehension that reads
  // only with its small components given values, a sum of such).
  std::optional<Form> throughPush(saturate::ClassId c, const Witness &left, const Witness &right);
  // A comprehension node's entries with some components given values, none given its whole entries (read once each).
  std::optional<Entries> entriesFor(saturate::NodeId n, const Fixed &fixed);
  // Some comprehension node at or below c, whose scope the orders of polynomials in the parameters are asked in.
  std::optional<saturate::NodeId> anchorOf(saturate::ClassId c, std::set<std::uint32_t> &seen);
  // c's matrix's ranges, where its rows and columns are the same ones (a witness serves both sides).
  std::optional<std::vector<math::PolyId>> extentsOf(saturate::ClassId c);
  // A comprehension of c's entries at its corners (CertifierEntries.cpp): σ₁ ≥ |M[p, q]|.
  void entries(saturate::ClassId c, Facts &out);
  // c's matrix as a circulant (Facts.h's Symbol), through one of its nodes: a periodic stencil (Stencil.h), a ⊗, a sum
  // on the same moduli, a scale; none where no node gives one.
  std::optional<Symbol> symbolOf(saturate::ClassId c);
  // The characters at the fractions p/2^j, 2 ≤ j ≤ kCharacterBits, of the turn (CertifierCharacters.cpp): each j the
  // best frequency on the grid of 2^j, a bound from where every modulus is divisible by 2^j.
  void characters(const Symbol &symbol, Facts &out);
  // An upper bound from the symbol's supremum (one variable, rational coefficients at this compilation's consts).
  void supremum(const Symbol &symbol, Facts &out);
  // The circulant's lo: |a(t)| at the characters t = 0 and t = π on every component (π where each modulus is even: a
  // number, or 2^p for a parameter p, from p ≥ 1).
  void circulant(const Symbol &symbol, Facts &out);
  // t's sign by its form and its magnitude: positive by positive_form, negative as a product of numbers whose product
  // is negative and positive factors (its magnitude the product with the numbers' modulus); none otherwise.
  [[nodiscard]] std::optional<std::pair<bool, math::XId>> signedForm(math::XId t);

  select::Selector &selector_;
  math::ExactExprs &x_;
  std::uint64_t cap_;
  BoundValues values_;
  bool witnessesCut_ = false;
  WitnessSearch *search_ = nullptr; // the witness search under way (witnesses()), none outside it
  std::size_t sizeSlot_;            // the slot for reading this size's frontier
  // the size's own facts: each class's, and each realization once (a part many parents share), by address: every
  // realization outlives the report (the selector holds them while it is written), so no address is reused under the
  // map
  std::map<std::uint32_t, Facts> classes_;
  std::map<const select::Realization *, Facts> members_;
  std::map<const select::Realization *, std::vector<construct::StateTerm>> states_; // statesStep's, likewise
  std::map<std::uint32_t, std::vector<select::RealizationRef>> frontiers_;          // frontierOf's, by class
  std::set<std::uint32_t> open_;    // the classes being joined: a part of one of them is taken alone
  std::set<std::uint32_t> pushing_; // the classes a vector is being pushed through
  // the compile's (CertifierMemos)
  Failures &failures_;
  Ring ring_{x_.context(), failures_}; // the certificate's polynomial arithmetic
  saturate::ClassSymbols &symbolReader_;
  SharedAnswers<std::uint32_t, std::optional<saturate::ClassSymbol>> &symbols_;
  SharedAnswers<std::pair<std::uint32_t, std::string>, std::optional<Form>> &forms_;
  SharedAnswers<std::uint32_t, std::optional<std::vector<math::PolyId>>> &extents_;
  SharedAnswers<std::pair<std::uint32_t, Fixed>, std::optional<Entries>> &fixedEntries_;
  SharedAnswers<std::pair<std::uint32_t, std::string>, std::optional<Vector>> &through_;
  OrderMemo &orders_;
  const std::optional<CertifierMemos::CornerBounds> &cornerBounds_;
};

} // namespace marble::certify
