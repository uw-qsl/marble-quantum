#pragma once

// Reads a comprehension's entry as an operator on the few qubits it names (see Anchored.h). The reader is split over
// AnchoredEntry.cpp (the terms), AnchoredEntryWindow.cpp (the positions and the window) and AnchoredEntryDigits.cpp
// (the digit maps).

#include "Construct/Anchored.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {

// An entry term (EntryTerm) is coef·[bit p = v for each (p, v)]·(−1)^(Σ bit p, p in signs)·(−1)^(parity below
// prefix)·[i = j xor mask]. A DigitMap replaces the pin by [i = j with the digit of bits[0] (least significant) …
// bits[d−1] (anchor indices) replaced by image[digit]]: a map of those d bits alone, a bijection of their 2^d values.
struct DigitMap {
  std::vector<std::size_t> bits;
  std::vector<std::uint32_t> image;
};

struct EntryTerm {
  math::XId coef;
  std::vector<std::pair<std::size_t, bool>> conds;
  std::vector<std::size_t> signs;
  std::vector<std::size_t> prefixes;
  std::optional<std::vector<bool>> pin; // per position: flipped (odd times in the term); none: no pin yet
  std::optional<DigitMap> digit;        // or the pin is a digit's map (and there is no flip)
};
using EntryTerms = std::vector<EntryTerm>;

class EntryReader {
public:
  EntryReader(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, const Scope &scope,
              math::PolyId width)
      : cx_(cx), x_(cx.exact), comp_(comp), env_(env), scope_(scope), width_(width) {}

  mlir::FailureOr<std::optional<Factor>> read(math::ExprId entry);

private:
  using Read = mlir::FailureOr<std::optional<EntryTerms>>;
  [[nodiscard]] const math::Formulas &formulas() const { return cx_.queries.formulas(); }
  [[nodiscard]] bool closed(math::ExprId e) const {
    return !math::reads_free(formulas(), e) && math::free_bound(formulas(), e) == 0;
  }
  [[nodiscard]] math::XId number(std::int64_t v) const { return x_.number(math::Rational(v)); }
  [[nodiscard]] static Read decline() { return std::optional<EntryTerms>(); }
  [[nodiscard]] Read single(EntryTerm t) const { return std::optional(EntryTerms{std::move(t)}); }
  [[nodiscard]] EntryTerm unit() const {
    return EntryTerm{.coef = number(1), .conds = {}, .signs = {}, .prefixes = {}, .pin = {}, .digit = {}};
  }

  Read terms(math::ExprId e);
  // terms' and product's steps on the shared frames: formulas nested at any depth.
  Traversal<Read> termsStep(math::ExprId e);
  Traversal<Read> productStep(const std::vector<math::ExprId> &factors);
  Read bracket(const math::Formula &node);
  Read sign(const math::Formula &node);
  mlir::FailureOr<std::optional<std::size_t>> position(math::ExprId p);
  // the position of `where` + k
  mlir::FailureOr<std::optional<std::size_t>> positionAt(math::ExprId where, unsigned k);
  mlir::FailureOr<std::optional<std::size_t>> bitPosition(math::ExprId e);
  mlir::FailureOr<std::optional<std::vector<bool>>> mask(math::ExprId e);
  // c << p, or a positive literal c (c << 0): the positions of c's bits from p appended to `into`; false where e is
  // neither, or c has too many bits
  mlir::FailureOr<bool> literalFlips(math::ExprId e, std::vector<std::size_t> &into);
  // whether the positions `at` name different qubits at every index of the scope (no two equal, each pair decided
  // apart): a sum of their bits is then their exclusive-or, a sum where two meet carries
  mlir::FailureOr<bool> apart(const std::vector<std::size_t> &at);
  // j − (D·B) + (E(D)·B) with D = (j div B) mod M, B = c^e or 1 << e, M = 2^d, c = 2^s: the digit of d bits at position
  // s·e replaced by E(D), E a closed map of D alone and a bijection of [0, M).
  mlir::FailureOr<std::optional<DigitMap>> digitMap(math::ExprId e);
  mlir::FailureOr<std::optional<std::size_t>> prefix(math::ExprId e);
  Read multiply(const EntryTerms &a, const EntryTerms &b) const;
  mlir::FailureOr<std::optional<Factor>> window(const EntryTerms &all);

  MatchContext &cx_;
  math::ExactExprs &x_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
  const Scope &scope_;
  math::PolyId width_;
  std::vector<Anchor> anchors_; // the window's positions, in the order met
};

} // namespace marble::construct
