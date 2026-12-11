#pragma once

// Turning a weight's monomials into Walsh-sum groups: each group's side conditions are decided (WalshSumChecks.cpp),
// and the monomials are expanded into Walsh terms with like terms added (WalshSumExpand.cpp).

#include "Construct/WalshSumReader.h"

namespace marble::construct {

// The questions about a window, decided on the domain.
class WalshChecker {
public:
  WalshChecker(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, math::PolyId rows)
      : cx_(cx), comp_(comp), env_(env), ctx_(cx.queries.context()), rows_(rows) {}

  // The group of a monomial, or nullopt where one of its windows is not decided inside the register at every size, or
  // its extent is not decided at least 1.
  mlir::FailureOr<std::optional<SignProduct>> group(const Mono &m);
  // p ≥ c decided (false: not decided, so not this class)
  mlir::FailureOr<bool> atLeast(math::PolyId p, std::int64_t c);
  [[nodiscard]] math::PolyId number(std::int64_t v) const { return ctx_.constant(math::Rational(v)); }
  [[nodiscard]] bool is(math::PolyId p, std::int64_t v) const { return ctx_.constant_value(p) == math::Rational(v); }
  [[nodiscard]] MatchContext &context() const { return cx_; }

private:
  // The window's last bit lies in the register: 2^last < m.
  mlir::FailureOr<bool> inside(math::PolyId last);
  mlir::FailureOr<std::optional<math::PolyId>> lastBit(const ReadForm &f, math::PolyId extent);

  MatchContext &cx_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
  math::Context &ctx_;
  math::PolyId rows_;
};

// The monomials like terms added: the same forms (in either order) under the same extent.
std::vector<Mono> likeTerms(math::ExactExprs &x, const std::vector<Mono> &monos);

// A hash of a term's forms and extent that does not depend on their order or their starts: monomials that could be like
// terms share it (a lookup, never an order).
std::size_t formsHash(const std::vector<ReadForm> &forms, const std::optional<math::PolyId> &extent);

// The Walsh terms of the monomials, like terms added: one constant, then singles and pairs of pure windows (c0 = 0,
// u = 1), where windows that run over a full period of a cycle are one family whatever their offset (the singles of
// x_k and x_(k+1) mod L are the same Z's, and a pair depends only on its distance). A window whose cycle offset is
// not decided keeps its own key.
mlir::FailureOr<std::vector<Mono>> expandWalsh(WalshChecker &checker, const std::vector<Mono> &monos);

} // namespace marble::construct
