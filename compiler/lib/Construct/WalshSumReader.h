#pragma once

// A weight read as a polynomial in the signs of x's bits, before it is grouped: a sum of monomials, each a closed
// coefficient times at most two windows of bits, under a sum over a family index when it has one. The reader lives in
// WalshSumRead.cpp (the structure) and WalshSumAtoms.cpp (the atoms).

#include <cstdint>
#include <map>
#include <optional>
#include <utility>

#include "Construct/WalshSum.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {

constexpr std::size_t kMostForms = 2; // the degree of the polynomial in the signs

// A window while it is read, its sizes as polynomials in the parameters.
struct ReadForm {
  math::XId c0;
  math::XId u;
  bool doubling = false;
  math::PolyId n;
  math::PolyId start;
  math::PolyId step;
  std::optional<math::PolyId> modulus;
  friend bool operator==(const ReadForm &, const ReadForm &) = default;
};

// coef·F₁·F₂, under a sum over `extent` many k when there is one.
struct Mono {
  math::XId coef;
  std::vector<ReadForm> forms;
  std::optional<math::PolyId> extent;
};
using Poly = std::vector<Mono>;
using Read = mlir::FailureOr<std::optional<Poly>>;

// g, a weight reading the variable `variable` (the register's), as a polynomial in the signs of its bits; nullopt where
// it is none. failure() after a diagnostic.
Read readPoly(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, math::ExprId g,
              const std::string &variable);

class Reader {
public:
  Reader(MatchContext &cx, const normalize::Term &comp, std::string variable)
      : cx_(cx), comp_(comp), x_(cx.exact), ctx_(cx.queries.context()), variable_(std::move(variable)) {}

  Read read(math::ExprId e, const normalize::Env &env);

private:
  // where a window starts for the family index k: start + step·k, or that modulo a closed size
  struct Position {
    math::PolyId start;
    math::PolyId step;
    std::optional<math::PolyId> modulus;
  };

  [[nodiscard]] const math::Formulas &formulas() const { return cx_.queries.formulas(); }
  [[nodiscard]] bool closed(math::ExprId e) const {
    return !math::reads_free(formulas(), e) && math::free_bound(formulas(), e) == 0;
  }
  [[nodiscard]] math::XId number(std::int64_t v) const { return x_.number(math::Rational(v)); }
  [[nodiscard]] Poly constant(math::XId c) const { return {Mono{.coef = c, .forms = {}, .extent = std::nullopt}}; }
  [[nodiscard]] static Read decline() { return std::optional<Poly>(); }

  mlir::FailureOr<std::optional<Position>> position(math::ExprId p, const normalize::Env &env);
  Read bitForm(math::ExprId p, const normalize::Env &env, bool one);
  Read window(math::ExprId e, const normalize::Env &env);
  Read windowSum(const math::Formula &sum, const normalize::Env &env);
  // read's and family's steps on the shared frames: formulas nested at any depth.
  Traversal<Read> familyStep(math::ExprId e, const math::Formula &sum, const normalize::Env &env);
  Traversal<Read> readStep(math::ExprId e, const normalize::Env &env);
  Read product(const std::vector<Poly> &factors);
  Read ofForm(const Position &pos, math::PolyId n, bool doubling, bool zeroBit);

  MatchContext &cx_;
  const normalize::Term &comp_;
  math::ExactExprs &x_;
  math::Context &ctx_;
  std::string variable_;
  std::optional<math::SymbolId> probe_; // the family index, inside a sum over one
  // ofForm's coefficients, the same for every form of one width: half the sum of its weights, by the width and whether
  // they double, and −1/2. Made once a reading, not once a bit: a weight of k bits reads k forms.
  std::map<std::pair<std::uint32_t, bool>, math::XId> halfOfWeights_;
  std::optional<math::XId> minusHalf_;
};

} // namespace marble::construct
