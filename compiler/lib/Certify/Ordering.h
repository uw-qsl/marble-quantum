#pragma once

// Orders of polynomials in the parameters, decided on the domain or from a threshold: which of two
// bounds is the greater for every size of interest, so that an interval's ends are single polynomials.

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "Certify/Facts.h"
#include "Certify/Failures.h"
#include "Certify/Ring.h"
#include "Certify/SharedAnswers.h"
#include "Normalize/Queries.h"

namespace marble::certify {

// The answers of atLeastZero, by polynomial. Only a polynomial in the parameters alone is kept: it means the same
// wherever it is asked, where a polynomial with a variable of one comprehension's scope may not in another's.
// The decider's answers about polynomials in the parameters alone, by polynomial (SharedAnswers.h's rules).
using OrderMemo = SharedAnswers<std::uint32_t, std::optional<Thresholds>>;

// How an interval [lower, upper) lies: lower ≤ upper (filled; Faulhaber's F(upper) − F(lower) is the sum), or upper ≤
// lower (empty: the sum over it is 0, where F(upper) − F(lower) is minus the sum over [upper, lower)).
enum class Span : std::uint8_t { filled, empty };

// Asks about polynomials in comp's scope, under the families `env` names; the answers are kept in `memo` (a witness's
// pushes ask the same few questions again and again).
class Ordering {
public:
  Ordering(normalize::Queries &queries, Failures &failures, const normalize::Term &comp, const normalize::Env &env,
           OrderMemo &memo)
      : q_(queries), failures_(failures), ctx_(queries.context()), ring_(ctx_, failures), comp_(comp), env_(env),
        memo_(memo) {}

  // The thresholds from which diff ≥ 0: none needed (an empty map) where it is decided on the whole domain or is a
  // number at least 0; else the least value of the one parameter it reads from which the decider settles it
  // (leastFrom, Decided.h); nullopt where neither is shown.
  std::optional<Thresholds> atLeastZero(math::PolyId diff);
  // The thresholds from which p > 0, p being integer-valued (a norm squared, a count): p − 1 ≥ 0.
  std::optional<Thresholds> positive(math::PolyId p);
  // Whether diff ≥ 0 on the whole domain.
  bool always(math::PolyId diff);
  // Whether [lower, upper) is filled or empty, from the thresholds joined into `from`; nullopt where neither is shown.
  std::optional<Span> span(math::PolyId lower, math::PolyId upper, Thresholds &from);
  // The intersection of the intervals [lower, upper) over the candidates: the greatest lower end and the least upper
  // end, decided pairwise, and whether the result is filled or empty (a sum over it is Faulhaber's difference of the
  // ends only if filled); the thresholds joined into `from`; nullopt where an order is not shown.
  struct Interval {
    Span span;
    math::PolyId lower;
    math::PolyId upper;
  };
  std::optional<Interval> intersect(const std::vector<math::PolyId> &lowers, const std::vector<math::PolyId> &uppers,
                                    Thresholds &from);
  // The greatest (or least) of the candidates, decided pairwise, the thresholds joined into `from`.
  std::optional<math::PolyId> extreme(const std::vector<math::PolyId> &candidates, bool greatest, Thresholds &from);

private:
  normalize::Queries &q_;
  Failures &failures_;
  math::Context &ctx_;
  Ring ring_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
  OrderMemo &memo_;
};

} // namespace marble::certify
