// Closed forms of isum for evaluate, by power sums (OpenPoly.h): a body that is a polynomial in the bound variable sums
// to a polynomial in the extent, component by component, so a sum is evaluated without visiting its terms. Nested sums
// compose, also when an inner extent is a polynomial (not only an affine form) in the variables outside it. Bodies
// with floors of affine forms are summed over polytopes instead (Lowering.cpp).

#include <algorithm>
#include <format>

#include "Evaluator.h"

namespace marble::math::detail {

// isum[E_1, ..., E_k](body). An extent that depends on an outer summed variable must be >= 0 on the whole box of outer
// values (S_a(E) is the sum only for E >= 0), and have integer coefficients; otherwise the sum is not closed here.
Traversal<std::expected<std::optional<OpenPoly>, Error>> Evaluator::closedSumFrame(const Symbol &data) {
  const std::size_t width = data.args.size() - 1;
  std::vector<OpenPoly> extents;
  std::vector<std::optional<Integer>> maxima;
  for (std::size_t i = 0; i < width; ++i) {
    MARBLE_CO_TRY(extent, (co_await visit(&Evaluator::openFrame, this, data.args[i])));
    if (!extent.has_value()) {
      co_return std::nullopt;
    }
    if (const std::optional<Rational> c = extent->constant(); c.has_value()) {
      if (!c->is_integer()) {
        co_return fail(ErrorCode::misuse, std::format("an extent of isum, {}, has the value {}, not an integer",
                                                      ctx_.text(data.args[i]), c->text()));
      }
      if (c->sign() <= 0) {
        co_return OpenPoly(); // an empty range
      }
      maxima.push_back(c->numerator() - Integer(1));
    } else {
      MARBLE_CO_TRY(range, bounds(*extent, slot_max_, meter_));
      const bool integral = std::ranges::all_of(extent->terms(), [](const auto &t) { return t.second.is_integer(); });
      if (!range.has_value() || range->low.sign() < 0 || !integral) {
        co_return std::nullopt;
      }
      maxima.push_back(floor(range->high) - Integer(1));
    }
    extents.push_back(*extent);
  }
  const std::size_t first = slot_max_.size();
  slot_max_.insert(slot_max_.end(), maxima.begin(), maxima.end());
  binders_.push_back(Level{.first_slot = first, .width = width});
  std::expected<std::optional<OpenPoly>, Error> body = (co_await visit(&Evaluator::openFrame, this, data.args.back()));
  binders_.pop_back();
  slot_max_.resize(first);
  if (!body.has_value() || !body->has_value()) {
    co_return body;
  }
  OpenPoly out = **std::move(body);
  for (std::size_t j = width; j-- > 0;) {
    MARBLE_CO_ASSIGN_OR_RETURN(out, sum_out(out, first + j, extents[j], meter_));
  }
  co_return out;
}

} // namespace marble::math::detail
