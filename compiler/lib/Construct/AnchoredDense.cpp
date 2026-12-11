// The dense route (AnchoredPlan.h): the family's body, the sum over its monomials of the product of their factors, is
// formed as one 2^c × 2^c operator on the window of c qubits its anchors name and built as a dense core. The window's
// qubits are gathered by controlled swaps, which reach any qubit, so this route also takes strides other than 1.

#include "Construct/AnchoredDistinct.h"
#include "Construct/AnchoredPlan.h"
#include "Construct/AnchoredWindow.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

namespace marble::construct {

using math::XId;

namespace {

using Matrix = std::vector<std::vector<XId>>;

class Dense {
public:
  Dense(MatchContext &cx, const normalize::Env &env, const FamilyGroup &g)
      : cx_(cx), x_(cx.exact), env_(env), g_(g), ctx_(cx.queries.context()),
        comp_(cx.queries.terms().at(g.monomials.front().comp)) {}

  mlir::FailureOr<std::optional<DenseWindow>> plan();

private:
  [[nodiscard]] XId n(std::int64_t v) const { return x_.number(math::Rational(v)); }
  // The window's anchors: those of every factor, once each; false where a factor is a prefix parity.
  [[nodiscard]] bool collect();
  [[nodiscard]] Matrix embed(const Local &f) const;
  [[nodiscard]] Matrix times(const Matrix &a, const Matrix &b) const;

  MatchContext &cx_;
  math::ExactExprs &x_;
  const normalize::Env &env_;
  const FamilyGroup &g_;
  math::Context &ctx_;
  const normalize::Term &comp_;
  std::vector<Anchor> anchors_;
};

bool Dense::collect() {
  for (const Monomial &m : g_.monomials) {
    for (const Factor &f : m.factors) {
      const auto *local = std::get_if<Local>(&f);
      if (local == nullptr || local->earlierQubitSign) {
        return false; // a leftover earlier-qubit sign spans more than a fixed window
      }
      for (const Anchor &a : local->anchors) {
        if (!std::ranges::contains(anchors_, a)) {
          anchors_.push_back(a);
        }
      }
    }
  }
  return !anchors_.empty();
}

// The factor on the whole window: identity beside its qubits.
Matrix Dense::embed(const Local &f) const { return embedWindow(f.core, f.anchors, anchors_, n(0)); }

Matrix Dense::times(const Matrix &a, const Matrix &b) const { return windowProduct(x_, a, b); }

mlir::FailureOr<std::optional<DenseWindow>> Dense::plan() {
  if (!collect()) {
    return std::optional<DenseWindow>();
  }
  const std::size_t c = anchors_.size();
  // the window's 2^c × 2^c matrix within Budget::value_size, and dense's own limit
  if (!windowFits(c, cx_) || !denseWidthsIfFits(cx_, {math::power2(c)}, {math::power2(c)}, "anchored dense")) {
    return std::optional<DenseWindow>();
  }
  for (std::size_t i = 0; i < c; ++i) {
    for (std::size_t j = i + 1; j < c; ++j) {
      MARBLE_CHECK(apart, distinctAnchors(cx_, comp_, env_, g_, anchors_[i], anchors_[j]));
      if (!*apart) {
        return std::optional<DenseWindow>();
      }
    }
  }
  const std::uint64_t size = std::uint64_t{1} << c;
  Matrix sum(size, std::vector<XId>(size, n(0)));
  for (const Monomial &m : g_.monomials) {
    Matrix product(size, std::vector<XId>(size, n(0)));
    for (std::uint64_t k = 0; k < size; ++k) {
      product[k][k] = m.coef;
    }
    for (const Factor &f : m.factors) {
      const Matrix embedded = embed(std::get<Local>(f));
      if (embedded.empty()) {
        return std::optional<DenseWindow>(); // an anchor outside the window: collect() makes none
      }
      product = times(product, embedded);
    }
    for (std::uint64_t r = 0; r < size; ++r) {
      for (std::uint64_t s = 0; s < size; ++s) {
        sum[r][s] = x_.add(sum[r][s], product[r][s]);
      }
    }
  }
  std::vector<std::vector<math::Rational>> values(size, std::vector<math::Rational>(size));
  for (std::uint64_t r = 0; r < size; ++r) {
    for (std::uint64_t s = 0; s < size; ++s) {
      std::expected<XId, math::Error> at = x_.at(sum[r][s], cx_.fixed);
      std::optional<math::Rational> q = at ? x_.rational(*at) : std::nullopt;
      if (!q) {
        return std::optional<DenseWindow>(); // the dense core needs real rational entries
      }
      values[r][s] = *q;
    }
  }
  std::optional<std::vector<math::Rational>> kappa = StateTerm::kappaOf(values, static_cast<unsigned>(c));
  if (!kappa) {
    return cx_.reportInternalError("planning an anchored window",
                                   std::format("A window's matrix on {} anchors must be 2^{} × 2^{}", c, c, c));
  }
  std::optional<std::optional<DenseCore>> core =
      denseCore(cx_, ScaledBlock::unscaled(std::move(values)), static_cast<unsigned>(c));
  if (!core) {
    return mlir::failure();
  }
  if (!core->has_value()) {
    return std::optional<DenseWindow>();
  }
  DenseWindow out{.anchors = anchors_, .core = std::move(**core), .kappa = std::move(*kappa), .shifts = {}};
  ShiftTracker tracker;
  for (std::size_t k = 0; k < 2 * c; ++k) { // the gather in order, the scatter back
    out.shifts.emplace_back();
    const std::expected<bool, math::Error> held = tracker.to(anchors_[k < c ? k : (2 * c) - 1 - k], out.shifts.back());
    if (!held) {
      return reportInternalError(cx_.queries.terms().here(), "planning an anchored window's shifts", held.error());
    }
    if (!*held) {
      return std::optional<DenseWindow>();
    }
  }
  return std::optional(std::move(out));
}

} // namespace

mlir::FailureOr<std::optional<DenseWindow>> denseOfGroup(MatchContext &cx, const normalize::Env &env,
                                                         const FamilyGroup &g) {
  return Dense(cx, env, g).plan();
}

} // namespace marble::construct
