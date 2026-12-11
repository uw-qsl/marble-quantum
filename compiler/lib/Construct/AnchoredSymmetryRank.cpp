// The reindexings ranked (AnchoredSymmetry.h): each class's choices as operators on their windows in complex balls,
// and every combination of them estimated by power iteration in balls. A ranking only: the choice is built exactly and
// its α is the dense core's σ₁, so a poor estimate costs optimality, never soundness. A combination replaces the one
// chosen only where its estimate is certainly less, so of estimates the balls do not order the first is kept. Its
// work is charged to the meter before it runs.

#include "marble/Support/Check.h"

#include "Construct/AnchoredSymmetry.h"
#include "Construct/AnchoredWindow.h"

namespace marble::construct {

namespace {

using Cx = Symmetry::Cx;
using Mat = Symmetry::Mat;
using math::Rational;
using math::RealBall;

// a·b, nullopt past 64 bits
std::optional<std::uint64_t> times(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  return __builtin_mul_overflow(a, b, &out) ? std::nullopt : std::optional(out);
}

RealBall squaredLength(const std::vector<Cx> &v) {
  RealBall out;
  for (const Cx &z : v) {
    out = out.add(z.norm_squared(kRankBits), kRankBits);
  }
  return out;
}

} // namespace

// σ₁ estimated: (M†M)^r v, 2n rounds from a fixed start with no symmetry of the window (periods 7 and 3, odd, so no
// bit flip of the 2^c indices leaves it invariant and a lattice window's symmetric or antisymmetric leading vector is
// not orthogonal to it). Each round starts from the centre of the last one's normalized image (an exact vector, chosen:
// no radius builds up over the rounds); the last round's ratio ‖M†M v‖/‖v‖ for its exact v is enclosed, and its root
// returned. 4n³ products.
RealBall estimateWindowNorm(const Mat &m) {
  const std::size_t n = m.size();
  std::vector<Cx> v(n);
  for (std::size_t k = 0; k < n; ++k) {
    v[k] = Cx(RealBall::of(Rational(static_cast<std::int64_t>(1 + (k % 7))), kRankBits),
              RealBall::of(Rational(static_cast<std::int64_t>(k % 3)), kRankBits));
  }
  RealBall out;
  for (std::size_t round = 0; round < 2 * n; ++round) {
    std::vector<Cx> mv(n);
    for (std::size_t r = 0; r < n; ++r) {
      for (std::size_t c = 0; c < n; ++c) {
        mv[r] = mv[r].add(m[r][c].mul(v[c], kRankBits), kRankBits);
      }
    }
    std::vector<Cx> next(n);
    for (std::size_t c = 0; c < n; ++c) {
      for (std::size_t r = 0; r < n; ++r) {
        next[c] = next[c].add(m[r][c].conj().mul(mv[r], kRankBits), kRankBits);
      }
    }
    if (std::ranges::all_of(next, &Cx::is_exactly_zero)) {
      return RealBall(); // M†M v is 0: so is the estimate
    }
    const RealBall length = *squaredLength(next).sqrt(kRankBits);
    // v is exact and not 0 (the start, or the centre of a unit vector), so its length's ball is positive
    out = *length.div(*squaredLength(v).sqrt(kRankBits), kRankBits);
    for (std::size_t k = 0; k < n; ++k) {
      const std::optional<Cx> unit = next[k].div(length, kRankBits);
      if (!unit) {
        return *out.sqrt(kRankBits); // a length whose ball holds 0: the last ratio, as it stands
      }
      v[k] = unit->centre();
    }
  }
  return *out.sqrt(kRankBits);
}

namespace {

// a·b, the products past a's zeros
Mat product(const Mat &a, const Mat &b) {
  const std::size_t n = a.size();
  Mat out(n, std::vector<Cx>(n));
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t k = 0; k < n; ++k) {
      if (a[r][k].is_exactly_zero()) {
        continue;
      }
      for (std::size_t s = 0; s < n; ++s) {
        out[r][s] = out[r][s].add(a[r][k].mul(b[k][s], kRankBits), kRankBits);
      }
    }
  }
  return out;
}

} // namespace

bool Symmetry::spend(std::uint64_t count) const {
  constexpr auto kBits = static_cast<std::uint64_t>(kRankBits);
  return ctx_.spend_products(math::SaturatingCount(count), kBits, kBits, "an anchored family's reindexing").has_value();
}

Symmetry::Cx Symmetry::number(math::XId e) const {
  std::expected<math::XId, math::Error> at = x_.at(e, cx_.fixed);
  if (!at) {
    return Cx();
  }
  const std::optional<std::pair<RealBall, RealBall>> ball = x_.complex_ball(*at);
  return ball ? Cx(ball->first, ball->second) : Cx::indeterminate(); // no finite ball: no ranking reads it
}

// The average over `set` of the translated monomials (the listed ones) as one operator on the union of their anchors.
mlir::FailureOr<std::optional<Symmetry::Window>> Symmetry::windowOf(const std::vector<std::size_t> &monomials,
                                                                    const std::vector<Translation> &set) {
  struct Term {
    Cx coef;
    std::vector<std::pair<std::vector<Anchor>, Mat>> factors;
  };
  std::vector<Term> terms;
  Window out;
  std::uint64_t factors = 0;
  for (const std::size_t m : monomials) {
    for (const Translation &t : set) {
      const RealBall share = RealBall::of(Rational(static_cast<std::int64_t>(set.size())), kRankBits);
      Term term{.coef = number(g_.monomials[m].coef).div(share, kRankBits).value_or(Cx::indeterminate()),
                .factors = {}};
      for (const Factor &f : g_.monomials[m].factors) {
        const auto *local = std::get_if<Local>(&f);
        if (local == nullptr) {
          return std::optional<Window>();
        }
        std::vector<Anchor> anchors;
        for (const Anchor &a : local->anchors) {
          MARBLE_CHECK(moved, shifted(a, t));
          anchors.push_back(*moved);
          if (!std::ranges::contains(out.anchors, *moved)) {
            out.anchors.push_back(*moved);
          }
        }
        Mat core(local->core.size(), std::vector<Cx>(local->core.size()));
        for (std::size_t r = 0; r < core.size(); ++r) {
          for (std::size_t c = 0; c < core.size(); ++c) {
            core[r][c] = number(local->core[r][c]);
          }
        }
        term.factors.emplace_back(std::move(anchors), std::move(core));
        ++factors;
      }
      terms.push_back(std::move(term));
    }
  }
  const std::size_t c = out.anchors.size();
  if (!windowFits(c, cx_)) {
    return std::optional<Window>();
  }
  const std::uint64_t size = std::uint64_t{1} << c;
  const std::optional<std::uint64_t> cube = times(size * size, size); // a matrix product per factor
  const std::optional<std::uint64_t> work = cube ? times(factors, *cube) : std::nullopt;
  if (!work || !spend(*work)) {
    return std::optional<Window>();
  }
  out.matrix.assign(size, std::vector<Cx>(size));
  for (const Term &t : terms) {
    Mat total(size, std::vector<Cx>(size));
    for (std::uint64_t k = 0; k < size; ++k) {
      total[k][k] = t.coef;
    }
    for (const auto &[anchors, core] : t.factors) {
      const Mat embedded = embedWindow(core, anchors, out.anchors, Cx());
      if (embedded.empty()) {
        return std::optional<Window>();
      }
      total = product(total, embedded);
    }
    for (std::uint64_t r = 0; r < size; ++r) {
      for (std::uint64_t s = 0; s < size; ++s) {
        out.matrix[r][s] = out.matrix[r][s].add(total[r][s], kRankBits);
      }
    }
  }
  return std::optional(std::move(out));
}

mlir::FailureOr<std::optional<std::vector<std::size_t>>>
Symmetry::rank(const std::vector<std::vector<std::size_t>> &classes,
               const std::vector<std::vector<Translation>> &choices, std::size_t plain, std::uint64_t combos) {
  using Out = std::optional<std::vector<std::size_t>>;
  // the windows of every (class, choice)
  std::vector<std::vector<std::optional<Window>>> windows(classes.size());
  for (std::size_t c = 0; c < classes.size(); ++c) {
    for (const std::vector<Translation> &set : choices) {
      MARBLE_CHECK(w, windowOf(classes[c], set));
      windows[c].push_back(*std::move(w));
    }
  }
  // every combination, at most a window of `plain` qubits: the classes' sum and the estimate
  if (!windowFits(plain, cx_)) {
    return Out();
  }
  const std::uint64_t n = std::uint64_t{1} << plain;
  const std::optional<std::uint64_t> each = times(n * n, classes.size() + (4 * n));
  const std::optional<std::uint64_t> work = each ? times(combos, *each) : std::nullopt;
  if (!work || !spend(*work)) {
    return Out();
  }
  RealBall least;
  std::vector<std::size_t> pick(classes.size(), 0);
  std::optional<std::vector<std::size_t>> chosen;
  for (std::uint64_t code = 0; code < combos; ++code) {
    std::uint64_t rest = code;
    bool ok = true;
    for (std::size_t c = 0; c < classes.size(); ++c) {
      pick[c] = static_cast<std::size_t>(rest % choices.size());
      rest /= choices.size();
      ok = ok && windows[c][pick[c]].has_value();
    }
    if (!ok) {
      continue;
    }
    std::vector<Anchor> all;
    for (std::size_t c = 0; c < classes.size(); ++c) {
      for (const Anchor &a : windows[c][pick[c]]->anchors) {
        if (!std::ranges::contains(all, a)) {
          all.push_back(a);
        }
      }
    }
    if (all.size() > plain) { // a window no larger than the group's own
      continue;
    }
    const std::uint64_t size = std::uint64_t{1} << all.size();
    Mat total(size, std::vector<Cx>(size));
    for (std::size_t c = 0; c < classes.size(); ++c) {
      const Mat e = embedWindow(windows[c][pick[c]]->matrix, windows[c][pick[c]]->anchors, all, Cx());
      if (e.empty()) {
        total.clear();
        break;
      }
      for (std::uint64_t r = 0; r < size; ++r) {
        for (std::uint64_t s = 0; s < size; ++s) {
          total[r][s] = total[r][s].add(e[r][s], kRankBits);
        }
      }
    }
    if (total.empty()) {
      continue; // an anchor outside the window: not an option
    }
    RealBall sigma = estimateWindowNorm(total);
    if (!chosen || sigma.below(least)) {
      least = std::move(sigma);
      chosen = pick;
    }
  }
  return chosen;
}

} // namespace marble::construct
