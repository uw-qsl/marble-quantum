// The Ritz bound over a few witnesses, in closed form (Ritz.h).

#include "Certify/Ritz.h"

#include <algorithm>
#include <span>

#include "Certify/Decided.h"
#include "Certify/PolySums.h"
#include "Certify/Ring.h"
#include "marble/Transforms/Faults.h"

namespace marble::certify {

using math::PolyId;
using math::Rational;
using math::XId;

namespace {

// Polynomial arithmetic on values that go on after a failure (a zero), remembering it: the ring's operations (Ring.h)
// and the λ-polynomials' (PolySums.h's IndexPoly with λ the index).
class Algebra {
public:
  Algebra(math::Context &ctx, Failures &failures) : ctx_(ctx), ring_(ctx, failures), failures_(failures) {}
  PolyId zero() { return ctx_.constant(Rational(0)); }
  PolyId add(PolyId a, PolyId b) { return take(ring_.add(a, b)); }
  PolyId sub(PolyId a, PolyId b) { return take(ring_.sub(a, b)); }
  PolyId mul(PolyId a, PolyId b) { return take(ring_.mul(a, b)); }
  PolyId scale(PolyId a, std::int64_t k) { return take(ring_.scale(a, Rational(k))); }
  IndexPoly plus(const IndexPoly &a, const IndexPoly &b) { return lambda(certify::plus(ctx_, a, b)); }
  IndexPoly times(const IndexPoly &a, const IndexPoly &b) { return lambda(certify::times(ctx_, a, b)); }
  [[nodiscard]] bool ok() const { return ok_; }

private:
  PolyId take(const std::optional<PolyId> &value) {
    if (value) {
      return *value;
    }
    ok_ = false; // the error is in the failures (or was a refusal)
    return zero();
  }
  IndexPoly lambda(std::expected<IndexPoly, math::Error> value) {
    if (value) {
      return *std::move(value);
    }
    failures_.note(value.error());
    ok_ = false;
    return IndexPoly{zero()};
  }
  math::Context &ctx_;
  Ring ring_;
  Failures &failures_;
  bool ok_ = true;
};

using Matrix = std::vector<std::vector<PolyId>>;
// a polynomial in λ with polynomial coefficients, ascending
using Lambda = IndexPoly;

// The determinant of a k × k matrix of polynomials in λ, by the Laplace expansion along the first row.
// NOLINTNEXTLINE(misc-no-recursion): one level per row, k <= 3 (ritz takes one, two or three witnesses)
Lambda determinant(Algebra &r, const std::vector<std::vector<Lambda>> &m) {
  if (m.size() == 1) {
    return m[0][0];
  }
  Lambda out{r.zero()};
  for (std::size_t col = 0; col < m.size(); ++col) {
    std::vector<std::vector<Lambda>> minor;
    for (std::size_t i = 1; i < m.size(); ++i) {
      std::vector<Lambda> row;
      for (std::size_t j = 0; j < m.size(); ++j) {
        if (j != col) {
          row.push_back(m[i][j]);
        }
      }
      minor.push_back(std::move(row));
    }
    Lambda term = r.times(m[0][col], determinant(r, minor));
    if (col % 2 == 1) {
      for (PolyId &c : term) {
        c = r.scale(c, -1);
      }
    }
    out = r.plus(out, term);
  }
  return out;
}

// det and the minors of a plain matrix (k ≤ 3), as constants in λ-free form
PolyId detOf(Algebra &r, const Matrix &g) {
  std::vector<std::vector<Lambda>> m;
  for (const auto &row : g) {
    std::vector<Lambda> lr;
    lr.reserve(row.size());
    for (const PolyId e : row) {
      lr.push_back(Lambda{e});
    }
    m.push_back(std::move(lr));
  }
  return determinant(r, m).front();
}

// C = G⁻¹/² B G⁻¹/² has scalar symmetric part when B + Bᵀ = 2sG.
// Cross multiplication tests this on the polynomial entries, with s = B₀₀/G₀₀.
bool scalarSymmetricPart(Algebra &ring, const Matrix &gram, const Matrix &forms) {
  const PolyId twiceFirst = ring.scale(forms[0][0], 2);
  for (std::size_t row = 0; row < forms.size(); ++row) {
    for (std::size_t col = row; col < forms.size(); ++col) {
      const PolyId symmetricPart = ring.add(forms[row][col], forms[col][row]);
      if (ring.mul(gram[0][0], symmetricPart) != ring.mul(twiceFirst, gram[row][col])) {
        return false;
      }
    }
  }
  return ring.ok();
}

Matrix leading(const Matrix &g, std::size_t n) {
  Matrix out;
  for (std::size_t i = 0; i < n; ++i) {
    out.emplace_back(g[i].begin(), g[i].begin() + static_cast<std::ptrdiff_t>(n));
  }
  return out;
}

// For a rank-one compression the only possibly nonzero singular square is its trace:
// tr(Bᵀ A B A) / det(G)², with A = adj(G). Since A is symmetric, the numerator
// is the sum of entrywise products of AB and BA. Retain these as exact products.
XId rankOneSquare(math::ExactExprs &x, const Matrix &adj, const Matrix &forms, PolyId det) {
  const std::size_t count = forms.size();
  std::vector<XId> products;
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = 0; j < count; ++j) {
      std::vector<XId> left, right;
      for (std::size_t k = 0; k < count; ++k) {
        left.push_back(x.mul(x.size(adj[i][k]), x.size(forms[k][j])));
        right.push_back(x.mul(x.size(forms[i][k]), x.size(adj[k][j])));
      }
      products.push_back(x.mul(x.add(left), x.add(right)));
    }
  }
  const XId determinant = x.size(det);
  return x.quotient(x.add(products), x.mul(determinant, determinant));
}

} // namespace

std::optional<RitzBound> ritz(math::ExactExprs &x, Failures &failures, const Matrix &g, const Matrix &forms,
                              RitzRank rank) {
  const std::size_t k = g.size();
  if (k < 1 || k > 3 || forms.size() != k) {
    return std::nullopt;
  }
  math::Context &ctx = x.context();
  Algebra r(ctx, failures);
  // adj(G) (the transposed cofactors) and det(G)
  const PolyId det = detOf(r, g);
  Matrix adj(k, std::vector<PolyId>(k, r.zero()));
  for (std::size_t i = 0; i < k; ++i) {
    for (std::size_t j = 0; j < k; ++j) {
      if (k == 1) {
        adj[0][0] = ctx.constant(Rational(1));
        continue;
      }
      Matrix minor; // G without row j and column i
      for (std::size_t p = 0; p < k; ++p) {
        if (p == j) {
          continue;
        }
        std::vector<PolyId> row;
        for (std::size_t q = 0; q < k; ++q) {
          if (q != i) {
            row.push_back(g[p][q]);
          }
        }
        minor.push_back(std::move(row));
      }
      adj[i][j] = r.scale(detOf(r, minor), (i + j) % 2 == 0 ? 1 : -1);
    }
  }
  const auto leadingMinors = [&] {
    std::vector<PolyId> positive;
    for (std::size_t n = 1; n <= k && !compilerFault(CompilerFault::ritz_rank_unchecked); ++n) {
      positive.push_back(detOf(r, leading(g, n)));
    }
    return positive;
  };
  if (rank == RitzRank::atMostOne) {
    const auto positive = leadingMinors();
    const auto from = r.ok() ? leastFrom(ctx, failures, {}, positive) : std::nullopt;
    if (!from) {
      return std::nullopt;
    }
    return RitzBound{.value = x.sqrt(rankOneSquare(x, adj, forms, det)), .from = *from};
  }
  // M(λ) = Bᵀ·adj(G)·B − λ·det(G)·G. adj(G)·B is made once for every row of Bᵀ: 2k³ products, where multiplying an
  // entry of Bᵀ, of adj(G) and of B for each (a, c, p, q) took 2k⁴.
  Matrix adjB(k, std::vector<PolyId>(k, r.zero()));
  for (std::size_t p = 0; p < k; ++p) {
    for (std::size_t c = 0; c < k; ++c) {
      for (std::size_t q = 0; q < k; ++q) {
        adjB[p][c] = r.add(adjB[p][c], r.mul(adj[p][q], forms[q][c]));
      }
    }
  }
  std::vector<std::vector<Lambda>> m(k, std::vector<Lambda>(k));
  for (std::size_t a = 0; a < k; ++a) {
    for (std::size_t c = 0; c < k; ++c) {
      PolyId entry = r.zero();
      for (std::size_t p = 0; p < k; ++p) {
        entry = r.add(entry, r.mul(forms[p][a], adjB[p][c]));
      }
      m[a][c] = Lambda{entry, r.scale(r.mul(det, g[a][c]), -1)};
    }
  }
  Lambda chi = determinant(r, m);
  if (!r.ok() || chi.size() != k + 1) {
    return std::nullopt;
  }
  std::vector<PolyId> positive = leadingMinors();
  const auto size = [&](PolyId p) { return x.size(p); };
  // Zero roots do not affect the largest root of this positive semidefinite pencil.
  // Deflation makes a rank-one or rank-two compression use its true degree even
  // when the Gram matrix of the witness space has three independent vectors.
  std::span<const PolyId> coefficients(chi);
  while (coefficients.size() > 1 && ctx.constant_value(coefficients.front()) == Rational(0)) {
    coefficients = coefficients.subspan(1);
  }
  const auto degree = coefficients.size() - 1;
  XId lambda = x.number(Rational(0));
  if (degree == 1) {
    lambda = x.quotient(x.neg(size(coefficients[0])), size(coefficients[1]));
  } else if (degree == 2) {
    const PolyId a = coefficients[2];
    const PolyId b = coefficients[1];
    const PolyId c = coefficients[0];
    const PolyId discriminant = r.sub(r.mul(b, b), r.scale(r.mul(a, c), 4));
    // After deflation the leading coefficient can have either sign (−1)^k.
    const XId signedRoot = k == 2 ? x.sqrt(size(discriminant)) : x.neg(x.sqrt(size(discriminant)));
    lambda = x.quotient(x.add(x.neg(size(b)), signedRoot), x.mul(x.number(Rational(2)), size(a)));
  } else if (degree == 3 && scalarSymmetricPart(r, g, forms)) {
    // A real 3×3 skew-symmetric K has singular squares 0, ω², ω².
    // Thus C = sI + K has singular squares s², s² + ω², s² + ω².
    const XId shift = x.quotient(size(forms[0][0]), size(g[0][0]));
    const XId trace = x.quotient(x.neg(size(chi[2])), size(chi[3]));
    lambda = x.quotient(x.sub(trace, x.mul(shift, shift)), x.number(Rational(2)));
  } else if (degree == 3) { // aλ³ + bλ² + cλ + d, three real roots: Viète's form of the largest
    const PolyId distinct = r.sub(r.mul(chi[2], chi[2]), r.scale(r.mul(chi[3], chi[1]), 3));
    positive.push_back(distinct);
    const XId a = size(chi[3]);
    const XId p = x.quotient(size(chi[2]), a);
    const XId q = x.quotient(size(chi[1]), a);
    const XId s = x.quotient(size(chi[0]), a);
    const XId third = x.number(*Rational::fraction(math::Integer(1), math::Integer(3)));
    const XId p2 = x.mul(p, p);
    const XId depressedP = x.sub(q, x.mul(third, p2));
    const std::vector<XId> qTerms{
        x.mul(x.number(*Rational::fraction(math::Integer(2), math::Integer(27))), x.mul(p2, p)),
        x.neg(x.mul(std::vector<XId>{third, p, q})), s};
    const XId depressedQ = x.add(qTerms);
    const XId root = x.sqrt(x.mul(x.neg(third), depressedP)); // √(−P/3)
    const XId spread =
        x.sqrt(x.neg(x.mul(x.number(Rational(3)), x.quotient(x.number(Rational(1)), depressedP)))); // √(−3/P)
    const XId cosine = x.quotient(x.mul(std::vector<XId>{x.number(Rational(3)), depressedQ, spread}),
                                  x.mul(x.number(Rational(2)), depressedP));
    const XId t = x.mul(std::vector<XId>{x.number(Rational(2)), root, x.cos(x.mul(third, x.acos(cosine)))});
    lambda = x.sub(t, x.mul(third, p));
  }
  if (!r.ok()) {
    return std::nullopt;
  }
  const std::optional<Thresholds> from = leastFrom(ctx, failures, {}, positive);
  if (!from) {
    return std::nullopt;
  }
  // λ ≥ 0: the largest root of a positive semidefinite pencil (Bᵀ·adj(G)·B against det(G)·G, G positive definite where
  // the bound holds), so √λ asks no sign of λ; max(0, λ) would ask it at every size, and where λ's leading orders
  // cancel (a double root in the limit) no enclosure decides it
  return RitzBound{.value = x.sqrt(lambda), .from = *from, .characteristicPolynomial = std::move(chi)};
}

} // namespace marble::certify
