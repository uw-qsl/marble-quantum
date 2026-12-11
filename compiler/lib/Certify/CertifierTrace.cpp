// The trace bounds of a Toeplitz matrix with ends (Certifier.h): σ₁^(2k) ≥ tr((AᴴA)^k)/ρ
// for any ρ ≥ rank A, here ρ = N. For A = Σ_d c_d·S^d on N rows (A[i][i + d] = c_d where i + d is in range) with
// offsets at most D, a closed walk of the 2k steps of AᴴA moves at most k·D from where it starts, so the walks that
// touch the two ends are those within k·D of one end, and for N ≥ 2k·D the two sets are apart: tr((AᴴA)^k) is exactly
// a·N + b, a the walks of a Laurent operator (the circulant's, C(4k, 2k) for the Dirichlet Laplacian) and b the ends'
// correction (−2, −58, −1124 there). a and b are found exactly from the traces of the matrices of 2k·D, 2k·D + 1 rows
// (and the next, to check the line): problems of constant size, with the coefficients rational.

#include <array>
#include <format>
#include <map>

#include "Certify/Certifier.h"
#include "Certify/SymbolSplit.h"

namespace marble::certify {

namespace {

using math::Rational;
using Matrix = std::vector<std::vector<Rational>>;

Matrix product(const Matrix &a, const Matrix &b) {
  const std::size_t n = a.size();
  Matrix out(n, std::vector<Rational>(n));
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t k = 0; k < n; ++k) {
      if (a[r][k].is_zero()) {
        continue;
      }
      for (std::size_t c = 0; c < n; ++c) {
        if (!b[k][c].is_zero()) {
          out[r][c] += a[r][k] * b[k][c];
        }
      }
    }
  }
  return out;
}

// tr((AᵀA)^k) for k = 1 … orders, A the n × n matrix with A[i][i + d] = c_d.
std::vector<Rational> traces(const std::map<std::int64_t, Rational> &c, std::int64_t n, unsigned orders) {
  const auto size = static_cast<std::size_t>(n);
  Matrix a(size, std::vector<Rational>(size));
  for (const auto &[d, value] : c) {
    for (std::int64_t i = 0; i < n; ++i) {
      if (i + d >= 0 && i + d < n) {
        a[static_cast<std::size_t>(i)][static_cast<std::size_t>(i + d)] = value;
      }
    }
  }
  Matrix transposed(size, std::vector<Rational>(size));
  for (std::size_t r = 0; r < size; ++r) {
    for (std::size_t k = 0; k < size; ++k) {
      transposed[k][r] = a[r][k];
    }
  }
  const Matrix gram = product(transposed, a);
  std::vector<Rational> out;
  Matrix power = gram;
  for (unsigned k = 1; k <= orders; ++k) {
    Rational trace;
    for (std::size_t i = 0; i < size; ++i) {
      trace += power[i][i];
    }
    out.push_back(trace);
    if (k < orders) {
      power = product(power, gram);
    }
  }
  return out;
}

} // namespace

void Certifier::traceBounds(const Symbol &symbol, Ordering &order, Facts &out) {
  if (symbol.moduli.size() != 1) {
    return;
  }
  const std::optional<Split> parts = split(x_, symbol, values_.fixedNames());
  if (!parts) {
    return;
  }
  std::map<std::int64_t, Rational> coefficients; // every coefficient a rational times the common factor
  std::int64_t reach = 0;
  std::uint64_t bits = 1;
  std::size_t t = 0;
  for (const auto &[d, c] : symbol.terms) {
    const std::optional<std::int64_t> offset = d.front().as_int64_safe_to_add();
    const std::optional<Rational> q = x_.rational(parts->coefficients[t++]);
    if (!offset || !q) {
      return;
    }
    if (!q->is_zero()) {
      reach = std::max(reach, *offset < 0 ? -*offset : *offset);
      bits = std::max(bits, q->numerator_bits() + q->denominator_bits());
    }
    coefficients.emplace(*offset, *q);
  }
  if (coefficients.empty() || reach > kTraceReach) {
    return;
  }
  math::Context &ctx = x_.context();
  const math::PolyId extent = symbol.moduli.front();
  const XId rows = x_.size(extent);
  for (std::uint64_t k = 1; k <= kTraceOrders; ++k) {
    const std::int64_t first = std::max<std::int64_t>(1, static_cast<std::int64_t>(2 * k) *
                                                             reach); // from here the walks at the ends are apart
    // three matrices of at most first + 2 rows, k products of n³ entries' products each, of numbers of 2k·bits bits:
    // afforded first (a bound that is only optional must not leave the meter refused), then charged
    const auto n = static_cast<std::uint64_t>(first) + 2;
    const math::SaturatingCount products = math::SaturatingCount(3) * k * n * n * n;
    if (!ctx.affords_products(products, 2 * k * bits, 2 * k * bits) ||
        !ctx.spend_products(products, 2 * k * bits, 2 * k * bits, "a trace bound")) {
      return;
    }
    std::array<std::vector<Rational>, 3> at;
    for (std::size_t step = 0; step < 3; ++step) {
      at[step] = traces(coefficients, first + static_cast<std::int64_t>(step), static_cast<unsigned>(k));
    }
    const Rational slope = at[1][k - 1] - at[0][k - 1];
    const Rational constant = at[0][k - 1] - (slope * Rational(first));
    if (at[2][k - 1] != (slope * Rational(first + 2)) + constant || slope.sign() <= 0) {
      continue; // not a line there (it is by the walks' argument): no bound rather than a wrong one
    }
    const std::optional<math::PolyId> room = ring_.sub(extent, ctx.constant(Rational(first)));
    const std::optional<Thresholds> where = room ? order.atLeastZero(*room) : std::nullopt;
    if (!where) {
      continue;
    }
    const Rational root = *Rational::fraction(math::Integer(1), math::Integer(static_cast<std::int64_t>(2 * k)));
    const XId mean = x_.add(x_.number(slope), x_.quotient(x_.number(constant), rows)); // tr/N
    out.lo.push_back(
        Bound{.value = x_.mul(magnitude(x_, parts->scale), x_.pow(mean, x_.number(root))),
              .rule = std::format("the trace bound, k = {}: tr((AᴴA)^k) = {}·N + {} from N = {}, over the rank "
                                  "bound N",
                                  k, slope.text(), constant.text(), first),
              .from = laterOf(symbol.from, *where)});
    noteFound(out.lo.back()); // noted as it is found, before the next order, outside the search's decision scope
  }
}

} // namespace marble::certify
