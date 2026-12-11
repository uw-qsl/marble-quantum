// A term of the anchored family as products of gates with the signs of the qubits below them
// (ProductsOfGatesWithEarlierQubitSigns.h): its factors read as such gates (physicists: Majorana operators).

#include "Construct/ProductsOfGatesWithEarlierQubitSigns.h"

#include <cassert>

namespace marble::construct {

using math::XId;

namespace {

// A one-qubit operator s·G (G one of I, X, Y, Z: 0 to 3) of a 2 × 2 core, or none.
std::optional<std::pair<XId, int>> pauli(math::ExactExprs &x, const std::vector<std::vector<XId>> &core) {
  if (core.size() != 2) {
    return std::nullopt;
  }
  const XId i = x.imag();
  const auto zero = [&](XId v) { return x.is_zero(v) == math::Truth::yes; };
  const auto same = [&](XId a, XId b) { return x.equals(a, b) == math::Truth::yes; };
  if (zero(core[0][1]) && zero(core[1][0])) { // I or Z
    if (same(core[0][0], core[1][1])) {
      return std::pair{core[0][0], 0};
    }
    if (same(core[0][0], x.neg(core[1][1]))) {
      return std::pair{core[0][0], 3};
    }
    return std::nullopt;
  }
  if (zero(core[0][0]) && zero(core[1][1])) { // X: [[0, s], [s, 0]]; Y: [[0, −is], [is, 0]]
    if (same(core[0][1], core[1][0])) {
      return std::pair{core[1][0], 1};
    }
    if (same(core[0][1], x.neg(core[1][0]))) {
      return std::pair{x.quotient(core[1][0], i), 2};
    }
  }
  return std::nullopt;
}

// An anchor of stride 1 as the position it is (a term of such products has no other: describeIfHandled declined them)
ConsecutiveQubitPosition consecutive(const Anchor &a) {
  assert(a.stride == 1 && "a term of such products has its qubit positions consecutive");
  return ConsecutiveQubitPosition{.base = a.base, .digits = a.digits};
}

// γ0(p) = Z below p · X on p, γ1(p) the same with Y, Z(p) = −iγ0(p)γ1(p), a scalar's comprehension a factor of the
// coefficient; any other factor is no such gate
std::optional<GateProduct> asGateProduct(math::ExactExprs &x, const Monomial &m) {
  GateProduct out{.coef = m.coef, .gates = {}, .slots = m.slots};
  for (std::size_t k = 0; k < m.factors.size(); ++k) {
    if (const auto *tail = std::get_if<Tail>(&m.factors[k])) {
      const auto *next = k + 1 < m.factors.size() ? std::get_if<Local>(&m.factors[k + 1]) : nullptr;
      if (next == nullptr || next->anchors.size() != 1 || !(next->anchors[0] == tail->anchor)) {
        return std::nullopt; // an earlier-qubit sign with no X or Y at its end
      }
      const std::optional<std::pair<XId, int>> scaledPauli = pauli(x, next->core);
      if (!scaledPauli || (scaledPauli->second != 1 && scaledPauli->second != 2)) {
        return std::nullopt;
      }
      out.coef = x.mul(std::vector<XId>{out.coef, tail->coef, scaledPauli->first});
      out.gates.push_back(GateWithEarlierQubitSign{.at = consecutive(tail->anchor),
                                                   .gate = scaledPauli->second == 2 ? XOrY::y : XOrY::x});
      ++k;
      continue;
    }
    const auto &local = std::get<Local>(m.factors[k]);
    if (local.anchors.empty()) {
      out.coef = x.mul(out.coef, local.core[0][0]);
      continue;
    }
    const std::optional<std::pair<XId, int>> scaledPauli =
        local.anchors.size() == 1 ? pauli(x, local.core) : std::nullopt;
    if (!scaledPauli || scaledPauli->second == 1 || scaledPauli->second == 2) {
      return std::nullopt; // an X or a Y with no sign below it is no such gate
    }
    out.coef = x.mul(out.coef, scaledPauli->first);
    if (scaledPauli->second == 3) {
      out.coef = x.mul(out.coef, x.neg(x.imag()));
      out.gates.push_back(GateWithEarlierQubitSign{.at = consecutive(local.anchors[0]), .gate = XOrY::x});
      out.gates.push_back(GateWithEarlierQubitSign{.at = consecutive(local.anchors[0]), .gate = XOrY::y});
    }
  }
  return out;
}

// every monomial's product, or none where one is none
std::optional<std::vector<GateProduct>> asGateProducts(math::ExactExprs &x, const std::vector<Monomial> &monomials) {
  std::vector<GateProduct> products;
  products.reserve(monomials.size());
  for (const Monomial &m : monomials) {
    std::optional<GateProduct> product = asGateProduct(x, m);
    if (!product) {
      return std::nullopt;
    }
    products.push_back(*std::move(product));
  }
  return products;
}

} // namespace

std::optional<ProductsOfGatesWithEarlierQubitSigns>
ProductsOfGatesWithEarlierQubitSigns::of(math::ExactExprs &x, const std::vector<Monomial> &monomials) {
  assert(complicationsOf(monomials).empty() && "describeIfHandled declines a term with a complication");
  std::optional<std::vector<GateProduct>> products = asGateProducts(x, monomials);
  if (!products) {
    return std::nullopt;
  }
  return ProductsOfGatesWithEarlierQubitSigns(*std::move(products));
}

std::optional<WeightedProductsOfGatesWithEarlierQubitSigns>
WeightedProductsOfGatesWithEarlierQubitSigns::of(math::ExactExprs &x, const std::vector<Monomial> &monomials) {
  assert(std::ranges::all_of(complicationsOf(monomials),
                             [](Complication c) { return c == Complication::weightReadsIndex; }) &&
         "describeIfHandled declines a term with a complication other than a weight");
  std::optional<std::vector<GateProduct>> products = asGateProducts(x, monomials);
  if (!products) {
    return std::nullopt;
  }
  std::vector<WeightedGateProduct> weighted;
  weighted.reserve(products->size());
  for (std::size_t k = 0; k < products->size(); ++k) {
    weighted.push_back(WeightedGateProduct{.product = std::move((*products)[k]), .weight = monomials[k].weight});
  }
  return WeightedProductsOfGatesWithEarlierQubitSigns(std::move(weighted));
}

} // namespace marble::construct
