// The algebraic numbers of the exact expressions (ExactAlgebraic.h): the table of numbers, their nodes, enclosures and
// signs, and their text. The roots of a polynomial are in ExactAlgebraicRoots.cpp, the exact decisions in
// ExactAlgebraicEval.cpp and ExactAlgebraicExact.cpp.

#include "ExactAlgebraic.h"

#include <format>

#include "Cost.h"
#include "Flint.h"

namespace marble::math {

namespace {

std::uint64_t mix(std::uint64_t h, std::uint64_t v) { return (h ^ v) * 0x100000001b3ULL; }

} // namespace

ExactExprs::Algebraic::Algebraic(ExactExprs &owner) : x(owner) {}

XId ExactExprs::Algebraic::entry_node(Entry entry, std::uint64_t key) {
  std::vector<std::uint32_t> &bucket = table_[key];
  for (const std::uint32_t id : bucket) {
    const Entry &e = entries_[id];
    const bool same = entry.kind == Kind::root
                          ? e.kind == Kind::root && qqbar_equal(e.value.get(), entry.value.get()) != 0
                          : e.kind == entry.kind && e.source == entry.source;
    if (same) {
      if (e.kind == Kind::root && !e.place.has_value()) {
        entries_[id].place = entry.place;
      }
      return x.make(Node{.op = XOp::algebraic, .leaf = id});
    }
  }
  const auto id = static_cast<std::uint32_t>(entries_.size());
  entries_.push_back(std::move(entry));
  bucket.push_back(id);
  return x.make(Node{.op = XOp::algebraic, .leaf = id});
}

// A rational is a number; a real quadratic (a + b√c)/q is its radicals, which the exact expressions already decide
// (ExactRadicals.cpp); any other number is an entry.
XId ExactExprs::Algebraic::node(Qqbar value, std::optional<std::uint32_t> place) {
  qqbar_srcptr v = value.get();
  if (qqbar_is_rational(v) != 0) {
    Rational q;
    qqbar_get_fmpq(q.raw(), v);
    return x.number(q);
  }
  if (qqbar_degree(v) == 2 && qqbar_is_real(v) != 0) {
    Integer a;
    Integer b;
    Integer c;
    Integer q;
    qqbar_get_quadratic(a.raw(), b.raw(), c.raw(), q.raw(), v, 0);
    const Rational scale = *Rational::fraction(Integer(1), q);
    const XId root = x.sqrt(x.number(Rational(c)));
    return x.mul(x.number(scale), x.add(x.number(Rational(a)), x.mul(x.number(Rational(b)), root)));
  }
  Entry entry{.kind = Kind::root, .source = 0, .value = std::move(value), .known = true, .place = place};
  const std::uint64_t key = qqbar_hash(entry.value.get());
  return entry_node(std::move(entry), key);
}

std::expected<XId, Error> ExactExprs::Algebraic::part(XId a, Kind kind) {
  const Node &n = x.node(a);
  if (n.op == XOp::number) {
    return kind == Kind::re ? a : kind == Kind::im ? x.number(Rational(0)) : x.mul(a, a);
  }
  if (n.op != XOp::algebraic || entries_[n.leaf].kind != Kind::root) {
    return fail(ErrorCode::misuse, "the part of an algebraic number is taken of a root or a rational");
  }
  if (is_real(n.leaf)) {
    return kind == Kind::re ? a : kind == Kind::im ? x.number(Rational(0)) : x.mul(a, a);
  }
  // For a purely imaginary quadratic root, z² is rational and its conjugate is −z.
  // Reduce its real part and squared modulus before layer stripping builds the half-angles.
  const qqbar_srcptr root = entries_[n.leaf].value.get();
  const fmpz *coefficients = QQBAR_COEFFS(root);
  if (qqbar_degree(root) == 2 && fmpz_is_zero(coefficients + 1) != 0) {
    if (kind == Kind::re) {
      return x.number(Rational(0));
    }
    if (kind == Kind::abs2) {
      Integer numerator;
      Integer denominator;
      fmpz_set(numerator.raw(), coefficients);
      fmpz_set(denominator.raw(), coefficients + 2);
      return x.number(*Rational::fraction(numerator, denominator));
    }
  }
  return entry_node(Entry{.kind = kind, .source = n.leaf, .value = Qqbar(), .known = false, .place = std::nullopt},
                    mix(mix(0x9e3779b97f4a7c15ULL, static_cast<std::uint64_t>(kind)), n.leaf));
}

std::expected<XId, Error> ExactExprs::Algebraic::adopt(const Algebraic &source, std::uint32_t entry) {
  const Entry &reading = source.entries_[entry];
  const Entry &root = reading.kind == Kind::root ? reading : source.entries_[reading.source];
  const auto words = source.words(entry);
  MARBLE_RETURN_IF_ERROR(x.context().spend_ops(SaturatingCount(words), "an algebraic value copied between arenas"));
  const XId value = node(root.value, root.place);
  return reading.kind == Kind::root ? std::expected<XId, Error>(value) : part(value, reading.kind);
}

bool ExactExprs::Algebraic::is_real(std::uint32_t entry) const {
  const Entry &e = entries_[entry];
  return e.kind != Kind::root || qqbar_is_real(e.value.get()) != 0;
}

std::optional<int> ExactExprs::Algebraic::sign_of(std::uint32_t entry) const {
  const Entry &e = entries_[entry];
  switch (e.kind) {
  case Kind::root:
    return qqbar_is_real(e.value.get()) != 0 ? std::optional(qqbar_sgn_re(e.value.get())) : std::nullopt;
  case Kind::re:
    return qqbar_sgn_re(entries_[e.source].value.get());
  case Kind::im:
    return qqbar_sgn_im(entries_[e.source].value.get());
  case Kind::abs2:
    return 1; // a root of 0 is the number 0, never an entry
  }
  return std::nullopt;
}

bool ExactExprs::Algebraic::nonnegative(std::uint32_t entry) const {
  const std::optional<int> sign = sign_of(entry);
  return sign.has_value() && *sign >= 0;
}

bool ExactExprs::Algebraic::positive(std::uint32_t entry) const {
  const std::optional<int> sign = sign_of(entry);
  return sign.has_value() && *sign > 0;
}

void ExactExprs::Algebraic::enclose(std::uint32_t entry, std::int64_t bits, acb_ptr out) const {
  const Entry &e = entries_[entry];
  if (e.kind == Kind::root) {
    qqbar_get_acb(out, e.value.get(), bits);
    return;
  }
  acb_t root;
  acb_init(root);
  qqbar_get_acb(root, entries_[e.source].value.get(), bits);
  arb_t part;
  arb_init(part);
  if (e.kind == Kind::re) {
    arb_set(part, acb_realref(root));
  } else if (e.kind == Kind::im) {
    arb_set(part, acb_imagref(root));
  } else {
    acb_abs(part, root, bits);
    arb_mul(part, part, part, bits);
  }
  acb_set_arb(out, part);
  arb_clear(part);
  acb_clear(root);
}

std::uint64_t ExactExprs::Algebraic::words(std::uint32_t entry) const {
  const Entry &e = entries_[entry];
  const qqbar_srcptr v = entries_[e.kind == Kind::root ? entry : e.source].value.get();
  std::uint64_t out = 1;
  for (slong i = 0; i <= qqbar_degree(v); ++i) {
    out += 1 + fmpz_bits(QQBAR_COEFFS(v) + i) / 64;
  }
  return out;
}

std::strong_ordering ExactExprs::Algebraic::order_by_forms(std::uint32_t a, std::uint32_t b) const {
  const Entry &left = entries_[a];
  const Entry &right = entries_[b];
  if (left.kind != right.kind) {
    return left.kind <=> right.kind;
  }
  const qqbar_srcptr leftRoot = entries_[left.kind == Kind::root ? a : left.source].value.get();
  const qqbar_srcptr rightRoot = entries_[right.kind == Kind::root ? b : right.source].value.get();
  if (qqbar_degree(leftRoot) != qqbar_degree(rightRoot)) {
    return qqbar_degree(leftRoot) <=> qqbar_degree(rightRoot);
  }
  for (slong i = 0; i <= qqbar_degree(leftRoot); ++i) {
    if (const int order = fmpz_cmp(QQBAR_COEFFS(leftRoot) + i, QQBAR_COEFFS(rightRoot) + i); order != 0) {
      return order <=> 0;
    }
  }
  return qqbar_cmp_root_order(leftRoot, rightRoot) <=> 0;
}

std::string ExactExprs::Algebraic::text(std::uint32_t entry) const {
  const Entry &e = entries_[entry];
  const std::uint32_t root = e.kind == Kind::root ? entry : e.source;
  const Entry &r = entries_[root];
  qqbar_srcptr v = r.value.get();
  if (!r.place.has_value()) { // its place among the roots of its minimal polynomial (which is irreducible)
    detail::IntPoly poly;
    fmpz_poly_set(poly.get(), QQBAR_POLY(v));
    qqbar_ptr roots = _qqbar_vec_init(qqbar_degree(v));
    qqbar_roots_fmpz_poly(roots, poly.get(), QQBAR_ROOTS_IRREDUCIBLE);
    for (slong k = 0; k < qqbar_degree(v); ++k) {
      if (qqbar_equal(roots + k, v) != 0) {
        r.place = static_cast<std::uint32_t>(k);
        break;
      }
    }
    _qqbar_vec_clear(roots, qqbar_degree(v));
  }
  std::string coefficients;
  for (slong i = 0; i <= qqbar_degree(v); ++i) {
    Integer c;
    fmpz_set(c.raw(), QQBAR_COEFFS(v) + i);
    coefficients += (i == 0 ? "" : ", ") + c.text();
  }
  const char *word = e.kind == Kind::root ? "alg"
                     : e.kind == Kind::re ? "algre"
                     : e.kind == Kind::im ? "algim"
                                          : "algmod";
  return std::format("{}[{}; {}]", word, coefficients, r.place.value_or(0));
}

} // namespace marble::math
