// The pool of ordinals (Ordinal.h): interning, and the constructors, which keep each value in one shape (naturals
// merged, parts sorted by id, trivial products dropped) so that equal sums and products intern to one node.

#include "Ordinal.h"

#include <algorithm>
#include <array>
#include <bit>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/Support/MathExtras.h"
#include <format>

#include "OrdinalImpl.h"
#include "marble/math/Sorting.h"

namespace marble::normalize {

namespace {} // namespace

std::size_t Ordinals::Hash::operator()(const Ordinal::Node &n) const {
  llvm::hash_code h = llvm::hash_combine(n.kind, n.number.hash());
  for (const Ordinal &p : n.parts) {
    h = llvm::hash_combine(h, p.node());
  }
  return static_cast<std::size_t>(h);
}

bool Ordinals::Same::operator()(const Ordinal::Node &a, const Ordinal::Node &b) const {
  return a.kind == b.kind && a.number == b.number && a.parts.size() == b.parts.size() &&
         std::ranges::equal(a.parts, b.parts, [](const Ordinal &x, const Ordinal &y) { return x.identical(y); });
}

namespace {

using Node = Ordinal::Node;

bool byId(const Ordinal &a, const Ordinal &b) { return a.node()->id < b.node()->id; }

// Derives a node's height, bits bound and minus total from its parts', so asking them later needs no walk of the DAG.
void derive(Node &n) {
  std::uint64_t tallest = 0;
  for (const Ordinal &p : n.parts) {
    tallest = std::max(tallest, p.node()->height);
  }
  n.height = llvm::SaturatingAdd<std::uint64_t>(tallest, 1);
  const auto bitsOf = [](const Ordinal &p) { return p.node()->bits; };
  switch (n.kind) {
  case OrdinalKind::natural:
    n.bits = n.number.bits();
    break;
  case OrdinalKind::omega:
    n.bits = Node::kNotNumber;
    break;
  case OrdinalKind::sum: { // c numbers sum to below c times the largest
    std::uint64_t most = 0;
    for (const Ordinal &p : n.parts) {
      most = std::max(most, bitsOf(p));
    }
    n.bits = most == Node::kNotNumber ? most : llvm::SaturatingAdd<std::uint64_t>(most, std::bit_width(n.parts.size()));
    break;
  }
  case OrdinalKind::product:
    n.bits = llvm::SaturatingAdd(bitsOf(n.parts[0]), bitsOf(n.parts[1])); // kNotNumber saturates
    break;
  case OrdinalKind::minus:
    n.bits = bitsOf(n.parts[0]);
    break;
  }
  if (n.kind == OrdinalKind::sum || n.kind == OrdinalKind::product || n.kind == OrdinalKind::minus) {
    for (const Ordinal &p : n.parts) {
      n.taken += p.node()->taken;
    }
  }
  if (n.kind == OrdinalKind::minus) {
    n.taken += n.number;
  }
}

} // namespace

Ordinal Ordinals::intern(Node node) {
  if (const auto found = nodes_.find(node); found != nodes_.end()) {
    return Ordinal(&*found);
  }
  node.id = nodes_.size() + 1;
  derive(node);
  return Ordinal(&*nodes_.insert(std::move(node)).first);
}

Ordinals::Stats Ordinals::stats() const {
  return Stats{.nodes = nodes_.size(),
               .orders = cache_.orders.size(),
               .sources = cache_.sources.size(),
               .numbers = cache_.numbers.size(),
               .held = cache_.held,
               .finiteVisits = finiteVisits_};
}

std::expected<Ordinal, math::Error> Ordinals::naturalIfNonnegative(const math::Integer &n) {
  if (n.sign() < 0) {
    return math::internal_error(std::format("A finite ordinal must be at least 0, received {}", n.text()));
  }
  return magnitude(n);
}

Ordinal Ordinals::magnitude(const math::Integer &n) {
  if (n.is_zero()) {
    return Ordinal();
  }
  return intern(Ordinal::Node{.kind = OrdinalKind::natural, .number = n.sign() < 0 ? -n : n, .parts = {}});
}

Ordinal Ordinals::omegaTo(const Ordinal &exponent) {
  if (exponent.isZero()) {
    return natural(1U);
  }
  return intern(Ordinal::Node{.kind = OrdinalKind::omega, .number = {}, .parts = {exponent}});
}

Ordinal Ordinals::sum(std::span<const Ordinal> items) {
  std::vector<Ordinal> parts;
  math::Integer naturals;
  for (const Ordinal &item : items) {
    if (item.isZero()) {
      continue;
    }
    if (item.node()->kind == OrdinalKind::natural) {
      naturals += item.node()->number; // all naturals merge into one
    } else {
      parts.push_back(item);
    }
  }
  for (Ordinal &part : parts) { // (a − n) + m is a + (m − n) where m ≥ n: the minus goes and a shows
    if (part.node()->kind == OrdinalKind::minus && naturals >= part.node()->number) {
      naturals -= part.node()->number;
      part = part.node()->parts[0];
    }
  }
  if (naturals.sign() > 0) {
    parts.push_back(magnitude(naturals));
  }
  marble::sort(parts, byId); // a sum has no order: sorting makes equal sums one node
  if (parts.empty()) {
    return Ordinal();
  }
  if (parts.size() == 1) {
    return parts.front();
  }
  return intern(Ordinal::Node{.kind = OrdinalKind::sum, .number = {}, .parts = std::move(parts)});
}

Ordinal Ordinals::plus(const Ordinal &a, const Ordinal &b) {
  const std::array<Ordinal, 2> both = {a, b};
  return sum(both);
}

Ordinal Ordinals::times(const Ordinal &a, const Ordinal &b) {
  if (a.isZero() || b.isZero()) {
    return Ordinal();
  }
  const auto one = [](const Ordinal &x) {
    return x.node()->kind == OrdinalKind::natural && x.node()->number == math::Integer(1);
  };
  if (one(a) || one(b)) {
    return one(a) ? b : a;
  }
  const bool swap = byId(b, a);
  return intern(
      Node{.kind = OrdinalKind::product, .number = {}, .parts = {swap ? b : a, swap ? a : b}}); // not multiplied out
}

Ordinal Ordinals::product(std::span<const Ordinal> items) {
  Ordinal out = natural(1U);
  for (const Ordinal &item : items) {
    out = times(out, item);
  }
  return out;
}

Ordinals::Compared Ordinals::compare(const Ordinal &a, const Ordinal &b, std::uint64_t limit, std::uint64_t bits) {
  Run run(*this, limit, bits);
  const std::optional<std::strong_ordering> order = run.compare(a, b);
  return Compared{.order = run.over() ? std::nullopt : order, .steps = run.steps()};
}

} // namespace marble::normalize
