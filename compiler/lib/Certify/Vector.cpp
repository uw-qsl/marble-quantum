// Vector.h's helpers: which components are small, a piece's and a vector's identity, and the merging of like pieces.

#include "Certify/Vector.h"

namespace marble::certify {

std::vector<std::int64_t> smallComponents(const math::Context &ctx, const std::vector<math::PolyId> &extents) {
  std::vector<std::int64_t> out;
  for (const math::PolyId e : extents) {
    const std::optional<math::Rational> v = ctx.constant_value(e);
    const std::optional<std::uint64_t> small =
        v && v->is_integer() ? v->numerator().as_natural_at_most(kSmallExtent) : std::nullopt;
    out.push_back(small ? static_cast<std::int64_t>(*small) : 0); // 0 where it is past kSmallExtent
  }
  return out;
}

std::string key(const Piece &p) {
  std::string out;
  for (std::size_t k = 0; k < p.large.size(); ++k) {
    if (!p.large[k]) {
      out += "s" + std::to_string(p.small[k]) + ";";
      continue;
    }
    const Support &s = *p.large[k];
    out += s.turn.text() + "[";
    for (const math::PolyId c : s.taper) {
      out += std::to_string(c.value()) + ",";
    }
    out += "]" + std::to_string(s.lower.value()) + ".." + std::to_string(s.upper.value()) + ";";
  }
  return out;
}

std::string key(const Vector &v) {
  std::string out;
  for (const Piece &p : v.pieces) {
    out += std::to_string(p.coefficient.value) + "·" + key(p) + "|";
  }
  for (const auto &[name, at] : v.from) {
    out += name + "≥" + at.text() + ";";
  }
  return out;
}

void merge(math::ExactExprs &x, Vector &v) {
  std::map<std::string, std::size_t> at;
  std::vector<Piece> out;
  // each identity's coefficients, summed once at the end: one sum of k terms, where adding them one at a time would
  // flatten a growing sum k times, quadratic in k
  std::vector<std::vector<math::XId>> parts;
  for (Piece &p : v.pieces) {
    const auto [found, made] = at.try_emplace(key(p), out.size());
    if (made) {
      parts.push_back({p.coefficient});
      out.push_back(std::move(p));
    } else {
      parts[found->second].push_back(p.coefficient);
    }
  }
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (parts[i].size() > 1) {
      out[i].coefficient = x.add(parts[i]);
    }
  }
  v.pieces = std::move(out);
}

} // namespace marble::certify
