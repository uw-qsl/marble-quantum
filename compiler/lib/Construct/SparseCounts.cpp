// The counted register of a sparse diagonal: every input is checked to see that the values factor through the orbits'
// popcounts, then full and half adders are laid out to compute those counts.

#include "Construct/SparseCounts.h"

#include <bit>
#include <map>

#include "marble/Circuit/Gadgets.h"

namespace marble::construct {

using math::Truth;
using math::XId;

std::optional<TreeInput> countedInput(math::ExactExprs &x, const std::vector<math::Integer> &extents,
                                      const std::vector<std::pair<std::uint64_t, XId>> &values, std::uint64_t nodes) {
  std::vector<unsigned> widths;
  unsigned width = 0;
  for (const math::Integer &m : extents) {
    const std::uint64_t bits = math::register_width(m);
    if (bits >= std::numeric_limits<std::uint64_t>::digits - width) {
      return std::nullopt; // the enumeration must fit in its stored code
    }
    widths.push_back(static_cast<unsigned>(bits));
    width += widths.back();
  }
  if ((std::uint64_t{1} << width) > nodes) {
    return std::nullopt; // every input is enumerated below, so 2^w must stay within the nodes budget
  }
  std::vector<unsigned> offsets(extents.size()); // the last component lowest
  for (std::size_t c = extents.size(), at = 0; c-- > 0;) {
    offsets[c] = static_cast<unsigned>(at);
    at += widths[c];
  }
  // the orbits: a bit position across the components of one extent (two or more of them); the other bits alone. A
  // component of one value has no bit (its offset is past the register where it is the highest).
  std::vector<std::vector<unsigned>> orbits;
  std::vector<bool> taken(width, false);
  for (std::size_t c = 0; c < extents.size(); ++c) {
    if (widths[c] == 0 || taken[offsets[c]]) {
      continue;
    }
    std::vector<std::size_t> group;
    for (std::size_t e = c; e < extents.size(); ++e) {
      if (extents[e] == extents[c] && !taken[offsets[e]]) { // the same extent: the same width, not 0
        group.push_back(e);
      }
    }
    if (group.size() < 2) {
      continue;
    }
    for (unsigned p = 0; p < widths[c]; ++p) {
      std::vector<unsigned> orbit;
      for (const std::size_t e : group) {
        orbit.push_back(offsets[e] + p);
        taken[offsets[e] + p] = true;
      }
      orbits.push_back(std::move(orbit));
    }
  }
  if (orbits.empty()) {
    return std::nullopt;
  }
  std::vector<unsigned> alone;
  for (unsigned bit = 0; bit < width; ++bit) {
    if (!taken[bit]) {
      alone.push_back(bit);
    }
  }
  // an input's feature code: each orbit's popcount on bit_width(|orbit|) bits, then the bits alone
  std::vector<unsigned> countWidths;
  auto featureWidth = static_cast<unsigned>(alone.size());
  for (const std::vector<unsigned> &orbit : orbits) {
    countWidths.push_back(static_cast<unsigned>(std::bit_width(orbit.size())));
    featureWidth += countWidths.back();
  }
  const auto feature = [&](std::uint64_t input) {
    std::uint64_t code = 0;
    unsigned at = 0;
    for (std::size_t o = 0; o < orbits.size(); ++o) {
      std::uint64_t count = 0;
      for (const unsigned bit : orbits[o]) {
        count += (input >> bit) & 1U;
      }
      code |= count << at;
      at += countWidths[o];
    }
    for (const unsigned bit : alone) {
      code |= ((input >> bit) & 1U) << at++;
    }
    return code;
  };
  // the values factor through the features: equal features, equal values (0 off the codes), on every input
  std::map<std::uint64_t, XId> valueOf;
  for (const auto &[code, v] : values) {
    valueOf.emplace(code, v);
  }
  std::map<std::uint64_t, std::optional<XId>> seen;
  for (std::uint64_t input = 0; input < (std::uint64_t{1} << width); ++input) {
    const auto found = valueOf.find(input);
    const std::optional<XId> v = found == valueOf.end() ? std::nullopt : std::optional(found->second);
    const auto [it, made] = seen.try_emplace(feature(input), v);
    if (made) {
      continue;
    }
    if (it->second.has_value() != v.has_value() || (v && x.equals(*it->second, *v) != Truth::yes)) {
      return std::nullopt;
    }
  }
  if (seen.size() == (std::uint64_t{1} << width)) {
    return std::nullopt; // nothing merges
  }
  // the adders: each orbit's bits by weight, three at a time into a sum and a carry, then two into a half adder
  TreeInput out{.adders = {}, .features = {}, .width = featureWidth, .values = {}};
  for (std::size_t o = 0; o < orbits.size(); ++o) {
    std::vector<std::vector<unsigned>> byWeight(countWidths[o] + 1);
    byWeight[0] = orbits[o];
    for (std::size_t w = 0; w < byWeight.size(); ++w) {
      while (byWeight[w].size() >= 2) {
        std::vector<unsigned> &here = byWeight[w];
        const bool full = here.size() >= 3;
        const SparseDiagonal::Adder adder{.full = full, .a = here[0], .b = here[1], .c = full ? here[2] : 0};
        here.erase(here.begin(), here.begin() + (full ? 3 : 2));
        here.push_back(full ? adder.c : adder.b); // the sum, in place
        out.adders.push_back(adder);
        if (w + 1 >= byWeight.size()) {
          return std::nullopt; // never: |orbit| < 2^countWidth
        }
        byWeight[w + 1].push_back(width + static_cast<unsigned>(out.adders.size()) - 1); // the carry
      }
    }
    for (unsigned w = 0; w < countWidths[o]; ++w) {
      if (byWeight[w].size() != 1) {
        return std::nullopt; // never: a count of m bits has bit_width(m) bits, each a qubit
      }
      out.features.push_back(byWeight[w].front());
    }
  }
  out.features.insert(out.features.end(), alone.begin(), alone.end());
  for (const auto &[code, v] : seen) {
    if (v) {
      out.values.emplace_back(code, *v);
    }
  }
  return out;
}

} // namespace marble::construct
