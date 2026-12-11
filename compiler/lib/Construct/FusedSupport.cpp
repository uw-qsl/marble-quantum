// The general fused sum's support (FusedSupport.h).

#include "Construct/FusedSupport.h"

#include <map>

#include "marble/Circuit/Gadgets.h"

namespace marble::construct {

using circuit::Qubit;
using math::Integer;
using math::Rational;

std::vector<Flip> compression(const std::vector<std::uint64_t> &codes, unsigned width) {
  std::vector<Flip> out;
  std::vector<std::uint64_t> at = codes;
  std::map<std::uint64_t, std::size_t> occupant; // a code → the support index there
  for (std::size_t i = 0; i < codes.size(); ++i) {
    occupant.emplace(codes[i], i);
  }
  for (std::size_t i = 0; i < codes.size(); ++i) {
    const auto move = [&](unsigned bit) {
      const std::uint64_t from = at[i];
      const std::uint64_t to = from ^ (std::uint64_t{1} << bit);
      out.push_back(Flip{.at = from, .bit = bit});
      const auto a = occupant.find(from);
      const auto b = occupant.find(to);
      const std::optional<std::size_t> there = b == occupant.end() ? std::nullopt : std::optional(b->second);
      const std::size_t here = a->second;
      occupant.erase(from);
      occupant.erase(to);
      occupant.emplace(to, here);
      at[here] = to;
      if (there) {
        occupant.emplace(from, *there);
        at[*there] = from;
      }
    };
    for (const bool set : {true, false}) {
      for (unsigned bit = 0; bit < width; ++bit) {
        const bool want = ((i >> bit) & 1U) != 0;
        const bool have = ((at[i] >> bit) & 1U) != 0;
        if (want != have && want == set) {
          move(bit);
        }
      }
    }
  }
  return out;
}

void flip(circuit::CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Flip &f) {
  std::vector<circuit::Control> controls;
  for (unsigned bit = 0; bit < reg.size(); ++bit) {
    if (bit != f.bit) {
      controls.push_back(circuit::Control{.qubit = reg[bit], .value = ((f.at >> bit) & 1U) != 0});
    }
  }
  b.x(reg[f.bit], controls);
}

Layout::Layout(const std::vector<Integer> &extents) : offset(extents.size()), width(extents.size()) {
  unsigned at = 0;
  for (std::size_t c = extents.size(); c-- > 0;) {
    offset[c] = at;
    width[c] = static_cast<unsigned>(math::register_width(extents[c]));
    at += width[c];
  }
}

std::size_t Layout::place(std::uint64_t code, std::size_t c) const {
  return static_cast<std::size_t>((code >> offset[c]) & ((std::uint64_t{1} << width[c]) - 1));
}

std::optional<std::vector<Entries>> entriesOf(const Side &side, const std::vector<Basis> &bases, const Layout &layout,
                                              const MatchContext &cx) {
  std::vector<Entries> out;
  math::SaturatingCount total(0);
  for (const std::vector<std::size_t> &keys : side.keys) {
    Entries e{{0, Rational(1)}};
    for (std::size_t c = 0; c < keys.size(); ++c) {
      Entries next;
      for (const auto &[code, a] : e) {
        const std::vector<Rational> &mu = bases[c].mu[keys[c]];
        for (std::size_t j = 0; j < mu.size(); ++j) {
          if (!mu[j].is_zero()) {
            next.emplace_back(code | (static_cast<std::uint64_t>(j) << layout.offset[c]), a * mu[j]);
          }
        }
      }
      e = std::move(next);
      total = total + e.size();
      if (!cx.permitsNodes(total, "fused support")) {
        return std::nullopt;
      }
    }
    out.push_back(std::move(e));
  }
  return out;
}

std::optional<Rational> squareAt(std::uint64_t code, const std::vector<Basis> &bases, const Layout &layout,
                                 const math::Context &ctx) {
  constexpr std::string_view what = "a fused sum's core scales";
  if (bases.empty()) {
    return Rational(1);
  }
  const auto squareAtComponent = [&](std::size_t component) -> const Rational & {
    const auto &norms = bases[component].squaredNorms;
    // A rank-one side has no tuple code. Its individual components can span
    // a register wider than the word that holds a multi-vector tuple code.
    return norms.size() == 1 ? norms.front() : norms[layout.place(code, component)];
  };
  Rational out = squareAtComponent(0);
  for (std::size_t c = 1; c < bases.size(); ++c) {
    const Rational &square = squareAtComponent(c);
    if (!ctx.spend_products(math::SaturatingCount(1), out.numerator_bits() + out.denominator_bits(),
                            square.numerator_bits() + square.denominator_bits(), what)) {
      return std::nullopt;
    }
    out *= square;
  }
  return out;
}

} // namespace marble::construct
