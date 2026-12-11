// The compression's frame (CompressionFrame.h).

#include "Construct/CompressionFrame.h"

#include <format>

#include "Construct/CompressionData.h"

#include "marble/Circuit/Gadgets.h"

namespace marble::construct {

using math::Rational;
using math::XId;

Frame::Frame(math::ExactExprs &x, const Plan &plan, const std::vector<Stored> &stored, unsigned width)
    : x_(x), plan_(plan), stored_(stored), rows_(std::uint64_t{1} << width, Rational(1)), zero_(x.number(Rational(0))) {
  std::vector<bool> valid(rows_.size(), false);
  for (std::size_t i = 0; i < stored.size(); ++i) {
    valid[stored[i].code] = true;
    rows_[stored[i].code] = *math::divide(Rational(1), Rational(math::power2(plan.group.weight(i))));
  }
  for (std::uint64_t code = 0; code < rows_.size(); ++code) {
    if (!valid[code]) {
      padding_.push_back(code);
    }
  }
}

Frame::Column Frame::column(const RVector &g, const Rational &n) const {
  Column out{.k = std::vector(rows_.size(), Rational(0)), .scale = *math::divide(Rational(1), n)};
  const RVector image = plan_.group.hadamard(g);
  for (std::size_t i = 0; i < image.size(); ++i) {
    out.k[stored_[i].code] = image[i];
  }
  return out;
}

std::vector<XId> Frame::values(const Column &c) const {
  std::vector<XId> out(rows_.size(), zero_);
  for (std::size_t code = 0; code < rows_.size(); ++code) {
    if (!c.k[code].is_zero()) {
      const Rational inverse = *math::divide(Rational(1), rows_[code] * c.scale);
      out[code] = inverse == Rational(1) ? x_.number(c.k[code])
                                         : x_.quotient(x_.number(c.k[code]), x_.sqrt(x_.number(inverse)));
    }
  }
  return out;
}

std::optional<Frame::Column> Frame::pad(Orthogonal &known, Pool &pool) const {
  if (pool.padding < padding_.size()) {
    Column out{.k = std::vector(rows_.size(), Rational(0)), .scale = Rational(1)};
    out.k[padding_[pool.padding++]] = Rational(1);
    return out;
  }
  while (pool.unit < stored_.size()) {
    RVector e(stored_.size(), Rational(0));
    e[pool.unit++] = Rational(1);
    if (extend(known, e, x_.context(), std::numeric_limits<std::size_t>::max(), "a frame's padding") ==
        Extended::added) {
      return column(known.g.back(), known.norm2.back());
    }
  }
  return std::nullopt;
}

ScaledBlock windowBlock(const Block &b, const Rational &c, unsigned e) {
  const std::size_t n = std::size_t{1} << e;
  const std::size_t m = b.left.g.size();
  ScaledBlock out{.m = std::vector(n, std::vector(n, Rational(0))),
                  .rows = std::vector(n, Rational(1)),
                  .cols = std::vector(n, Rational(1))};
  for (std::size_t i = 0; i < m; ++i) {
    out.rows[i] = *math::divide(Rational(1), b.left.norm2[i]);
    out.cols[i] = *math::divide(Rational(1), b.right.norm2[i]);
    for (std::size_t j = 0; j < m; ++j) {
      out.m[i][j] = b.m[i][j];
    }
  }
  for (std::size_t p = m; p < n; ++p) {
    out.m[p][p] = c;
  }
  return out;
}

ScaledReduction changeOf(math::ExactExprs &x, const Involution &g, std::uint64_t extent) {
  const unsigned w = static_cast<unsigned>(math::register_width(math::Integer(static_cast<std::int64_t>(extent))));
  const std::size_t codes = std::size_t{1} << w;
  const XId zero = x.number(Rational(0));
  std::vector<Vector> list(codes, Vector(codes, zero));
  for (std::size_t v = 0; v < codes; ++v) {
    list[v][v] = x.number(Rational(1));
  }
  for (const auto &[a, b] : g.cycles) {
    list[a][b] = x.number(Rational(1));
    list[b][a] = x.number(Rational(-1));
  }
  return basisOf(x, list, w);
}

std::expected<std::vector<PaddingBlock>, math::Error> paddingBlocks(const math::Integer &extent) {
  // a compressed register's extent (its N² within Budget::value_size): w below 64 and the extent a 64-bit value
  const std::uint64_t w = math::register_width(extent);
  const std::optional<std::uint64_t> small = extent.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  if (w >= 64 || !small) {
    return math::internal_error(
        std::format("A compressed register's extent {} must be a 64-bit value on fewer than 64 qubits, found {} qubits",
                    extent.text(), w));
  }
  const std::uint64_t end = std::uint64_t{1} << w;
  std::uint64_t lo = *small;
  std::vector<PaddingBlock> out;
  while (lo < end) {
    unsigned bits = 0; // the largest aligned block that starts at lo and ends within the codes
    while (bits < w && lo % (std::uint64_t{2} << bits) == 0 && lo + (std::uint64_t{2} << bits) <= end) {
      ++bits;
    }
    out.push_back(PaddingBlock{.lo = lo, .bits = bits});
    lo += std::uint64_t{1} << bits;
  }
  return out;
}

} // namespace marble::construct
