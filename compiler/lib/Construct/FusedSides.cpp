// The fused sum's sides (FusedSides.h): the vectors a summand's diagonal pieces give, exact, at each component.

#include "Construct/FusedSides.h"
#include "Construct/Rationals.h"

#include <algorithm>
#include <cassert>
#include <ranges>

#include "Construct/Diagonal.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Support/Check.h"
#include "marble/math/ExactEval.h"
#include "marble/math/Sorting.h"
#include "marble/math/Vectors.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::construct {

using math::Rational;
using math::Truth;
using math::XId;

namespace {

// If every summand of a weight factor pins the index at a fixed point, the whole vector is zero
// elsewhere. At those points evaluate the original weight, including its other factors and any overlap.
mlir::FailureOr<std::optional<std::vector<std::uint64_t>>> fixedSupport(MatchContext &cx, const normalize::Term &comp,
                                                                        const normalize::Env &env,
                                                                        std::span<const math::ExprId> factors,
                                                                        math::Denoter &denoter, std::uint64_t extent) {
  for (const math::ExprId factor : factors) {
    MARBLE_CHECK(summands, cx.queries.additiveSummands(factor));
    std::vector<std::uint64_t> positions;
    bool finite = true;
    for (const math::ExprId term : *summands) {
      MARBLE_CHECK(multipliers, cx.queries.factors(comp, env, term));
      bool pinned = false;
      for (const math::ExprId f : *multipliers) {
        auto pin = cx.queries.pinOn(f, comp.row, 1);
        if (!pin) {
          pin = cx.queries.pinOn(f, comp.col, 1);
        }
        if (!pin) {
          continue;
        }
        const auto index = denoter.index(pin->image, {});
        if (!index) {
          if (math::implementation_fault(index.error().code)) {
            (void)reportInternalError(cx.queries.terms().here(), "reading a fused vector's support", index.error());
            return mlir::failure();
          }
          continue;
        }
        if (index->size() == 1) {
          if (const auto at = index->front().as_natural_at_most(extent - 1)) {
            positions.push_back(*at);
          }
          pinned = true;
          break;
        }
      }
      if (!pinned) {
        finite = false;
        break;
      }
    }
    if (finite) {
      marble::sort(positions);
      positions.erase(std::ranges::unique(positions).begin(), positions.end());
      return std::optional(std::move(positions));
    }
  }
  return std::optional<std::vector<std::uint64_t>>();
}

// A summand's vector at component c of a side: its diagonal piece's weight at each value, 0 at padding codes; all 1
// for no piece. none where the piece is no diagonal of fixed data; nullopt after a diagnostic.
std::optional<std::optional<Vector>> vectorOf(MatchContext &cx, std::optional<normalize::TermId> piece,
                                              const math::Integer &extent, const normalize::Env &env) {
  math::ExactExprs &x = cx.exact;
  const std::optional<std::uint64_t> values =
      extent.as_natural_at_most(std::numeric_limits<std::uint64_t>::max()); // enumerable(): within Budget::value_size
  if (extent.sign() <= 0 ||
      !cx.permits(values.has_value(), "fused vector extent", select::UnfinishedReason::numberLimit)) {
    return std::optional<Vector>();
  }
  const std::uint64_t m = *values;
  Vector out(std::uint64_t{1} << math::register_width(extent), x.number(Rational(0)));
  if (!piece) {
    std::fill_n(out.begin(), m, x.number(Rational(1)));
    return std::optional(std::move(out));
  }
  const normalize::Term &comp = cx.queries.terms().at(*piece);
  std::optional<std::optional<DiagonalWeight>> weight = diagonalOf(cx, comp, env);
  if (!weight) {
    return std::nullopt;
  }
  if (!weight->has_value() || (*weight)->readsFamilies) {
    return std::optional<Vector>(); // no diagonal: not a rank-one side
  }
  std::optional<math::ExprId> w = cx.build.product((*weight)->factors);
  if (!w) {
    return std::nullopt;
  }
  math::Denoter denoter(x, cx.fixed);
  const auto support = fixedSupport(cx, comp, env, (*weight)->reading, denoter, m);
  if (mlir::failed(support)) {
    return std::nullopt;
  }
  const auto read = [&](std::uint64_t v) {
    const std::vector<math::Integer> point{math::Integer(static_cast<std::int64_t>(v))};
    const math::Denoter::Variables at{{comp.row, point}, {comp.col, point}};
    std::expected<XId, math::Error> value = denoter.scalar(*w, at);
    if (!value.has_value()) {
      if (value.error().code != math::ErrorCode::misuse && cx.searchOutcome != nullptr)
        cx.searchOutcome->include(select::NotFinished::fromRefusal("fused scalar", value.error()));
      return false; // it reads a parameter: not fixed data
    }
    out[v] = *value;
    return true;
  };
  if (*support) {
    if (!std::ranges::all_of(**support, read)) {
      return std::optional<Vector>();
    }
  } else {
    for (std::uint64_t v = 0; v < m; ++v) {
      if (!read(v)) {
        return std::optional<Vector>();
      }
    }
  }
  return std::optional(std::move(out));
}

std::optional<std::optional<FusedDataCache::Values>> readVector(MatchContext &cx,
                                                                std::optional<normalize::TermId> piece,
                                                                const math::Integer &extent,
                                                                const normalize::Env &env) {
  using Out = std::optional<FusedDataCache::Values>;
  auto read = vectorOf(cx, piece, extent, env);
  if (!read) {
    return std::nullopt;
  }
  if (!*read) {
    return Out{};
  }
  auto &x = cx.exact;
  const auto squared = math::squared_norm(x, **read);
  const auto zero = x.is_zero(squared);
  if (zero != Truth::no) {
    (void)cx.permits(zero != Truth::unknown, "fused vector norm", select::UnfinishedReason::unresolvedNorm);
    return Out{};
  }
  const auto norm = math::register_width(extent) == 0 ? (*read)->front() : x.sqrt(squared);
  return Out(FusedDataCache::Values{.entries = **std::move(read), .norm = norm});
}

} // namespace

std::optional<std::optional<Side>> sideOf(MatchContext &cx, std::span<const RankOneSummand> summands, bool rows,
                                          const std::vector<math::Integer> &extents, const normalize::Env &env,
                                          FusedDataCache *vectors) {
  math::ExactExprs &x = cx.exact;
  Side side{.lists = std::vector<std::vector<Vector>>(extents.size()),
            .keys = std::vector<std::vector<std::size_t>>(summands.size()),
            .norms = {}};
  struct KnownVector {
    std::size_t key;
    XId norm;
  };
  struct ComponentVectors {
    llvm::DenseMap<std::uint32_t, KnownVector> pieces;
    llvm::DenseMap<llvm::hash_code, llvm::SmallVector<std::size_t, 1>> vectorsByHash;
    std::optional<KnownVector> unit;
  };
  std::vector<ComponentVectors> known(extents.size());
  for (std::size_t k = 0; k < summands.size(); ++k) {
    XId norm = x.number(Rational(1));
    for (std::size_t c = 0; c < extents.size(); ++c) {
      const std::optional<normalize::TermId> piece = rows ? summands[k].rows[c] : summands[k].cols[c];
      auto &component = known[c];
      const auto foundPiece = piece ? component.pieces.find(piece->value) : component.pieces.end();
      const KnownVector *saved = piece ? (foundPiece == component.pieces.end() ? nullptr : &foundPiece->second)
                                       : (component.unit ? &*component.unit : nullptr);
      if (saved != nullptr) {
        side.keys[k].push_back(saved->key);
        norm = x.mul(norm, saved->norm);
        continue;
      }
      const FusedDataCache::Values *values = nullptr;
      if (vectors && piece) {
        const auto cached = vectors->byPiece.find(piece->value);
        if (cached != vectors->byPiece.end()) {
          values = &cached->second;
        }
      }
      std::optional<FusedDataCache::Values> own;
      if (!values) {
        auto read = readVector(cx, piece, extents[c], env);
        if (!read) {
          return std::nullopt;
        }
        if (!*read) {
          return std::optional<Side>();
        }
        if (vectors && piece) {
          values = &vectors->byPiece.try_emplace(piece->value, **std::move(read)).first->second;
        } else {
          own.emplace(**std::move(read));
          values = &*own;
        }
      }
      const auto &v = values->entries;
      const XId length = values->norm;
      norm = x.mul(norm, length);
      std::vector<Vector> &list = side.lists[c];
      const auto entries = llvm::map_range(v, [](const XId entry) { return entry.value; });
      auto &keys = component.vectorsByHash[llvm::hash_combine_range(entries.begin(), entries.end())];
      const auto found = llvm::find_if(keys, [&](std::size_t key) { return list[key] == v; });
      const auto key = found == keys.end() ? list.size() : *found;
      side.keys[k].push_back(key);
      if (found == keys.end()) {
        side.orthogonal = side.orthogonal && llvm::all_of(list, [&](const Vector &other) {
                            return x.is_zero(math::inner_product(x, other, v)) == Truth::yes;
                          });
        keys.push_back(key);
        if (own) {
          list.push_back(std::move(own->entries));
        } else {
          list.push_back(v);
        }
      }
      if (piece) {
        component.pieces.try_emplace(piece->value, KnownVector{.key = key, .norm = length});
      } else {
        component.unit = KnownVector{.key = key, .norm = length};
      }
    }
    side.norms.push_back(norm);
  }
  return std::optional<Side>(std::move(side));
}

std::vector<Direction> directionsOf(math::ExactExprs &x, const std::vector<Vector> &list, unsigned width) {
  std::vector<Direction> out;
  out.reserve(list.size());
  for (const Vector &vector : list) {
    const bool phased = width > 0 && math::is_real(x, vector) != Truth::yes;
    out.push_back(Direction{.phased = phased ? math::as_phase_times_real(x, vector) : std::nullopt});
  }
  return out;
}

std::optional<std::vector<Vector>> basisVectors(math::ExactExprs &x, const std::vector<Vector> &list,
                                                const std::vector<Direction> &directions, bool columns) {
  const bool phased = std::ranges::any_of(directions, [](const Direction &d) { return d.phased.has_value(); });
  const bool conjugated =
      columns && std::ranges::any_of(list, [&](const Vector &v) { return math::is_real(x, v) != Truth::yes; });
  if (!phased && !conjugated) {
    return std::nullopt;
  }
  std::vector<Vector> out;
  out.reserve(list.size());
  for (std::size_t k = 0; k < list.size(); ++k) {
    const Vector &direction = directions[k].phased.has_value() ? directions[k].phased->direction : list[k];
    out.push_back(columns ? math::conj(x, direction) : direction);
  }
  return out;
}

std::optional<XId> lambdaOf(MatchContext &cx, const RankOneSummand &summand) {
  math::ExactExprs &x = cx.exact;
  math::Denoter denoter(x, cx.fixed);
  XId lambda = x.number(Rational(1));
  for (const math::ExprId s : summand.scale) {
    std::expected<XId, math::Error> fixed = denoter.scalar(s, {});
    if (!fixed.has_value()) {
      if (fixed.error().code != math::ErrorCode::misuse && cx.searchOutcome != nullptr)
        cx.searchOutcome->include(select::NotFinished::fromRefusal("fused scalar", fixed.error()));
      return std::nullopt;
    }
    lambda = x.mul(lambda, *fixed);
  }
  return lambda;
}

namespace {

llvm::hash_code columnsHash(const std::vector<Vector> &list) {
  auto key = llvm::hash_value(list.size());
  for (const auto &column : list) {
    const auto ids = llvm::map_range(column, [](math::XId id) { return id.value; });
    key = llvm::hash_combine(key, llvm::hash_combine_range(ids.begin(), ids.end()));
  }
  return key;
}

// A projection depends on the ordered basis and the vector. A dependent vector
// leaves the basis alone, so suffixes can reuse it even when earlier inputs differ.
std::optional<Reduction> project(const math::Context &ctx, const math::ExactExprs &x, const Orthogonal &basis,
                                 const Vector &vector, std::size_t &state, FusedDataCache *cache) {
  constexpr std::string_view source = "a fused sum's Gram–Schmidt";
  const auto compute = [&]() -> std::optional<Reduction> {
    RVector values;
    for (const XId entry : vector) {
      auto value = x.rational(entry);
      if (!value) {
        return std::nullopt;
      }
      values.push_back(*std::move(value));
    }
    return reduce(basis, values, ctx, source);
  };
  if (!cache) {
    return compute();
  }
  const auto ids = llvm::map_range(vector, [](XId id) { return id.value; });
  auto &matching = cache->projectedVectors[llvm::hash_combine(state, llvm::hash_combine_range(ids.begin(), ids.end()))];
  const auto found =
      llvm::find_if(matching, [&](const auto &saved) { return saved.before == state && saved.column == vector; });
  if (found != matching.end()) {
    state = found->after;
    return found->projection;
  }
  auto result = compute();
  if (result) {
    const auto after = result->dependent ? state : cache->nextBasis++;
    matching.push_back({.before = state, .after = after, .column = vector, .projection = *result});
    state = after;
  }
  return result;
}

} // namespace

std::optional<Basis> gramSchmidt(const math::Context &ctx, const math::ExactExprs &x, const std::vector<Vector> &list,
                                 FusedDataCache *cache) {
  Basis out;
  if (!list.empty() && list.front().size() == 1) { // one value: the basis is +1, as basisOf's at width 0
    out.g.push_back({Rational(1)});
    out.squaredNorms.emplace_back(1);
    for (const Vector &vector : list) {
      std::optional<Rational> q = x.rational(vector.front());
      if (!q) {
        return std::nullopt;
      }
      out.mu.push_back({*std::move(q)});
    }
    return out;
  }
  Orthogonal basis;
  std::size_t basisId = 0;
  for (const Vector &vector : list) {
    std::optional<Reduction> r = project(ctx, x, basis, vector, basisId, cache);
    if (!r) {
      return std::nullopt;
    }
    std::vector<Rational> mu = std::move(r->mu);
    if (!r->dependent) {
      mu.emplace_back(1);
      if (!append(basis, *std::move(r), ctx, "a fused sum's Gram–Schmidt")) {
        return std::nullopt;
      }
    }
    out.mu.push_back(std::move(mu));
  }
  out.g = std::move(basis.g);
  out.squaredNorms = std::move(basis.norm2);
  for (std::vector<Rational> &mu : out.mu) {
    mu.resize(out.g.size(), Rational(0));
  }
  return out;
}

namespace {

ScaledReduction computeBasisRotations(math::ExactExprs &x, const std::vector<Vector> &list, unsigned width) {
  if (width == 0) {
    return std::vector<TwoLevel>{}; // one value: its vector is its norm, the basis is 1
  }
  const std::size_t rows = std::size_t{1} << width;
  if (std::optional<ScaledColumns> scaled = normalizedColumns(x, list, rows)) {
    return reduce(x, *std::move(scaled), width, true); // rational vectors by their scales, else their values
  }
  std::vector<std::vector<XId>> columns(rows, std::vector<XId>(list.size()));
  for (std::size_t j = 0; j < list.size(); ++j) {
    const XId norm = x.sqrt(math::squared_norm(x, list[j]));
    for (std::size_t i = 0; i < list[j].size(); ++i) {
      columns[i][j] = x.quotient(list[j][i], norm);
    }
  }
  return reduce(x, std::move(columns), width, true);
}

} // namespace

ScaledReduction basisOf(math::ExactExprs &x, const std::vector<Vector> &list, unsigned width, FusedDataCache *cache) {
  if (!cache || width == 0) {
    return computeBasisRotations(x, list, width);
  }
  auto &known = cache->rotationsByBasis[llvm::hash_combine(width, columnsHash(list))];
  const auto found =
      llvm::find_if(known, [&](const auto &saved) { return saved.width == width && saved.columns == list; });
  if (found != known.end()) {
    return found->rotations;
  }
  auto rotations = computeBasisRotations(x, list, width);
  if (!rotations) {
    return rotations;
  }
  known.push_back({.width = width, .columns = list, .rotations = *rotations});
  return rotations;
}

namespace {

// Ry (or Rz) at a two-level rotation's angle on its bit of `reg`, controlled on every other bit holding its row's.
void twoLevel(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> reg, const TwoLevel &r, XId angle) {
  assert(r.before.empty() && "a placed rotation's CNOTs are DenseCore's to write (writeCore)");
  std::vector<circuit::Control> controls;
  for (unsigned bit = 0; bit < reg.size(); ++bit) {
    if (bit != r.bit) {
      controls.push_back(circuit::Control{.qubit = reg[bit], .value = ((r.at >> bit) & 1U) != 0});
    }
  }
  if (r.gate == TwoLevelGate::rz) {
    b.rz(reg[r.bit], angle, controls);
  } else {
    b.ry(reg[r.bit], angle, controls);
  }
}

} // namespace

void writeRotations(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> reg, llvm::ArrayRef<TwoLevel> rotations,
                    bool inverted) {
  if (!inverted) {
    for (const TwoLevel &r : rotations) {
      twoLevel(b, reg, r, r.angle);
    }
    return;
  }
  for (const TwoLevel &r : std::views::reverse(rotations)) {
    twoLevel(b, reg, r, b.exact().neg(r.angle));
  }
}

void writeBases(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> reg,
                const std::vector<math::Integer> &extents, const std::vector<std::vector<TwoLevel>> &reductions,
                bool inverted, llvm::ArrayRef<std::size_t> shared) {
  const std::vector<std::vector<circuit::Qubit>> parts = components(reg, extents);
  for (std::size_t c = 0; c < parts.size(); ++c) {
    const llvm::ArrayRef<TwoLevel> all = reductions[c];
    const std::size_t k = shared.empty() ? 0 : shared[c];
    const llvm::ArrayRef<TwoLevel> head = all.take_front(k);
    const llvm::ArrayRef<TwoLevel> tail = all.drop_front(k);
    const auto hoisted = [&] {
      const circuit::CircuitBuilder::Uncontrolled none(b);
      writeRotations(b, parts[c], head, inverted);
    };
    if (!inverted) {
      hoisted();
    }
    writeRotations(b, parts[c], tail, inverted);
    if (inverted) {
      hoisted();
    }
  }
}

void basesLemma(math::ExactExprs &x, const std::vector<TwoLevel> &reduction, unsigned width, bool inverted,
                select::Inventory &inventory, std::size_t shared) {
  for (std::size_t k = 0; k < reduction.size(); ++k) {
    assert(reduction[k].before.empty() && "a placed rotation's CNOTs are DenseCore's to count (coreLemma)");
    inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::ry,
                                                 .controls = width - 1,
                                                 .angle = inverted ? x.neg(reduction[k].angle) : reduction[k].angle,
                                                 .count = x.number(Rational(1)),
                                                 .cancels = k < shared});
  }
}

} // namespace marble::construct
