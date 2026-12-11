// The fused sum's general case: Σ_k λ_k·u_k·v_kᵀ with λ_k and the vectors rational, where a side's lists are not
// orthogonal or the keys are not a diagonal's. Per component an orthogonal basis g of its list by Gram–Schmidt over Q
// (FusedSides.cpp), q = g/‖g‖ the first columns of a unitary Q_c (two-level rotations, as in the orthogonal case).
// Then Σ_k T_k = (⊗Q_u)·C·(⊗Q_v)ᵀ with the core C = diag(√r)·C′·diag(√c) on tuples of basis places:
// C′[ι, κ] = Σ_k λ_k·Π_c μ_{k,c}[ι_c]·Π_d μ_{k,d}[κ_d], rational, and r_ι = Π_c ‖g_{c,ι_c}‖², c_κ likewise.
// The bases are isometries on the span, so ‖Σ_k T_k‖ = ‖C‖: α = σ₁ of the sum, exact where σ₁² has degree at most 2,
// else a certified A ≥ σ₁ within 2^−τ (Spectral.h). C is 0 off the tuples some summand reaches (per summand the
// product of its coefficients' supports: no enumeration of the register), so each side's support codes are compressed
// onto 0..m − 1 by multi-controlled X's (a permutation of codes, each code moved along a path above its place, so that
// no placed code moves), and C on the compressed registers is Dense's core (DenseCore.cpp). The columns' register past
// the core's bits is postselected: a column off the support is 0. Padding: the vectors are 0 on padding codes, so the
// bases send those past the list's places, off the support.

#include <map>
#include <ranges>
#include <set>

#include "Construct/ConstructionAdapter.h"
#include "Construct/FusedCore.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Support/Check.h"
#include "llvm/ADT/Hashing.h"

namespace marble::construct {
namespace {

using math::Integer;
using math::Rational;
using math::XId;

unsigned bits(std::uint64_t m) {
  return static_cast<unsigned>(math::register_width(Integer(static_cast<std::int64_t>(m))));
}

std::optional<std::optional<DenseCore>> coreOf(MatchContext &cx, const ScaledBlock &block, unsigned width,
                                               FusedDataCache *cache) {
  if (!cache) {
    return denseCore(cx, block, width);
  }
  const auto hash = [](llvm::ArrayRef<Rational> entries) {
    const auto values = llvm::map_range(entries, [](const Rational &entry) { return entry.hash(); });
    return llvm::hash_combine_range(values.begin(), values.end());
  };
  auto key = llvm::hash_combine(width, hash(block.rows), hash(block.cols));
  for (const auto &row : block.m) {
    key = llvm::hash_combine(key, hash(row));
  }
  auto &sameHash = cache->coresByBlock[key];
  const auto found = llvm::find_if(sameHash, [&](const auto &saved) {
    return saved.width == width && saved.block.rows == block.rows && saved.block.cols == block.cols &&
           saved.block.m == block.m;
  });
  if (found != sameHash.end()) {
    return std::optional(found->circuit);
  }
  auto result = denseCore(cx, block, width);
  if (result && *result) {
    sameHash.push_back({.width = width, .block = block, .circuit = **result});
  }
  return result;
}

} // namespace

mlir::FailureOr<std::optional<Leaf>> fuseCore(MatchContext &cx, MatrixType type, std::span<const XId> lambdas,
                                              const Side &u, const Side &v, const std::vector<Integer> &rows,
                                              const std::vector<Integer> &cols, FusedDataCache *cache) {
  const auto none = [] { return std::optional<Leaf>(); };
  math::ExactExprs &x = cx.exact;
  std::vector<Basis> rowBases;
  std::vector<Basis> colBases;
  for (const auto &[side, bases] : {std::pair{&u, &rowBases}, std::pair{&v, &colBases}}) {
    for (const std::vector<Vector> &list : side->lists) {
      std::optional<Basis> basis = gramSchmidt(cx.queries.context(), x, list, cache);
      if (!basis) {
        return none(); // an entry not rational
      }
      bases->push_back(*std::move(basis));
    }
  }
  const Layout rowLayout(rows);
  const Layout colLayout(cols);
  const auto coordinates = [&](const Side &side, const std::vector<Basis> &bases,
                               const Layout &layout) -> std::optional<std::vector<Entries>> {
    if (lambdas.size() > 1) {
      return entriesOf(side, bases, layout, cx);
    }
    // Each component spans just its first basis vector. Size-one components
    // use the unit basis and retain their signed coefficient in mu.
    Rational scale(1);
    for (const auto &basis : bases) {
      scale *= basis.mu.front().front();
    }
    return std::vector<Entries>{{{0, std::move(scale)}}};
  };
  std::optional<std::vector<Entries>> left = coordinates(u, rowBases, rowLayout);
  std::optional<std::vector<Entries>> right = coordinates(v, colBases, colLayout);
  if (!left || !right) {
    return none(); // the supports past the budget's nodes
  }
  std::map<std::pair<std::uint64_t, std::uint64_t>, Rational> core;
  math::SaturatingCount work(0);
  for (std::size_t k = 0; k < lambdas.size(); ++k) {
    std::optional<Rational> lambda = x.rational(lambdas[k]);
    work = work + (math::SaturatingCount((*left)[k].size()) * (*right)[k].size());
    if (!lambda || !cx.permitsNodes(work, "fused core")) {
      return none(); // a scale not rational, or the core past the budget's nodes
    }
    for (const auto &[r, a] : (*left)[k]) {
      for (const auto &[c, b] : (*right)[k]) {
        core[{r, c}] += *lambda * a * b;
      }
    }
  }
  std::set<std::uint64_t> rowSet;
  std::set<std::uint64_t> colSet;
  for (const auto &[at, e] : core) {
    if (!e.is_zero()) {
      rowSet.insert(at.first);
      colSet.insert(at.second);
    }
  }
  const std::vector<std::uint64_t> rowCodes(rowSet.begin(), rowSet.end());
  const std::vector<std::uint64_t> colCodes(colSet.begin(), colSet.end());
  const unsigned rowCore = bits(rowCodes.size());
  const unsigned colCore = bits(colCodes.size());
  const unsigned d0 = denseBits(rowCore, colCore);
  if (rowCodes.empty() || !cx.permitsWidth(d0, 63 / 3, "fused core") ||
      !cx.permitsNodes(math::SaturatingCount(std::uint64_t{1} << (3 * d0)), "fused core")) {
    return none(); // the sum is 0, or the core's n³ past the budget's nodes
  }
  const std::uint64_t n = std::uint64_t{1} << d0;
  const std::uint64_t reached = std::uint64_t{1} << colCore; // the core's columns an input reaches
  ScaledBlock block{.m = std::vector(n, std::vector(reached, Rational(0))),
                    .rows = std::vector(n, Rational(1)),
                    .cols = std::vector(reached, Rational(1))};
  const math::Context &ctx = cx.queries.context();
  for (std::size_t i = 0; i < rowCodes.size(); ++i) {
    std::optional<Rational> square = squareAt(rowCodes[i], rowBases, rowLayout, ctx);
    if (!square.has_value()) {
      return none(); // past the meter's work
    }
    block.rows[i] = *std::move(square);
    for (std::size_t j = 0; j < colCodes.size(); ++j) {
      const auto e = core.find({rowCodes[i], colCodes[j]});
      block.m[i][j] = e == core.end() ? Rational(0) : e->second;
    }
  }
  for (std::size_t j = 0; j < colCodes.size(); ++j) {
    std::optional<Rational> square = squareAt(colCodes[j], colBases, colLayout, ctx);
    if (!square.has_value()) {
      return none();
    }
    block.cols[j] = *std::move(square);
  }
  std::optional<std::optional<DenseCore>> dense = coreOf(cx, block, d0, cache);
  if (!dense) {
    return mlir::failure();
  }
  if (!dense->has_value()) {
    return none();
  }
  MARBLE_CHECK(rowsWidth, widthOrReportedFault(cx.queries.terms().here(), "building a fused core", rows));
  MARBLE_CHECK(colsWidth, widthOrReportedFault(cx.queries.terms().here(), "building a fused core", cols));
  const unsigned wr = *rowsWidth;
  const unsigned wc = *colsWidth;
  marble::declaration::FusedCore::FromSelection input{.rowExtents = rows,
                                                      .columnExtents = cols,
                                                      .rowWidth = wr,
                                                      .columnWidth = wc,
                                                      .inputBits = colCore,
                                                      .core = **std::move(dense)};
  if (lambdas.size() > 1) {
    input.rowOrder = compression(rowCodes, wr);
    input.columnOrder = compression(colCodes, wc);
  }
  select::SearchOutcome::Attempt attempt(cx.searchOutcome, cx.queries.context(), "fused frame");
  const auto rotations = [&](const std::vector<Basis> &bases, const Layout &layout,
                             std::vector<std::vector<TwoLevel>> &into) -> mlir::FailureOr<bool> {
    for (std::size_t c = 0; c < bases.size(); ++c) {
      std::vector<Vector> g;
      for (const std::vector<Rational> &e : bases[c].g) {
        g.emplace_back();
        for (const Rational &q : e) {
          g.back().push_back(x.number(q));
        }
      }
      ScaledReduction reduction = basisOf(x, g, layout.width[c], cache);
      MARBLE_CHECK_OK(checkReduction(cx.queries.terms().here(), reduction));
      if (!reduction) {
        attempt.notFinished(std::get<select::UnfinishedReason>(reduction.error()));
        return false;
      }
      into.push_back(*std::move(reduction));
    }
    return true;
  };
  MARBLE_CHECK(rightFrame, rotations(colBases, colLayout, input.columns));
  if (!*rightFrame)
    return none();
  MARBLE_CHECK(leftFrame, rotations(rowBases, rowLayout, input.rows));
  if (!*leftFrame)
    return none();
  attempt.finished();
  return declaration::selectedLeaf<marble::declaration::FusedCore>(cx, normalize::Term{.type = type}, {}, input);
}

} // namespace marble::construct
