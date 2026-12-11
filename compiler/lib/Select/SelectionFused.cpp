// The fused sum's candidates at a sum, its nested sums flattened. Its rank-one summands, [s ·] [L @] J [@ R] with L
// and R ⊗s of diagonal pieces and J a comprehension of a closed weight (the normal shape d @ J @ d′), are fused as one
// construction (OrthogonalSum.h), and the other summands are joined to it by the sum combinator. The fused sum's sides
// are per component, so a piece over several components is read one component at a time: its weight is multiplied
// out over its sums' summands and each product split by the Kronecker split (normalization keeps a one-sided weight
// whole, since max|u₁ + u₂| ≤ max|u₁| + max|u₂|). One written summand thus becomes several rank-one summands, whose
// sum's σ₁ does not depend on how it is cut. A summand of another shape, or a sum fuse() leaves, keeps only the
// combinators' candidates.

#include "Selection.h"
#include "marble/Support/Check.h"
#include "marble/math/CheckForCompilationStop.h"

#include <algorithm>

#include "Construct/FusedSum.h"
#include "Normalize/Declarations/Matching.h"
#include "Saturate/Coefficients.h"
#include "Saturate/Summands.h"
#include "marble/math/Canonical.h"
#include "llvm/ADT/Hashing.h"

namespace marble::select {
namespace {

using normalize::Kind;
using normalize::TermId;

// The comprehension's factors that are sums (normalize::sumFactors: of two summands or more), which a side's pieces
// multiply out.
mlir::FailureOr<std::size_t> sumsOf(normalize::Queries &queries, const normalize::Term &comp,
                                    const normalize::Env &env) {
  MARBLE_CHECK(factors, queries.factors(comp, env, comp.formula));
  std::size_t count = 0;
  for (const auto factor : *factors) {
    MARBLE_CHECK(summands, queries.additiveSummands(factor));
    count += summands->size() >= 2;
  }
  return count;
}

llvm::hash_code sideHash(llvm::ArrayRef<std::optional<TermId>> side) {
  const auto ids = llvm::map_range(
      side, [](const auto &piece) { return piece ? llvm::hash_combine(true, piece->value) : llvm::hash_value(false); });
  return llvm::hash_combine_range(ids.begin(), ids.end());
}

llvm::hash_code fusedInputHash(MatrixType type, llvm::ArrayRef<construct::RankOneSummand> summands) {
  auto hash = llvm::hash_combine(type.getAsOpaquePointer(), summands.size());
  for (const auto &summand : summands) {
    const auto scales = llvm::map_range(summand.scale, [](math::ExprId id) { return id.value(); });
    hash = llvm::hash_combine(hash, llvm::hash_combine_range(scales.begin(), scales.end()), sideHash(summand.rows),
                              sideHash(summand.cols));
  }
  return hash;
}

} // namespace

mlir::FailureOr<Selector::SideReading> Selector::sideTerms(std::optional<TermId> side, std::size_t components,
                                                           const normalize::Env &env, std::optional<std::size_t> at,
                                                           bool needSumCounts) {
  const normalize::Terms &terms = *seeded_.terms;
  if (!side) {
    return SideReading{.pieces = std::vector<Pieces>{Pieces(components)}};
  }
  const normalize::Term &t = terms.at(*side);
  const std::vector<TermId> operands = t.kind == Kind::kron
                                           ? std::vector<TermId>(t.operands.begin(), t.operands.end())
                                           : std::vector<TermId>{*side}; // a copy: the arena grows below
  SideReading reading;
  std::vector<Pieces> out{Pieces{}};
  std::size_t componentsWithSums = 0;
  bool coupledSummands = false;
  for (const TermId o : operands) {
    if (terms.at(o).kind != Kind::comp) {
      return reading;
    }
    const std::size_t k = terms.at(o).type.getRows().getSizes().size();
    const std::size_t first = reading.sums;
    std::size_t own = 0;
    if (at || needSumCounts) {
      MARBLE_CHECK(sumCount, sumsOf(*seeded_.queries, normalize::Term(terms.at(o)), env));
      own = *sumCount;
      reading.sums += own;
      if (own != 0) {
        ++componentsWithSums;
        coupledSummands |= k != 1 || own != 1;
      }
    }
    // Each ordinal designates a sum in the entire side. An independent tensor
    // piece outside that split keeps its weight in factored form.
    const auto splitAt = at && *at >= first && *at - first < own ? std::optional(*at - first) : std::nullopt;
    std::vector<Pieces> alternatives;
    if (k == 1 && !splitAt) {
      alternatives.push_back(Pieces{o});
    } else {
      const auto localAt = at ? std::optional(splitAt.value_or(own)) : std::nullopt;
      MARBLE_CHECK(split, spread(o, k, env, localAt));
      if (!split->has_value()) {
        return reading;
      }
      alternatives = **std::move(split);
    }
    if (alternatives.size() == 1) {
      for (auto &pieces : out) {
        llvm::append_range(pieces, alternatives.front());
      }
      continue;
    }
    std::vector<Pieces> next;
    for (const Pieces &before : out) {
      for (const Pieces &a : alternatives) {
        Pieces joined = before;
        joined.insert(joined.end(), a.begin(), a.end());
        next.push_back(std::move(joined));
      }
    }
    if (!match_.permitsNodes(math::SaturatingCount(next.size()), "fused expansion")) {
      return reading; // more terms than one value's nodes: not read
    }
    out = std::move(next);
  }
  if (!out.empty() && out.front().size() == components) {
    reading.pieces = std::move(out);
    reading.sumsOnSeparateComponents = componentsWithSums > 1 && !coupledSummands;
  }
  return reading;
}

mlir::FailureOr<std::optional<std::vector<Selector::Pieces>>>
Selector::spread(TermId diagonal, std::size_t k, const normalize::Env &env, std::optional<std::size_t> at) {
  // a side's pieces once, whatever the products that read it (its terms are the arena's; under families its reading
  // may differ, so only where there are none)
  const auto key = std::pair(diagonal.value, at);
  if (const auto known = spreads_.find(key); env.empty() && known != spreads_.end()) {
    return known->second;
  }
  MARBLE_CHECK(made, spreadOnce(diagonal, k, env, at));
  if (env.empty()) {
    spreads_.emplace(key, *made);
  }
  return made;
}

mlir::FailureOr<std::optional<std::vector<Selector::Pieces>>>
Selector::spreadOnce(TermId diagonal, std::size_t k, const normalize::Env &env, std::optional<std::size_t> at) {
  using Out = std::optional<std::vector<Pieces>>;
  normalize::Queries &queries = *seeded_.queries;
  normalize::Build &build = *seeded_.build;
  const normalize::Term comp = seeded_.terms->at(diagonal); // a copy: the arena grows below
  std::optional<std::vector<math::ExprId>> factors = queries.factors(comp, env, comp.formula);
  if (!factors) {
    return mlir::failure();
  }
  // the weight multiplied out over its sums' summands, or over the sum `at`'s alone, the others kept whole in each
  // piece, as the scale split takes a product's sums one at a time
  std::vector<std::vector<math::ExprId>> products{{}};
  std::size_t sum = 0; // the sums met
  for (const math::ExprId f : *factors) {
    std::optional<std::vector<math::ExprId>> summands = queries.additiveSummands(f);
    if (!summands) {
      return mlir::failure();
    }
    if (at && summands->size() >= 2 && sum++ != *at) {
      summands = std::vector{f};
    }
    std::vector<std::vector<math::ExprId>> next;
    for (const std::vector<math::ExprId> &p : products) {
      for (const math::ExprId s : *summands) {
        next.push_back(p);
        next.back().push_back(s);
      }
    }
    if (!match_.permitsNodes(math::SaturatingCount(next.size()), "fused expansion")) {
      return Out();
    }
    products = std::move(next);
  }
  std::vector<Pieces> out;
  for (const std::vector<math::ExprId> &p : products) {
    std::optional<math::ExprId> body = build.product(p);
    if (!body) {
      return mlir::failure();
    }
    MARBLE_CHECK(term, build.comp(comp.type, comp.row, comp.col, *body));
    if (k == 1) {
      out.push_back(Pieces{term}); // one component: the product is its piece
      continue;
    }
    MARBLE_CHECK(split, normalize::declaration::kroneckerFactors(build, *term, env));
    if (!split->has_value()) {
      return Out();
    }
    const normalize::Term &kron = seeded_.terms->at(**split);
    if (kron.kind != Kind::kron || kron.operands.size() != k) {
      return Out(); // a term that couples components, or a permutation around the pieces
    }
    Pieces pieces;
    for (const TermId piece : kron.operands) {
      if (seeded_.terms->at(piece).kind != Kind::comp) {
        return Out();
      }
      pieces.emplace_back(piece);
    }
    out.push_back(std::move(pieces));
  }
  return Out(std::move(out));
}

mlir::FailureOr<Selector::RankOneReading> Selector::rankOne(TermId summand, const normalize::Env &env,
                                                            std::optional<std::size_t> spreadAt, bool needSumCounts) {
  const normalize::Terms &terms = *seeded_.terms;
  std::vector<math::ExprId> scale;
  TermId at = summand;
  while (terms.at(at).kind == Kind::scale) {
    scale.push_back(terms.at(at).formula);
    at = terms.at(at).operands[0];
  }
  // The pattern has one constant entry comprehension with at most one factor on each side.
  // Traverse only as much of a shared product as this pattern can match.
  constexpr std::size_t kRankOneFactors = 3;
  llvm::SmallVector<TermId, kRankOneFactors> product;
  llvm::SmallVector<TermId> pending{at};
  while (!pending.empty()) {
    const TermId factor = pending.pop_back_val();
    const auto &part = terms.at(factor);
    if (part.kind == Kind::matmul) {
      llvm::append_range(pending, llvm::reverse(part.operands));
    } else {
      if (product.size() == kRankOneFactors) {
        return RankOneReading{};
      }
      product.push_back(factor);
    }
  }
  std::optional<std::size_t> j; // J's place: a comprehension of a closed weight
  for (std::size_t i = 0; i < product.size() && !j; ++i) {
    const normalize::Term &t = terms.at(product[i]);
    if (t.kind != Kind::comp) {
      continue;
    }
    std::optional<std::vector<math::Axis>> reads = seeded_.queries->reads(t, env, t.formula);
    if (!reads) {
      return mlir::failure();
    }
    if (reads->empty()) {
      j = i;
    }
  }
  if (!j || *j > 1 || product.size() - *j > 2) {
    return RankOneReading{};
  }
  const normalize::Term ones = terms.at(product[*j]); // a copy: the arena grows below
  scale.push_back(ones.formula);
  std::optional<std::vector<math::PolyId>> rows = seeded_.queries->extents(ones.type.getRows());
  std::optional<std::vector<math::PolyId>> cols = seeded_.queries->extents(ones.type.getCols());
  if (!rows || !cols) {
    return mlir::failure();
  }
  const std::optional<TermId> left = *j == 1 ? std::optional(product[0]) : std::nullopt;
  const std::optional<TermId> right = *j + 1 < product.size() ? std::optional(product[*j + 1]) : std::nullopt;
  MARBLE_CHECK(l, sideTerms(left, rows->size(), env, spreadAt, needSumCounts));
  MARBLE_CHECK(r, sideTerms(right, cols->size(), env, spreadAt, needSumCounts));
  RankOneReading out{.sums = std::max(l->sums, r->sums),
                     .sumsOnSeparateComponents = (l->sumsOnSeparateComponents || l->sums == 0) &&
                                                 (r->sumsOnSeparateComponents || r->sums == 0) &&
                                                 (l->sumsOnSeparateComponents || r->sumsOnSeparateComponents)};
  if (!l->pieces || !r->pieces) {
    return out;
  }
  // each side within the budget's nodes, and their pairs too, so |l|·|r| stays bounded
  if (!match_.permitsNodes(math::SaturatingCount(l->pieces->size()) * std::max<std::size_t>(r->pieces->size(), 1),
                           "fused pairs")) {
    return out; // more rank-one summands than one value's nodes: not read
  }
  for (const Pieces &u : *l->pieces) {
    for (const Pieces &v : *r->pieces) {
      out.summands.push_back(construct::RankOneSummand{.scale = scale, .rows = u, .cols = v});
    }
  }
  return out;
}

mlir::LogicalResult Selector::fuseInto(saturate::ClassId c, TermId term, MatrixType type,
                                       const std::vector<construct::RankOneSummand> &summands,
                                       llvm::ArrayRef<saturate::Summand> rest, Frontier &out, bool *hasPrice) {
  const auto &env = seeded_.graph->env(c);
  std::vector<construct::Leaf> uncached;
  llvm::ArrayRef<construct::Leaf> fused;
  if (env.empty()) {
    auto &sameHash = pricedFusedInputs_[fusedInputHash(type, summands)];
    const auto found =
        llvm::find_if(sameHash, [&](const auto &saved) { return saved.type == type && saved.summands == summands; });
    if (found != sameHash.end()) {
      fused = found->leaves;
    } else {
      MARBLE_CHECK(priced, construct::fuse(match_, type, summands, env, &fusedData_));
      if (!priced->empty()) {
        fused =
            sameHash.emplace_back(PricedFusedInput{.type = type, .summands = summands, .leaves = *std::move(priced)})
                .leaves;
      }
    }
  } else {
    MARBLE_CHECK(priced, construct::fuse(match_, type, summands, env, nullptr));
    uncached = *std::move(priced);
    fused = uncached;
  }
  if (hasPrice) {
    *hasPrice = !fused.empty();
  }
  std::vector<RealizationRef> middles;
  middles.reserve(fused.size());
  for (const auto &offer : fused) {
    // The fixed extents, scales and vectors determine every count in a fused circuit.
    middles.push_back(leaf(combine_, c, term, type, offer, LeafCosts::fixed));
  }
  MARBLE_CHECK(others, othersOf(c, type, rest, middles, &out));
  return withOthers(c, type, middles, *others, out);
}

mlir::FailureOr<std::shared_ptr<const Selector::RankOneAlternatives>>
Selector::rankOneAlternatives(saturate::ClassId c, const normalize::Env &env) {
  if (const auto found = rankOneAlternatives_.find(c.value); env.empty() && found != rankOneAlternatives_.end()) {
    return found->second;
  }
  const auto &graph = *seeded_.graph;
  auto readings = std::make_shared<RankOneAlternatives>();
  for (const saturate::NodeId n : graph.nodes(c)) {
    MARBLE_CHECK(view, rankOne(graph.node(n).term, env));
    if (!view->summands.empty()) {
      readings->push_back(std::move(view->summands));
    }
  }

  if (readings->size() > 1) {
    auto &build = *seeded_.build;
    auto &queries = *seeded_.queries;
    struct SideWithoutScale {
      TermId piece;
      llvm::SmallVector<math::ExprId> factors;
    };
    llvm::DenseMap<std::uint32_t, SideWithoutScale> sides;
    const auto removeClosedFactors = [&](Pieces &pieces, std::vector<math::ExprId> &scale) -> mlir::LogicalResult {
      for (auto &piece : pieces) {
        if (!piece) {
          continue;
        }
        auto found = sides.find(piece->value);
        if (found == sides.end()) {
          const auto comp = seeded_.terms->at(*piece);
          MARBLE_CHECK(factors, queries.factors(comp, env, comp.formula));
          llvm::SmallVector<math::ExprId> closed;
          llvm::SmallVector<math::ExprId> kept;
          for (const auto factor : *factors) {
            MARBLE_CHECK(reads, queries.reads(comp, env, factor));
            (reads->empty() ? closed : kept).push_back(factor);
          }
          MARBLE_CHECK(body, build.product(kept));
          MARBLE_CHECK(core, build.comp(comp.type, comp.row, comp.col, *body));
          found = sides.try_emplace(piece->value, SideWithoutScale{.piece = *core, .factors = std::move(closed)}).first;
        }
        llvm::append_range(scale, found->second.factors);
        piece = found->second.piece;
      }
      return mlir::success();
    };

    using SummandKey = std::tuple<math::PolyId, Pieces, Pieces>;
    llvm::SmallVector<llvm::SmallVector<SummandKey>> keys;
    llvm::DenseMap<llvm::hash_code, llvm::SmallVector<std::size_t, 1>> sameHash;
    std::size_t kept = 0;
    for (auto &reading : *readings) {
      llvm::SmallVector<SummandKey> key;
      auto hash = llvm::hash_value(reading.size());
      for (auto &[scale, rows, cols] : reading) {
        MARBLE_CHECK_OK(removeClosedFactors(rows, scale));
        MARBLE_CHECK_OK(removeClosedFactors(cols, scale));
        MARBLE_CHECK(product, build.product(scale));
        MARBLE_CHECK(canonical, queries.answered(math::canonical(queries.context(), queries.formulas(), *product)));
        hash = llvm::hash_combine(hash, canonical->value(), sideHash(rows), sideHash(cols));
        MARBLE_CHECK(coefficient, queries.answered(math::formula_of(queries.context(), queries.formulas(), *canonical,
                                                                    queries.context().budget())));
        scale = {*coefficient};
        key.emplace_back(*canonical, rows, cols);
      }
      auto &indices = sameHash[hash];
      if (llvm::none_of(indices, [&](std::size_t i) { return keys[i] == key; })) {
        indices.push_back(keys.size());
        keys.push_back(std::move(key));
        if (&reading != &(*readings)[kept]) {
          (*readings)[kept] = std::move(reading);
        }
        ++kept;
      }
    }
    readings->resize(kept);
  }
  if (env.empty() && !seeded_.queries->context().meter_refusal()) {
    rankOneAlternatives_.try_emplace(c.value, readings);
  }
  return std::shared_ptr<const RankOneAlternatives>(std::move(readings));
}

mlir::LogicalResult Selector::fuseAlternatives(saturate::ClassId c, TermId term, MatrixType type,
                                               llvm::ArrayRef<saturate::Summand> classes, Frontier &out) {
  struct Choice {
    std::shared_ptr<const RankOneAlternatives> readings;
    std::optional<math::ExprId> copies;
    std::size_t index = 0;
  };
  llvm::SmallVector<Choice> choices;
  llvm::SmallVector<saturate::Summand> rest;
  const auto &env = seeded_.graph->env(c);
  for (const auto &summand : classes) {
    MARBLE_CHECK(readings, rankOneAlternatives(summand.k, env));
    if ((*readings)->empty()) {
      rest.push_back(summand);
      continue;
    }
    std::optional<math::ExprId> copies;
    if (summand.copies != 1) {
      MARBLE_CHECK(scale, saturate::rationalFormula(*seeded_.build, summand.copies));
      copies = *scale;
    }
    choices.push_back({.readings = std::move(*readings), .copies = copies});
  }
  const bool hasAlternatives = llvm::any_of(choices, [](const Choice &choice) { return choice.readings->size() > 1; });
  for (;;) {
    math::SaturatingCount count(0);
    for (const auto &choice : choices) {
      count = count + (*choice.readings)[choice.index].size();
    }
    if (hasAlternatives && !seeded_.queries->context().spend_ops(count + choices.size(), "fused expansion")) {
      return mlir::success();
    }
    if (count.exceeds(1) && match_.permitsNodes(count, "fused expansion")) {
      std::vector<construct::RankOneSummand> summands;
      for (const auto &choice : choices) {
        for (const auto &summand : (*choice.readings)[choice.index]) {
          if (!math::check_for_compilation_stop(seeded_.queries->context())) {
            return mlir::success();
          }
          summands.push_back(summand);
          if (choice.copies) {
            summands.back().scale.push_back(*choice.copies);
          }
        }
      }
      MARBLE_CHECK_OK(fuseInto(c, term, type, summands, rest, out));
    }
    // Visit complete inputs in written order. Dominance is decided after pricing: a summand's costs in isolation
    // cannot decide how its vectors interact with the other summands in the fused construction.
    bool advanced = false;
    for (auto &choice : llvm::reverse(choices)) {
      if (++choice.index < choice.readings->size()) {
        advanced = true;
        break;
      }
      choice.index = 0;
    }
    if (!advanced) {
      return mlir::success();
    }
  }
}

mlir::LogicalResult Selector::fused(saturate::ClassId c, const saturate::ENode &e, Frontier &out) {
  const saturate::EGraph &graph = *seeded_.graph;
  const MatrixType type = seeded_.terms->at(e.term).type;
  // fuse requires fixed component extents. Leave the class unread where no reading could produce a leaf.
  const auto shape = fixedFusedShapes_.find(type);
  const bool fixed = shape != fixedFusedShapes_.end() ? shape->second : seeded_.queries->parameterFree(type);
  if (shape == fixedFusedShapes_.end() && !seeded_.queries->context().meter_refusal()) {
    fixedFusedShapes_.try_emplace(type, fixed);
  }
  if (!fixed) {
    return mlir::success();
  }
  if (e.kind != Kind::add) {
    return fusedProduct(c, e, out);
  }
  const std::optional<std::vector<saturate::Summand>> open = summandClasses(c, e);
  if (!open) {
    return mlir::success(); // a cycle: the sum is not fused
  }
  // read both through the sums among them and as this node has them, where that is another reading: one rank-one
  // summand split into several has the same σ₁ but other costs (u·(1 + 3·(a + b)) as two summands or as three)
  const std::optional<saturate::Flattened> whole = saturate::flattenSum(
      graph, c, e, [](saturate::ClassId) -> std::optional<saturate::ReadAs> { return saturate::ReadAs::whole; });
  MARBLE_CHECK_OK(fuseAlternatives(c, e.term, type, *open, out));
  if (whole && whole->summands.size() != open->size()) {
    MARBLE_CHECK_OK(fuseAlternatives(c, e.term, type, whole->summands, out));
  }

  // The first sum of an operand can leave a residual even if another sum of the same
  // operand can fuse in full. Try an existing decomposition whose pieces can all fuse.
  const auto &env = graph.env(c);
  llvm::DenseMap<std::uint32_t, bool> rankOneAvailable;
  const auto canFuse = [&](saturate::ClassId cls) -> mlir::FailureOr<bool> {
    const auto owner = graph.find(cls);
    if (const auto known = rankOneAvailable.find(owner.value); known != rankOneAvailable.end()) {
      return known->second;
    }
    MARBLE_CHECK(readings, rankOneAlternatives(owner, env));
    const bool available = !(*readings)->empty();
    rankOneAvailable.try_emplace(owner.value, available);
    return available;
  };
  const auto allCanFuse = [&](const auto &classes) -> mlir::FailureOr<bool> {
    for (const auto cls : classes) {
      MARBLE_CHECK(available, canFuse(cls));
      if (!*available) {
        return false;
      }
    }
    return true;
  };
  const auto summandClass = [](const saturate::Summand &summand) { return summand.k; };
  MARBLE_CHECK(openFusesInFull, allCanFuse(llvm::map_range(*open, summandClass)));
  if (*openFusesInFull) {
    return mlir::success();
  }
  bool failed = false;
  const auto mayOpen = [&](const saturate::ENode &sum) -> std::optional<bool> {
    const auto accepted = allCanFuse(sum.children);
    if (mlir::failed(accepted)) {
      failed = true;
      return std::nullopt;
    }
    return accepted;
  };
  const auto decomposition = saturate::flattenSum(
      graph, c, e, [](saturate::ClassId) -> std::optional<saturate::ReadAs> { return saturate::ReadAs::open; },
      mayOpen);
  if (failed) {
    return mlir::failure();
  }
  if (!decomposition || decomposition->cyclic) {
    return mlir::success();
  }
  if (whole && llvm::equal(decomposition->summands, whole->summands,
                           [](const auto &a, const auto &b) { return a.k == b.k && a.copies == b.copies; })) {
    return mlir::success();
  }
  MARBLE_CHECK(fusesInFull, allCanFuse(llvm::map_range(decomposition->summands, summandClass)));
  return *fusesInFull ? fuseAlternatives(c, e.term, type, decomposition->summands, out) : mlir::success();
}

mlir::LogicalResult Selector::fusedProduct(saturate::ClassId c, const saturate::ENode &e, Frontier &out) {
  const MatrixType type = seeded_.terms->at(e.term).type;
  // A product, rank one, is one summand that its sides' sums make several. It is read as a sum node reads it (a side
  // of one component whole, one of several multiplied out over every sum, the scale split's pieces of one sum at a
  // time each read so), and with each side multiplied out over one of its sums, the others kept whole in each piece,
  // whatever its components (a piece of several is read one component at a time). The scale split leaves a product
  // of sums that multiply out multiplicatively whole, w[a]·(1 + 3·u)·(1 + [a < 2]); its pieces are these readings.
  // Each side's pieces are made once (spread), not again for each reading or each product that reads it.
  const normalize::Env &env = seeded_.graph->env(c);
  std::size_t sums = 0;
  for (std::optional<std::size_t> at = std::nullopt; !at || *at < sums; at = at ? *at + 1 : 0) {
    MARBLE_CHECK(reading, rankOne(e.term, env, at, true));
    if (!at && reading->sumsOnSeparateComponents && reading->summands.size() == 1) {
      bool priced = false;
      MARBLE_CHECK_OK(fuseInto(c, e.term, type, reading->summands, {}, out, &priced));
      if (priced) {
        return mlir::success();
      }
    }
    sums = reading->sums;
    if (reading->summands.size() >= 2) {
      MARBLE_CHECK_OK(fuseInto(c, e.term, type, reading->summands, {}, out));
    }
  }
  return mlir::success();
}

} // namespace marble::select
