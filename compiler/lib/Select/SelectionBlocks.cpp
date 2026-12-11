// The weighted-blocks candidates at a sum. Its summands are [c ·] e_k·E(r_k, s_k) ⊗ X_k (or with the selector as the
// last factor), E a selector of one block of a block matrix and e_k its entry there. They are joined by the Schur
// test's weights at α = A ≈ ‖M‖₂, M the matrix of the blocks' α, instead of the LCU's Σ α_k. Summands of another form
// are summed beside it by the sum combinator.

#include "BlockCircuit.h"
#include "Selection.h"
#include "SumReading.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

#include "Saturate/Coefficients.h"
#include "Schur.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/math/Formula.h"

namespace marble::select {

using math::Rational;
using math::XId;

mlir::LogicalResult Selector::blocks(saturate::ClassId c, const saturate::ENode &e, Frontier &out) {
  const saturate::EGraph &graph = *seeded_.graph;
  if (!graph.env(c).empty()) {
    return mlir::success();
  }
  const MatrixType type = seeded_.terms->at(e.term).type;
  math::ExactExprs &x = combine_.exact;
  const math::Formulas &formulas = combine_.queries.formulas();
  std::vector<BlockTerm> found;
  std::vector<saturate::Summand> rest;
  const std::optional<bool> decomposed = blockTerms(c, e, found, rest);
  if (!decomposed) {
    return mlir::failure();
  }
  if (!*decomposed || found.size() < 2) {
    return mlir::success();
  }
  const MatrixType selector = found.front().selector;
  const bool low = found.front().low;
  for (std::size_t i = 0; i < found.size(); ++i) {
    if (found[i].selector != selector || found[i].low != low) {
      return mlir::success();
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (found[i].row == found[j].row && found[i].col == found[j].col) {
        return mlir::success(); // a pair repeated: not read
      }
    }
    if (std::ranges::any_of(found[i].operands, [&](saturate::ClassId k) { return frontier(k).empty(); })) {
      return mlir::success();
    }
  }

  // the consts and tables, no parameter: α that evaluates there reads no size
  const math::Names &fixed = match_.fixed;
  // the other summands' sum, once for both policies and both forms, where a form is made: bounded by the class's
  // candidates for a whole a bound reads (othersOf, boundable), unbounded for another
  std::array<std::optional<std::optional<std::vector<RealizationRef>>>, 2> others;
  const auto withRest = [&](const RealizationRef &whole) -> mlir::LogicalResult {
    MARBLE_CHECK(readable, boundable({whole}));
    std::optional<std::optional<std::vector<RealizationRef>>> &sum = others[*readable ? 1 : 0];
    if (!sum) {
      MARBLE_CHECK(made, othersOf(c, type, rest, {whole}, *readable ? &out : nullptr));
      sum = *std::move(made);
    }
    return withOthers(c, type, {whole}, *sum, out);
  };
  // Count only up to more choices than the policies can visit, using division to avoid overflow.
  constexpr std::array kPolicies{0, 1};
  std::size_t combinations = 1;
  for (const BlockTerm &term : found)
    for (const saturate::ClassId child : term.operands) {
      const std::size_t count = frontier(child).size();
      if (count > 0 && combinations <= kPolicies.size())
        combinations = count > kPolicies.size() / combinations ? kPolicies.size() + 1 : combinations * count;
    }
  std::vector<std::vector<std::vector<RealizationRef>>> tried; // each policy's members, term by term
  for (const int policy : kPolicies) {
    std::vector<std::vector<RealizationRef>> members;
    for (const BlockTerm &t : found) {
      std::vector<RealizationRef> factors;
      for (const saturate::ClassId k : t.operands) {
        mlir::FailureOr<RealizationRef> member = blockMember(frontier(k), policy);
        if (mlir::failed(member) || *member == nullptr) {
          return mlir::failed(member) ? mlir::failure() : mlir::success();
        }
        factors.push_back(*member);
      }
      members.push_back(std::move(factors));
    }
    if (std::ranges::contains(tried, members)) {
      continue; // the other policy chose the same members: the same blocks
    }
    tried.push_back(members);
    std::vector<RealizationRef> parts;
    for (std::size_t term = 0; term < found.size(); ++term) {
      const BlockTerm &t = found[term];
      const std::vector<RealizationRef> &factors = members[term];
      mlir::MLIRContext *ctx = type.getContext();
      RealizationRef part = factors.front();
      if (factors.size() > 1) {
        ShapeType rows = factors.front()->type.getRows();
        ShapeType cols = factors.front()->type.getCols();
        for (std::size_t i = 1; i < factors.size(); ++i) {
          rows = concat(rows, factors[i]->type.getRows());
          cols = concat(cols, factors[i]->type.getCols());
        }
        MARBLE_CHECK(made, kron(combine_, c, MatrixType::get(ctx, rows, cols), factors));
        part = *made;
      }
      for (const math::ExprId f : t.scales) {
        if (math::reads_free(formulas, f) || math::free_bound(formulas, f) != 0) {
          return mlir::success();
        }
        MARBLE_CHECK(scaled, scale(combine_, c, part->type, f, part));
        part = *scaled;
      }
      if (t.entry != Rational(1)) { // the selector's entry there, a scale of its own
        MARBLE_CHECK(f, saturate::rationalFormula(*seeded_.build, t.entry));
        MARBLE_CHECK(scaled, scale(combine_, c, part->type, *f, part));
        part = *scaled;
      }
      const auto whole = [&](ShapeType level, ShapeType own) { return low ? concat(own, level) : concat(level, own); };
      if (whole(selector.getRows(), part->type.getRows()) != type.getRows() ||
          whole(selector.getCols(), part->type.getCols()) != type.getCols()) {
        return mlir::success();
      }
      parts.push_back(std::move(part));
    }

    // the blocks' α: numbers, with the consts' values and no parameter (the consts are the targets' common ones)
    std::vector<XId> alphas;
    for (const RealizationRef &p : parts) {
      const std::expected<XId, math::Error> value = x.at(alphaOf(x, *p), fixed);
      if (!value.has_value()) {
        if (value.error().code != math::ErrorCode::misuse)
          outcome_.include(NotFinished::fromRefusal("block weights", value.error()));
        return mlir::success(); // a parameter in α: no weights
      }
      alphas.push_back(*value);
    }
    std::vector<unsigned> rows;
    std::vector<unsigned> cols;
    for (const BlockTerm &t : found) {
      rows.push_back(t.row);
      cols.push_back(t.col);
    }
    const std::optional<std::optional<std::vector<math::Integer>>> extents = fixedExtents(selector.getRows());
    if (!extents) {
      return mlir::failure();
    }
    // blockEntries read the selector's one extent as a number of levels (read again unchecked)
    const std::optional<std::uint64_t> extent =
        extents->has_value() && (*extents)->size() == 1
            ? (**extents)[0].as_natural_at_most(std::numeric_limits<unsigned>::max())
            : std::nullopt;
    if (!extents->has_value() || (*extents)->size() != 1 || (**extents)[0].sign() <= 0 ||
        !outcome_.permits(extent.has_value(), "block levels", UnfinishedReason::numberLimit)) {
      return mlir::success();
    }
    const auto levels = static_cast<unsigned>(*extent);
    MARBLE_CHECK(weighted, weigh(levels, rows, cols, alphas));
    if (!weighted->has_value()) {
      return mlir::success();
    }
    // both preparations' 2^(w(L) + w(K + 2)) angles, charged before they are made
    const unsigned bits = math::register_width(math::Integer(levels)) +
                          math::register_width(math::Integer(static_cast<std::int64_t>(found.size()) + 2));
    if (!outcome_.permits(bits < std::numeric_limits<std::uint64_t>::digits - 1, "block preparation",
                          UnfinishedReason::numberLimit) ||
        !match_.queries.context().spend_products(math::SaturatingCount(std::uint64_t{2} << bits), 1, 1,
                                                 "the blocks' preparations")) {
      return mlir::success();
    }
    // The header's summands are the terms: each its scale (its scales, then the selector's entry where it is not 1),
    // its block's row and column and its factors' members. A term's part made above is its summand's matrix.
    SumReading weighing{.selector = *this, .cls = c, .type = type, .terms = found, .policy = policy};
    std::vector<std::vector<construct::declaration::ClassValue>> summands;
    for (std::size_t term = 0; term < found.size(); ++term) {
      using construct::declaration::ClassValue;
      const BlockTerm &t = found[term];
      std::vector<construct::ChildCircuit> factors;
      for (const RealizationRef &member : members[term])
        factors.emplace_back(construct::SelectedChild{.member = member, .cost = math::Integer(0)});
      std::vector<math::ExprId> scales = t.scales;
      if (t.entry != Rational(1)) {
        MARBLE_CHECK(f, saturate::rationalFormula(*seeded_.build, t.entry));
        scales.push_back(*f);
      }
      weighing.made.emplace_back(
          factors.size() == 1 && scales.empty()
              ? factors.front()
              : construct::ChildCircuit(construct::SelectedChild{
                    .member = nullptr, .cost = math::Integer(0), .factors = factors, .scales = scales}),
          parts[term]);
      const ClassValue scale{.kind = ClassValue::Kind::formula, .factors = scales};
      const ClassValue row{.kind = ClassValue::Kind::index, .index = t.row};
      const ClassValue column{.kind = ClassValue::Kind::index, .index = t.col};
      const ClassValue run{.kind = ClassValue::Kind::matrices, .matrices = factors};
      summands.push_back(low ? std::vector<ClassValue>{scale, run, row, column}
                             : std::vector<ClassValue>{scale, row, column, run});
    }
    mlir::FailureOr<RealizationRef> whole = weightedBlocks(weighing, summands, low);
    if (mlir::failed(whole)) {
      return mlir::failure();
    }
    if (*whole == nullptr) {
      return mlir::success(); // the header declined
    }
    if (mlir::failed(withRest(*whole))) {
      return mlir::failure();
    }
    SumReading reading{.selector = *this, .cls = c, .type = type, .terms = found, .policy = policy};
    mlir::FailureOr<RealizationRef> shared = sharedPieces(reading);
    if (mlir::failed(shared) || (*shared != nullptr && mlir::failed(withRest(*shared)))) {
      return mlir::failure();
    }
  }
  if (combinations > tried.size())
    outcome_.include({.attempt = "block members", .reason = UnfinishedReason::memberRestriction});
  return mlir::success();
}

} // namespace marble::select
