// The zero-summand candidate at a product (SelectionAssembly.cpp finds the pattern). The groups of entries that meet
// are read off the translation maps' forms (Assembly.h), symbolically in the elements, so no size is enumerated; Z and
// A come from ZeroSummand.h, the middle is I ⊗ dense(k + Z), and the outer factors' frontiers are multiplied with it.

#include "marble/Support/Check.h"
#include <algorithm>
#include <array>
#include <map>

#include "Assembly.h"
#include "Selection.h"

#include "Construct/AssemblyNode.h"
#include "Construct/Dense.h"
#include "Construct/Phases.h"
#include "Construct/Registers.h"
#include "marble/math/ExactEval.h"
#include "marble/math/ZeroSummand.h"

namespace marble::select {
namespace {

using math::Integer;
using math::Rational;
using Tuple = std::vector<Integer>;

// A phase's block B = e·k + z.
construct::RMatrix phaseBlock(const Rational &e, const construct::RMatrix &k, const construct::RMatrix &z) {
  construct::RMatrix out = k;
  for (std::size_t i = 0; i < out.size(); ++i) {
    for (std::size_t j = 0; j < out[i].size(); ++j) {
      out[i][j] = e * out[i][j] + z[i][j];
    }
  }
  return out;
}

// The shape's values, in stored order; failure after the fault is reported at `where` (the caller checks the shape's
// width first).
mlir::FailureOr<std::vector<Tuple>> tuples(mlir::Location where, const std::vector<Integer> &extents) {
  MARBLE_CHECK(stored, construct::storedValuesOrReportedFault(where, "reading an assembly's corners", extents));
  std::vector<Tuple> out;
  out.reserve(stored->size());
  for (const construct::Stored &s : *stored) {
    out.push_back(s.value);
  }
  return out;
}

} // namespace

mlir::FailureOr<std::optional<RealizationRef>> Selector::identitiesMiddle(saturate::ClassId c, saturate::NodeId mid,
                                                                          const std::vector<Integer> &extents,
                                                                          const construct::RMatrix &kz) {
  const saturate::ENode &node = seeded_.graph->node(mid);
  const normalize::Term &kron = seeded_.terms->at(node.term);
  const normalize::Term &k = seeded_.terms->at(kron.operands.back());
  mlir::FailureOr<std::optional<construct::Leaf>> leafed =
      construct::denseOf(match_, kz, extents, extents, " of k + Z");
  if (mlir::failed(leafed) || !leafed->has_value()) {
    return mlir::failed(leafed) ? mlir::FailureOr<std::optional<RealizationRef>>(mlir::failure())
                                : std::optional<RealizationRef>();
  }
  std::vector<RealizationRef> parts;
  for (std::size_t i = 0; i + 1 < node.children.size(); ++i) {
    mlir::FailureOr<RealizationRef> id = best(frontier(node.children[i]), false);
    if (mlir::failed(id) || !*id) {
      return mlir::failed(id) ? mlir::FailureOr<std::optional<RealizationRef>>(mlir::failure())
                              : std::optional<RealizationRef>();
    }
    parts.push_back(*id);
  }
  parts.push_back(leaf(combine_, node.children.back(), kron.operands.back(), k.type, **std::move(leafed)));
  MARBLE_CHECK(made, select::kron(combine_, c, kron.type, parts));
  return static_cast<std::optional<RealizationRef> &&>(made);
}

mlir::FailureOr<std::optional<RealizationRef>>
Selector::phasesMiddle(saturate::ClassId c, saturate::NodeId mid, const std::vector<Integer> &extents,
                       std::size_t elements, const construct::PhaseField &phase, const construct::RMatrix &k,
                       const math::ZeroSummand &zero) {
  const saturate::ENode &node = seeded_.graph->node(mid);
  const normalize::Term &kron = seeded_.terms->at(node.term);
  std::array<std::optional<construct::DenseCore>, 2> cores; // inside, outside: B_p = E_p·k + Z at the common A
  for (std::size_t p = 0; p < 2; ++p) {
    const construct::RMatrix b = phaseBlock(p == 0 ? phase.inside : phase.outside, k, zero.z);
    if (std::ranges::all_of(b, [](const auto &row) { return std::ranges::all_of(row, &Rational::is_zero); })) {
      continue; // a zero phase: no core
    }
    mlir::FailureOr<std::optional<construct::DenseCore>> core =
        construct::denseCoreAt(match_, b, extents, extents, zero.bound);
    MARBLE_CHECK_OK(core);
    if (!core->has_value()) {
      return std::optional<RealizationRef>();
    }
    cores[p] = **std::move(core);
  }
  if (!cores[0] && !cores[1]) {
    return std::optional<RealizationRef>(); // Φ ⊗ k = 0
  }
  mlir::FailureOr<construct::Leaf> leafed =
      construct::phasesLeaf(match_, kron.type, elements, phase, std::move(cores[0]), std::move(cores[1]), zero.bound);
  MARBLE_CHECK_OK(leafed);
  return std::optional(leaf(combine_, c, node.term, kron.type, *std::move(leafed)));
}

mlir::FailureOr<std::optional<AssemblyPattern>>
Selector::assemblyPattern(saturate::NodeId mid, const std::vector<Integer> &extents,
                          const std::vector<std::vector<TranslationMap>> &left,
                          const std::vector<std::vector<TranslationMap>> &right) {
  const saturate::ENode &node = seeded_.graph->node(mid);
  const normalize::Terms &terms = *seeded_.terms;
  const normalize::Term &kron = terms.at(node.term);
  normalize::Queries &queries = *seeded_.queries;
  AssemblyPattern out;
  for (std::size_t i = 0; i + 1 < kron.operands.size(); ++i) { // the elements' components' extents
    std::optional<std::vector<math::PolyId>> polys = queries.extents(terms.at(kron.operands[i]).type.getRows());
    if (!polys) {
      return mlir::failure();
    }
    out.cells.insert(out.cells.end(), polys->begin(), polys->end());
  }
  if (!construct::denseWidthsIfFits(match_, extents, extents, "assembly dense block")) {
    return std::optional<AssemblyPattern>(); // k + Z past what dense builds: nothing of it enumerated
  }
  MARBLE_CHECK(corners, tuples(terms.here(), extents));
  out.corners = *std::move(corners);
  // k's block: a comprehension, or the product, sum or ⊗ of parameter-free classes it was written as (such as an
  // index map extracted from a table read, @ke{2·e.3 + e.4, ·})
  std::optional<std::optional<construct::RMatrix>> block = matrixOf(node.children.back());
  if (!block) {
    return mlir::failure();
  }
  if (!block->has_value() || (*block)->size() != out.corners.size()) {
    return std::optional<AssemblyPattern>(); // k is no block of rationals
  }
  out.block = **std::move(block);
  // each corner's rows and columns as forms in the elements' components (symbolic), through the outer maps: the
  // factor beside the middle first
  for (const Tuple &corner : out.corners) {
    std::optional<FormPath> r = pathThrough(queries.formulas(), out.cells.size(), corner, left, true);
    std::optional<FormPath> s = pathThrough(queries.formulas(), out.cells.size(), corner, right, false);
    if (!r || !s) {
      return std::optional<AssemblyPattern>();
    }
    out.rows.push_back(*std::move(r));
    out.cols.push_back(*std::move(s));
  }
  return std::optional(std::move(out));
}

mlir::FailureOr<bool> Selector::assembled(saturate::ClassId c, const std::vector<saturate::ClassId> &factors,
                                          std::size_t p, saturate::NodeId mid, const std::vector<Integer> &extents,
                                          const std::optional<construct::PhaseField> &phase,
                                          const std::vector<std::vector<TranslationMap>> &left,
                                          const std::vector<std::vector<TranslationMap>> &right, Frontier &out) {
  normalize::Queries &queries = *seeded_.queries;
  const math::Context &ctx = queries.context();
  MARBLE_CHECK(pattern, assemblyPattern(mid, extents, left, right));
  if (!pattern->has_value()) {
    return false;
  }
  const AssemblyPattern &assembly = **pattern;
  const std::size_t d = assembly.cells.size();
  std::optional<std::vector<std::vector<std::pair<std::size_t, std::size_t>>>> meeting =
      cornerPairsMeetingAtOneEntry(queries, assembly);
  if (!meeting) {
    return false;
  }
  const LeastNormSummand found =
      leastNormSummandWithZeroSums(ctx, assembly, *std::move(meeting),
                                   phase ? std::vector{phase->outside, phase->inside} : std::vector{Rational(1)});
  if (found.refused)
    outcome_.include(NotFinished::fromRefusal("assembly norm", *found.refused));
  const std::optional<math::ZeroSummand> &zero = found.summand;
  if (!zero.has_value()) {
    return false; // refused or undecided: an optional candidate, so the product stays as it is
  }
  if (!phase &&
      std::ranges::all_of(zero->z, [](const auto &row) { return std::ranges::all_of(row, &Rational::is_zero); })) {
    return false; // no zero summand helps (the phases' select does at Z = 0 too: Φ is no piece of its own there)
  }
  mlir::FailureOr<std::optional<RealizationRef>> middle =
      phase ? phasesMiddle(factors[p], mid, extents, d, *phase, assembly.block, *zero)
            : identitiesMiddle(factors[p], mid, extents, phaseBlock(Rational(1), assembly.block, zero->z));
  MARBLE_CHECK_OK(middle);
  if (!middle->has_value()) {
    return false;
  }
  return assembledByHeader(c, factors, p, **middle, out);
}

mlir::FailureOr<bool> Selector::assembledByHeader(saturate::ClassId c, const std::vector<saturate::ClassId> &factors,
                                                  std::size_t p, const RealizationRef &middle, Frontier &out) {
  math::ExactExprs &x = match_.exact;
  const auto members = [&](std::size_t f) { return f == p ? std::vector{middle} : frontier(factors[f]); };
  const std::vector<RealizationRef> leftmost = members(0);
  const std::vector<RealizationRef> rightmost = members(factors.size() - 1);
  if (leftmost.empty() || rightmost.empty()) {
    return true; // a factor with no member: no product
  }
  const MatrixType whole = MatrixType::get(leftmost.front()->type.getContext(), leftmost.front()->type.getRows(),
                                           rightmost.front()->type.getCols());
  const auto count = static_cast<unsigned>(factors.size());
  MARBLE_CHECK(order, construct::assemblyOrder(match_, whole, count, static_cast<unsigned>(p)));
  // each product so far with the subnormalizations of the circuits it took, by factor
  std::map<const Realization *, std::vector<math::XId>> taken;
  const math::XId unset{};
  std::vector<RealizationRef> acc;
  for (std::size_t at = 0; at < order->size(); ++at) {
    const unsigned f = (*order)[at];
    const std::vector<RealizationRef> next = members(f);
    if (at == 0) {
      acc = next;
      for (const RealizationRef &a : acc) {
        std::vector<math::XId> alphas(count, unset);
        alphas[f] = alphaOf(x, *a);
        taken.insert_or_assign(a.get(), std::move(alphas));
      }
      continue;
    }
    Frontier set;
    for (const RealizationRef &a : acc) {
      for (const RealizationRef &b : next) {
        if (a->type.getCols() != b->type.getRows()) {
          return match_.reportInternalError("assembly",
                                            "The header's product multiplies factors whose shapes do not meet");
        }
        const MatrixType type = MatrixType::get(a->type.getContext(), a->type.getRows(), b->type.getCols());
        MARBLE_CHECK(made, select::matmul(combine_, c, type, a, b));
        std::vector<math::XId> alphas = taken.at(a.get());
        alphas[f] = alphaOf(x, *b);
        taken.insert_or_assign(made->get(), std::move(alphas));
        MARBLE_CHECK_OK(keep(set, *made));
      }
    }
    acc = std::move(set).release();
  }
  for (RealizationRef &q : acc) {
    MARBLE_CHECK(alpha,
                 construct::assemblySubnormalization(match_, whole, static_cast<unsigned>(p), taken.at(q.get())));
    if (x.is_zero(x.sub(*alpha, alphaOf(x, *q))) == math::Truth::no) {
      return match_.reportInternalError("assembly", "The header's subnormalization is not the product's");
    }
    MARBLE_CHECK_OK(offer(c, out, std::move(q)));
  }
  return true;
}

mlir::FailureOr<bool> Selector::assembledProduct(saturate::ClassId c, const std::vector<saturate::ClassId> &factors,
                                                 std::size_t p, const RealizationRef &middle, Frontier &out,
                                                 const std::map<std::size_t, std::vector<RealizationRef>> &instead) {
  // a factor's members: the middle at p, a factor's own given `instead` (the tight gathers), else its frontier
  const auto members = [&](std::size_t f) -> std::vector<RealizationRef> {
    if (f == p) {
      return {middle};
    }
    const auto own = instead.find(f);
    return own != instead.end() ? own->second : frontier(factors[f]);
  };
  std::vector<RealizationRef> acc = members(0);
  for (std::size_t f = 1; f < factors.size(); ++f) {
    const std::vector<RealizationRef> next = members(f);
    Frontier set;
    for (const RealizationRef &a : acc) {
      for (const RealizationRef &b : next) {
        const MatrixType type = MatrixType::get(a->type.getContext(), a->type.getRows(), b->type.getCols());
        MARBLE_CHECK_OK(keep(set, select::matmul(combine_, c, type, a, b)));
      }
    }
    acc = std::move(set).release();
  }
  for (RealizationRef &q : acc) {
    MARBLE_CHECK_OK(offer(c, out, std::move(q)));
  }
  return true;
}

} // namespace marble::select
