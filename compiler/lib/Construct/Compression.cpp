// The compression's leaf (Compression.h): the plan's blocks as windows of the frame's codes, each a dense core; the
// frame's and K's two-level reductions; α and the gates.

#include "Construct/Compression.h"
#include "Construct/CompressionConstruction.h"
#include "Construct/ConstructionAdapter.h"
#include "marble/Support/Check.h"

#include <bit>

#include <algorithm>

#include "Construct/CompressionData.h"
#include "Construct/CompressionFrame.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Circuit/Qasm.h"

namespace marble::construct {
namespace {

using math::Rational;
using math::XId;

std::string describe(const Plan &plan, bool bound) {
  std::string out = plan.group.rank() > 0 ? "split " : "";
  for (std::size_t k = 0; k < plan.blocks.size(); ++k) {
    out += (k > 0 ? "+" : "") + std::to_string(plan.blocks[k].left.g.size());
  }
  out += ", c = " + plan.c.text() + (bound ? ", A ≥ σ₁" : ", σ₁");
  return out;
}

} // namespace

mlir::FailureOr<std::optional<Leaf>> compress(MatchContext &cx, MatrixType type,
                                              const std::vector<math::Integer> &extents, const RMatrix &a,
                                              const Rational &c) {
  const auto none = [] { return std::optional<Leaf>(); };
  math::ExactExprs &x = cx.exact;
  const std::uint64_t budget = cx.queries.context().budget().construction_plan_size;
  std::vector<std::uint64_t> sizes;
  sizes.reserve(extents.size());
  for (const math::Integer &m : extents) {
    const std::optional<std::uint64_t> v = m.as_natural_at_most(
        std::numeric_limits<std::uint64_t>::max()); // the caller's N² within Budget::construction_plan_size
    if (m.sign() <= 0 || !cx.permits(v.has_value(), "compression extent", select::UnfinishedReason::numberLimit)) {
      return none();
    }
    sizes.push_back(*v);
  }
  // The plan's exact algebra, costly on large entries, is charged to the meter before each step runs: the sectors'
  // projections and the fraction-free Gram–Schmidt over Q at their sizes (planOf; Rationals.h's reduce). Past the
  // candidate's limit (Budget::decision_steps) there is no leaf.
  std::optional<Plan> plan = planOf(cx.queries.context(), sizes, a, c, budget, cx.searchOutcome);
  if (!plan) {
    return none();
  }
  // the shape's values and their codes, which fit 64 bits (the caller's N² within Budget::construction_plan_size), so
  // that the width narrows exactly
  MARBLE_CHECK(stored, storedValuesOrReportedFault(cx.queries.terms().here(), "compressing a matrix", extents));
  const auto bits = static_cast<unsigned>(unnarrowedWidthOf(extents));
  const std::uint64_t codes = std::uint64_t{1} << bits;
  // the windows: block j's 2^e_j codes at the sum of the sizes before it, a multiple of its own (sizes nonincreasing)
  SectorEmbedding data;
  data.extents = extents;
  data.width = bits;
  std::uint64_t columns = 0;
  std::vector<unsigned> exponents;
  for (const Block &b : plan->blocks) {
    unsigned e = 1;
    while ((std::uint64_t{1} << e) < b.left.g.size()) {
      ++e;
    }
    exponents.push_back(e);
    columns += std::uint64_t{1} << e;
  }
  // the frame's reduction: L² rows' work, and L ≤ the codes (every window's pads); the per-sector frames need
  // neither
  const Frame frame(x, *plan, *stored, bits);
  // each window's columns (the plan's, in K's coordinates), on the left and on the right
  std::vector<std::vector<Frame::Column>> columnsLeft(plan->blocks.size());
  std::vector<std::vector<Frame::Column>> columnsRight(plan->blocks.size());  // the left's where one-sided
  std::vector<std::vector<std::vector<XId>>> windowLeft(plan->blocks.size()); // their values, as the sectors read them
  std::vector<std::vector<std::vector<XId>>> windowRight(plan->blocks.size());
  std::vector<XId> alphas{x.abs(x.number(c))};
  std::uint64_t offset = 0;
  for (std::size_t j = 0; j < plan->blocks.size(); ++j) {
    const Block &b = plan->blocks[j];
    for (std::size_t i = 0; i < b.left.g.size(); ++i) {
      columnsLeft[j].push_back(frame.column(b.left.g[i], b.left.norm2[i]));
      columnsRight[j].push_back(plan->twoSided ? frame.column(b.right.g[i], b.right.norm2[i]) : columnsLeft[j].back());
      windowLeft[j].push_back(frame.values(columnsLeft[j].back()));
      windowRight[j].push_back(plan->twoSided ? frame.values(columnsRight[j].back()) : windowLeft[j].back());
    }
    std::optional<std::optional<DenseCore>> core = denseCore(cx, windowBlock(b, c, exponents[j]), exponents[j]);
    if (!core) {
      return mlir::failure();
    }
    if (!core->has_value()) {
      return none();
    }
    alphas.push_back((*core)->alpha);
    data.windows.push_back(Window{.e = exponents[j], .offset = offset, .core = **std::move(core), .correction = {}});
    offset += std::uint64_t{1} << exponents[j];
  }
  select::SearchOutcome::Attempt attempt(cx.searchOutcome, cx.queries.context(), "compression frame");
  data.sectors = sectorFrames(x, windowLeft, windowRight, bits, budget, data.windows, cx.searchOutcome);
  if (!data.sectors && (!cx.permits(columns <= codes, "compression frame", select::UnfinishedReason::sizeLimit) ||
                        !cx.permitsNodes(math::SaturatingCount(columns) * columns * codes, "compression frame"))) {
    attempt.finished(); // the guard recorded its own reason
    return none();
  }
  const XId alpha = x.max(alphas);
  // the scaling qubit: Ry(2·arccos(|c|/α)) for the rest, and the difference to Ry(2·arccos(α_j/α)) in window j
  const XId two = x.number(Rational(2));
  data.rest = x.mul(two, x.acos(x.quotient(x.abs(x.number(c)), alpha)));
  for (Window &w : data.windows) {
    w.correction = x.sub(x.mul(two, x.acos(x.quotient(w.core.alpha, alpha))), data.rest);
  }
  data.negative = c.sign() < 0;
  data.flags = !c.is_zero();
  // the reductions: K at each acted component, the frame on each side
  data.change.assign(extents.size(), {});
  for (const Involution &g : plan->group.generators()) {
    ScaledReduction k = changeOf(x, g, sizes[g.component]);
    MARBLE_CHECK_OK(checkReduction(cx.queries.terms().here(), k));
    if (!k) {
      attempt.notFinished(std::get<select::UnfinishedReason>(k.error()));
      return none();
    }
    data.change[g.component] = *std::move(k);
  }
  if (!data.sectors) {
    // the one frame: every window's columns and its pads, reduced together by their scales
    ScaledColumns left{.rows = frame.rows(), .cols = {}, .k = std::vector(codes, std::vector<Rational>())};
    ScaledColumns right = left; // the left's where the frame is one-sided
    Orthogonal knownLeft;
    Orthogonal knownRight;
    Frame::Pool poolLeft;
    Frame::Pool poolRight;
    for (const Block &b : plan->blocks) {
      knownLeft.g.insert(knownLeft.g.end(), b.left.g.begin(), b.left.g.end());
      knownLeft.norm2.insert(knownLeft.norm2.end(), b.left.norm2.begin(), b.left.norm2.end());
      knownRight.g.insert(knownRight.g.end(), b.right.g.begin(), b.right.g.end());
      knownRight.norm2.insert(knownRight.norm2.end(), b.right.norm2.begin(), b.right.norm2.end());
    }
    const auto append = [&](ScaledColumns &side, const Frame::Column &column) {
      side.cols.push_back(column.scale);
      for (std::uint64_t row = 0; row < codes; ++row) {
        side.k[row].push_back(column.k[row]);
      }
    };
    for (std::size_t j = 0; j < plan->blocks.size(); ++j) {
      const Block &b = plan->blocks[j];
      for (std::size_t i = 0; i < b.left.g.size(); ++i) {
        append(left, columnsLeft[j][i]);
        if (plan->twoSided) {
          append(right, columnsRight[j][i]);
        }
      }
      for (std::size_t p = b.left.g.size(); p < (std::size_t{1} << exponents[j]); ++p) {
        std::optional<Frame::Column> padLeft = frame.pad(knownLeft, poolLeft);
        std::optional<Frame::Column> padRight = plan->twoSided ? frame.pad(knownRight, poolRight) : padLeft;
        if (!padLeft || !padRight) {
          return none();
        }
        append(left, *padLeft);
        if (plan->twoSided) {
          append(right, *padRight);
        }
      }
    }
    ScaledReduction frameLeft = reduce(x, left, bits);
    ScaledReduction frameRight = plan->twoSided ? reduce(x, right, bits) : frameLeft;
    MARBLE_CHECK_OK(checkReduction(cx.queries.terms().here(), frameLeft));
    MARBLE_CHECK_OK(checkReduction(cx.queries.terms().here(), frameRight));
    if (!frameLeft || !frameRight) {
      if (!frameLeft)
        attempt.notFinished(std::get<select::UnfinishedReason>(frameLeft.error()));
      if (!frameRight)
        attempt.notFinished(std::get<select::UnfinishedReason>(frameRight.error()));
      return none(); // a row its tree does not reach, or past the scales' bound a sign not decided
    }
    data.left = *std::move(frameLeft);
    data.right = *std::move(frameRight);
  }
  // each of the circuit's angles one a file can write: its nearest double decided
  std::vector<XId> angles{data.rest};
  for (const Window &w : data.windows) {
    angles.push_back(w.correction);
  }
  std::vector<const std::vector<TwoLevel> *> frames{&data.left, &data.right};
  for (const Window &w : data.windows) {
    frames.push_back(&w.frameLeft.rotations);
    frames.push_back(&w.frameRight.rotations);
    for (const SectorFrame *side : {&w.frameLeft, &w.frameRight}) {
      for (const FrameGate &g : side->prelude) {
        if (g.angle) {
          angles.push_back(x.neg(*g.angle));
          angles.push_back(*g.angle);
        }
      }
    }
  }
  for (const std::vector<TwoLevel> *list : frames) {
    for (const TwoLevel &r : *list) {
      angles.push_back(x.neg(r.angle));
      angles.push_back(r.angle);
    }
  }
  for (const std::vector<TwoLevel> &list : data.change) {
    for (const TwoLevel &r : list) {
      angles.push_back(x.neg(r.angle));
      angles.push_back(r.angle);
    }
  }
  if (!std::ranges::all_of(angles, [&](XId a) { return circuit::writable(x, a, true); })) {
    attempt.notFinished(select::UnfinishedReason::unwritableAngle);
    return none();
  }
  attempt.finished();
  const bool bound = llvm::any_of(data.windows, [](const Window &window) { return window.core.bound; });
  using namespace marble::declaration;
  return declaration::selectedLeaf<marble::declaration::Compression>(
      cx, normalize::Term{.type = type}, {},
      {.extents = std::move(data.extents),
       .width = data.width,
       .coordinates = std::move(data.change),
       .left = std::move(data.left),
       .right = std::move(data.right),
       .remaining = {.angle = data.rest, .negative = data.negative},
       .layout = data.sectors ? SectorLayout::fixedBits : SectorLayout::prefixWindows,
       .padding = data.flags,
       .sectors = std::move(data.windows),
       .maximum = alpha,
       .normIsExact = !bound,
       .description = describe(*plan, bound)});
}

} // namespace marble::construct
