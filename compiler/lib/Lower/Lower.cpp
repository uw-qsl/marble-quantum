#include "Lower/Lower.h"
#include "Select/Combinators.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

#include <algorithm>
#include <format>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/Support/SaveAndRestore.h"

#include "Construct/Coupled.h"
#include "Construct/Prepare.h"
#include "Construct/Registers.h"
#include "Construct/StepList.h"
#include "Construct/Uniform.h"
#include "Lower/LowerBlocks.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/TraversalFrame.h"

namespace marble::lower {
namespace {

using circuit::Control;
using circuit::Qubit;
using construct::LowerContext;
using select::Op;
using select::Realization;

// The qubits known |0⟩ that a piece may take for its intermediate registers: those of its `out` past its `in`, which
// its caller drew for it and nothing has written yet (Construction.h). A register drawn from them takes them from the
// front, and gives the piece that fills it those it drew. So a combinator's registers take no more qubits than its
// lemma's widths. The two branches of a sum get one pool, their caller's topped up once (sharedPool):
// each acts only where its branch qubit selects it, and there they are |0⟩.
using Clean = std::vector<Qubit>;

std::string_view kindOf(Op op) {
  switch (op) {
  case Op::leaf:
    return "a leaf";
  case Op::matmul:
    return "a product";
  case Op::kron:
    return "a Kronecker product";
  case Op::add:
    return "a sum";
  case Op::sum:
    return "a family's sum";
  case Op::dsum:
    return "a direct sum";
  case Op::scale:
    return "a scale";
  case Op::blocks:
    return "the blocks";
  case Op::coupled:
    return "a coupling";
  }
  return "a combinator";
}

class Lowerer {
public:
  explicit Lowerer(LowerContext &lx) : lx_(lx) {}

  std::optional<mlir::Location> failureLocation;

  mlir::FailureOr<unsigned> width(ShapeType shape) {
    std::optional<std::vector<math::Integer>> extents = construct::extentsAt(lx_, shape);
    if (!extents) {
      return mlir::failure();
    }
    return construct::widthOf(lx_.builder, *extents);
  }

  mlir::FailureOr<math::XId> at(math::XId e) {
    std::expected<math::XId, math::Error> v = lx_.exact.at(e, lx_.names);
    if (!v.has_value()) {
      return lx_.declineOrReportFault("lowering a circuit", "cannot lower", v.error());
    }
    return *v;
  }

  // p from `in` into `out` (Construction.h's register convention), its intermediate registers first from `clean`; the
  // qubits it keeps those its lemma counts (no more for a bound): its ancillas, and its data register's past `in` and
  // `clean` (so that a part that takes another number fails here, named, not as the circuit's count at the end).
  mlir::LogicalResult into(const Realization &p, llvm::ArrayRef<Qubit> in, llvm::ArrayRef<Qubit> out, Clean clean) {
    return Traversal<mlir::LogicalResult>::run([&] { return intoStep(p, in, out, std::move(clean)); });
  }

private:
  // into's and part's steps on the shared frames, one traversal for the whole realization: a product's realization
  // nests one level per factor, and the blocks and the couplings lower their parts as child frames of it
  // (LowerBlocks.h, Construct/Coupled.h). A part's registers borrow from its parent's frame, which waits while the part
  // is written.
  Traversal<mlir::LogicalResult> intoStep(const Realization &p, llvm::ArrayRef<Qubit> in, llvm::ArrayRef<Qubit> out,
                                          Clean clean) {
    const math::MeterSite site(lx_.queries.context(),
                               {.stage = "lowering",
                                .ruleOrConstruction = p.op == Op::leaf ? p.leaf->construction->name() : kindOf(p.op),
                                .target = &lx_.names});
    const std::uint64_t before = lx_.builder.kept();
    const std::size_t given = in.size() + clean.size();
    const mlir::LogicalResult built = co_await visit(&Lowerer::partStep, this, p, in, out, std::move(clean));
    if (lx_.builder.failure()) {
      if (!failureLocation) {
        const auto result = mlir::cast<ReturnOp>(lx_.queries.program().getBody().front().getTerminator()).getValue();
        failureLocation = p.op == Op::leaf ? lx_.queries.terms().origin(p.piece) : result.getLoc();
      }
      co_return mlir::failure();
    }
    MARBLE_CO_CHECK_OK(built);
    math::ExactExprs &x = lx_.exact;
    const select::RegisterExpressions &registers = select::registersOf(x, p); // what its lemma counts
    const std::expected<math::Integer, math::Error> ancillas = x.count(registers.ancillas, lx_.names);
    const std::expected<math::Integer, math::Error> width = x.count(registers.width, lx_.names);
    if (!ancillas || !width) {
      co_return lx_.declineOrReportFault("checking a part's qubit count", "cannot count a part's qubits",
                                         ancillas ? width.error() : ancillas.error());
    }
    const std::expected<select::CountClaimAtSize, math::Error> claim = p.countClaim.at(x, lx_.names);
    if (!claim) {
      co_return lx_.declineOrReportFault("lowering a circuit", "cannot read a part's count claim", claim.error());
    }
    const bool countsAreExact = select::isExact(*claim);
    const math::Integer offered(static_cast<std::int64_t>(given));
    const math::Integer allowed = *ancillas + (offered < *width ? *width - offered : math::Integer(0));
    const math::Integer kept(static_cast<std::int64_t>(lx_.builder.kept() - before));
    if (countsAreExact ? kept != allowed : allowed < kept) {
      const auto result = mlir::cast<ReturnOp>(lx_.queries.program().getBody().front().getTerminator()).getValue();
      co_return reportInternalError(
          p.op == Op::leaf ? lx_.queries.terms().origin(p.piece) : result.getLoc(), "checking a part's qubit count",
          math::internal_error(
              std::format("The circuit of {} keeps {} qubits where its lemma counts {} ({}: {} ancillas, a data "
                          "register of {} on {} given)",
                          p.op == Op::leaf ? std::string(p.leaf->construction->name()) : std::string(kindOf(p.op)),
                          kept.text(), allowed.text(), countsAreExact ? "exactly" : "at most", ancillas->text(),
                          width->text(), given))
              .error(),
          lx_.model, {&lx_.names, 1});
    }
    co_return mlir::success();
  }

  Traversal<mlir::LogicalResult> partStep(const Realization &p, llvm::ArrayRef<Qubit> in, llvm::ArrayRef<Qubit> out,
                                          Clean clean) {
    switch (p.op) {
    case Op::leaf:
      co_return p.leaf->construction->lower(lx_, *p.leaf, in, out);
    case Op::matmul: { // the right factor first, into the middle shape's qubits
      const Realization &left = *p.parts[0];
      const Realization &right = *p.parts[1];
      std::optional<unsigned> mid = width(right.type.getRows());
      if (!mid) {
        co_return mlir::failure();
      }
      const std::vector<Qubit> middle = construct::registerOf(lx_.builder, in, clean, *mid);
      MARBLE_CO_CHECK_OK(co_await visit(&Lowerer::intoStep, this, right, in, middle, past(middle, in.size())));
      // a middle narrower than both: `out`'s qubits from the middle to min(w_in, w_out) are `in`'s, holding what the
      // right factor postselects; the left factor's rows take fresh qubits there, its rows then moved onto `out` by
      // one swap a qubit, which carries that onto the fresh ones (Combinators.h's matmul counts them)
      const std::size_t narrow = std::min(in.size(), out.size()) > *mid ? std::min(in.size(), out.size()) - *mid : 0;
      // the left factor's flags are not on the product's input (Realization::branchesOf)
      const llvm::SaveAndRestore none(lx_.branches, {});
      if (narrow == 0) {
        co_return co_await visit(&Lowerer::intoStep, this, left, middle, out, clean);
      }
      Clean rows = circuit::CircuitBuilder::qubits(lx_.builder.alloc(static_cast<unsigned>(narrow)));
      rows.insert(rows.end(), clean.begin(), clean.end());
      const std::vector<Qubit> natural = construct::registerOf(lx_.builder, middle, rows, out.size());
      Clean pool = past(natural, middle.size()); // and the rows it did not draw, still |0⟩
      pool.insert(pool.end(), rows.begin(), rows.end());
      MARBLE_CO_CHECK_OK(co_await visit(&Lowerer::intoStep, this, left, middle, natural, std::move(pool)));
      construct::transfer(lx_.builder, natural, out);
      co_return mlir::success();
    }
    case Op::kron:
      co_return co_await visit(&Lowerer::kronStep, this, p, in, out, std::move(clean));
    case Op::add:
      co_return co_await visit(&Lowerer::lcuStep, this, p, in, out, clean);
    case Op::scale: { // the phase where the scale's lemma counts it (Combinators.cpp), at its value here
      if (p.scalePhaseFollowsBody) {
        MARBLE_CO_CHECK_OK(co_await visit(&Lowerer::intoStep, this, *p.parts[0], in, out, std::move(clean)));
        co_return construct::writeScalePhase(lx_, p.factor, true);
      }
      MARBLE_CO_CHECK_OK(construct::writeScalePhase(lx_, p.factor, false));
      co_return co_await visit(&Lowerer::intoStep, this, *p.parts[0], in, out, std::move(clean));
    }
    case Op::sum:
    case Op::dsum:
      co_return co_await visit(&Lowerer::familyStep, this, p, in, out, std::move(clean));
    case Op::blocks: { // each part a child frame of this traversal (LowerBlocks.h)
      const llvm::SaveAndRestore none(lx_.branches, {});
      const auto part = [&](const Realization &q, llvm::ArrayRef<Qubit> partIn, llvm::ArrayRef<Qubit> partOut,
                            Clean partClean) { return intoStep(q, partIn, partOut, std::move(partClean)); };
      co_return co_await
          [&] { return (p.blocks.shared ? lowerSteps : lowerBlocks)(lx_, p, in, out, std::move(clean), part); };
    }
    case Op::coupled: { // its steps in place on `in`, D's circuit there a child frame (Construct/Coupled.h)
      const llvm::SaveAndRestore none(lx_.branches, {});
      const Realization &rest = *p.parts.front();
      construct::steps::StepWriter writer(*p.steps, lx_, in, out);
      while (true) {
        MARBLE_CO_CHECK(at, writer.next());
        if (!*at) {
          break;
        }
        MARBLE_CO_CHECK_OK(co_await [&] { return intoStep(rest, (*at)->input, (*at)->output, clean); });
      }
      co_return mlir::success();
    }
    }
    co_return mlir::failure();
  }

  // A register's qubits past its first `fromIn`, those taken from `in`: the ones drawn for it, still |0⟩.
  static Clean past(llvm::ArrayRef<Qubit> reg, std::size_t fromIn) {
    return {reg.begin() + static_cast<std::ptrdiff_t>(std::min(fromIn, reg.size())), reg.end()};
  }

  // Each factor on its own part of the registers (the first factor highest), into its own output, then moved onto
  // `out` by swaps.
  Traversal<mlir::LogicalResult> kronStep(const Realization &p, llvm::ArrayRef<Qubit> in, llvm::ArrayRef<Qubit> out,
                                          Clean clean) {
    std::vector<Qubit> natural;
    std::size_t low = 0;
    std::vector<std::vector<Qubit>> outs(p.parts.size());
    for (std::size_t k = p.parts.size(); k-- > 0;) { // the last factor lowest
      const Realization &part = *p.parts[k];
      std::optional<unsigned> wi = width(part.type.getCols());
      std::optional<unsigned> wo = width(part.type.getRows());
      if (!wi || !wo) {
        co_return mlir::failure();
      }
      const llvm::ArrayRef<Qubit> slice = in.slice(low, *wi);
      low += *wi;
      outs[k] = construct::registerOf(lx_.builder, slice, clean, *wo);
      MARBLE_CO_CHECK_OK(co_await visit(&Lowerer::intoStep, this, part, slice, outs[k], past(outs[k], slice.size())));
    }
    for (std::size_t k = p.parts.size(); k-- > 0;) {
      natural.insert(natural.end(), outs[k].begin(), outs[k].end());
    }
    construct::transfer(lx_.builder, natural, out);
    co_return mlir::success();
  }

  // Prepare √(α/S)|0⟩ + √(α′/S)|1⟩ by Ry(θ), each part under its branch, Ry(−θ); the branch qubit postselected.
  Traversal<mlir::LogicalResult> lcuStep(const Realization &p, llvm::ArrayRef<Qubit> in, llvm::ArrayRef<Qubit> out,
                                         const Clean &clean) {
    math::ExactExprs &x = lx_.exact;
    bool preparesBranches = true;
    if (in.empty() && out.empty()) {
      const auto controls = static_cast<unsigned>(lx_.builder.inForce().size());
      const auto branches = static_cast<unsigned>(lx_.branches.size());
      MARBLE_CO_CHECK(copies, construct::countAt(lx_, select::branchCopies(x, p, controls, branches),
                                                 "a sum’s branch preparation"));
      preparesBranches = !copies->is_zero();
    }
    std::optional<math::XId> theta;
    if (preparesBranches) {
      theta = at(select::angleOf(x, p)); // the combinator's, at this size
      if (!theta) {
        co_return mlir::failure();
      }
    }
    // the branches share one pool (sharedPool), the caller's topped up to the wider branch's data register
    MARBLE_CO_CHECK(pool, sharedPool(lx_, p.parts, in.size(), clean));
    const mlir::Value branch = lx_.builder.alloc(1);
    const Qubit b{.reg = branch, .bit = 0};
    if (theta) {
      lx_.builder.ry(b, *theta);
    }
    const bool square = p.type.getRows() == p.type.getCols();
    for (std::size_t k = 0; k < 2; ++k) {
      const Control branchControl{.qubit = b, .value = k == 1};
      // a square sum adds its branch to the controls its members' tolerant flags skip; any other sum skips none
      const llvm::SaveAndRestore tolerated(lx_.branches);
      if (square) {
        lx_.branches.push_back(branchControl);
      } else {
        lx_.branches.clear();
      }
      const bool dropped =
          k == 1 &&
          compilerFault(CompilerFault::controlled_form_drops_control); // fault: b's 1 branch runs uncontrolled
      const circuit::CircuitBuilder::Controlled under(lx_.builder, dropped ? llvm::ArrayRef<Control>()
                                                                           : llvm::ArrayRef(branchControl));
      MARBLE_CO_CHECK_OK(co_await visit(&Lowerer::intoStep, this, *p.parts[k], in, out, *pool));
    }
    if (theta) {
      lx_.builder.ry(b, x.neg(*theta));
    }
    lx_.builder.postselect(branch);
    co_return mlir::success();
  }

  // Σ: the uniform state on the family's register, the body reading it, the inverse; ⊕: the family's index is the
  // registers' first component, which the body reads.
  Traversal<mlir::LogicalResult> familyStep(const Realization &p, llvm::ArrayRef<Qubit> in, llvm::ArrayRef<Qubit> out,
                                            Clean clean) {
    const Realization &body = *p.parts[0];
    std::optional<std::vector<math::Integer>> extents = construct::extentsAt(lx_, p.shape);
    if (!extents) {
      co_return mlir::failure();
    }
    MARBLE_CO_CHECK(bits, construct::widthOf(lx_.builder, *extents));
    const unsigned w = *bits;
    if (p.op == Op::sum) {
      const mlir::Value reg = lx_.builder.alloc(w);
      const std::vector<Qubit> index = circuit::CircuitBuilder::qubits(reg);
      // the weighted family's state (Prepare.h) in place of the uniform one, its phase once
      const auto prepare = [&](bool inverse) {
        if (p.prepare == nullptr) {
          construct::uniformState(lx_.builder, index, *extents, inverse);
          return mlir::success();
        }
        return construct::prepareState(lx_, *p.prepare, index, inverse);
      };
      MARBLE_CO_CHECK_OK(prepare(false));
      lx_.families.push_back(construct::FamilyRegister{.name = p.var, .shape = p.shape, .qubits = index});
      const mlir::LogicalResult done = co_await visit(&Lowerer::intoStep, this, body, in, out, std::move(clean));
      lx_.families.pop_back();
      MARBLE_CO_CHECK_OK(prepare(true));
      lx_.builder.postselect(reg);
      if (p.prepare != nullptr && mlir::failed(construct::writePhase(lx_, p.prepare->phase))) {
        co_return mlir::failure();
      }
      co_return done;
    }
    const std::vector<Qubit> index(in.end() - w, in.end()); // the first component, highest
    construct::paddingFlags(lx_, index, *extents);          // zero where the index is past its shape
    const llvm::ArrayRef<Qubit> bodyIn = in.drop_back(w);
    std::optional<unsigned> wo = width(body.type.getRows());
    if (!wo) {
      co_return mlir::failure();
    }
    std::vector<Qubit> natural = construct::registerOf(lx_.builder, bodyIn, clean, *wo);
    Clean pool = past(natural, bodyIn.size()); // and the rest of its own, still |0⟩
    pool.insert(pool.end(), clean.begin(), clean.end());
    lx_.families.push_back(construct::FamilyRegister{.name = p.var, .shape = p.shape, .qubits = index});
    const mlir::LogicalResult done = co_await visit(&Lowerer::intoStep, this, body, bodyIn, natural, std::move(pool));
    lx_.families.pop_back();
    natural.insert(natural.end(), index.begin(), index.end());
    construct::transfer(lx_.builder, natural, out);
    co_return done;
  }

  LowerContext &lx_;
};

} // namespace

mlir::LogicalResult lowerInto(construct::LowerContext &context, const select::Realization &realization,
                              llvm::ArrayRef<circuit::Qubit> input, llvm::ArrayRef<circuit::Qubit> output) {
  return Lowerer(context).into(
      realization, input, output,
      Clean(output.begin() + static_cast<std::ptrdiff_t>(std::min(input.size(), output.size())), output.end()));
}

mlir::FailureOr<circuit::CircuitOp> lower(mlir::OpBuilder &builder, mlir::Location loc, llvm::StringRef name,
                                          math::ExactExprs &exact, normalize::Queries &queries,
                                          const math::Names &names, const select::Realization &p,
                                          math::MeterAllowance &allowance,
                                          llvm::function_ref<mlir::LogicalResult(circuit::CircuitBuilder &)> finish,
                                          std::optional<std::string> &declined, std::string_view model) {
  circuit::CircuitBuilder b(builder, loc, name);
  b.retainInversePairsForCount();
  LowerContext lx{.builder = b, .exact = exact, .queries = queries, .names = names, .model = model, .families = {}};
  Lowerer lowerer(lx);
  // Lowering and `finish` (the circuit's counts, passes and layout) debit the shared allowance. If it stops, this
  // size has no circuit. Finished results remain available.
  // Only a budget's refusal is treated so: an internal error stays the compilation's. A lowering that returns while
  // cut declines too, since a decision cut short answered for it.
  const math::MeterSite site(queries.context(),
                             {.stage = "lowering",
                              .ruleOrConstruction = p.op == Op::leaf ? p.leaf->construction->name() : kindOf(p.op),
                              .target = &names});
  const normalize::Queries::OptionalWorkScope scope(queries, allowance);
  b.chargeWorkTo(queries.context());
  const auto build = [&]() -> mlir::LogicalResult {
    MARBLE_CHECK(cols, lowerer.width(p.type.getCols()));
    MARBLE_CHECK(rows, lowerer.width(p.type.getRows()));
    if (!queries.context().fits_ops(math::SaturatingCount(*cols) + *rows, "sizing circuit registers")) {
      return mlir::failure();
    }
    const auto input = b.input(*cols);
    if (scope.cut()) {
      return mlir::failure();
    }
    const std::vector<Qubit> in = circuit::CircuitBuilder::qubits(input);
    const std::vector<Qubit> out = construct::outOf(b, in, *rows);
    const Clean clean(out.begin() + static_cast<std::ptrdiff_t>(std::min(in.size(), out.size())), out.end());
    MARBLE_CHECK_OK(lowerer.into(p, in, out, clean));
    if (scope.cut() || scope.reportedFault()) {
      return mlir::failure();
    }
    b.output(out);
    return scope.cut() ? mlir::failure() : finish(b);
  };
  const bool done = !scope.cut() && mlir::succeeded(build());
  if (mlir::failed(scope.checkFault(loc, "lowering at this size"))) {
    b.circuit().erase();
    return mlir::failure();
  }
  if (b.failure()) { // the builder's refusal decides: a budget's declines below, as one met reading a value does
    lx.declined.reset();
    (void)lx.declineOrReportFault(lowerer.failureLocation ? "building a circuit" : "checking circuit counts",
                                  "cannot be written", *b.failure(), lowerer.failureLocation.value_or(loc));
    if (!lx.declined.has_value()) { // the compiler's fault, reported
      b.circuit().erase();
      return mlir::failure();
    }
  }
  if (b.failure() || !done || scope.pastBudget()) {
    if (!lx.declined.has_value() && scope.pastBudget()) {
      lx.declined = "passed a budget in its lowering: " + scope.refusal()->message;
    }
    if (lx.declined.has_value()) { // no circuit at this size: what was written of it goes
      declined = std::move(lx.declined);
    }
    b.circuit().erase();
    return mlir::failure();
  }
  b.discardInversePairs();
  return b.circuit();
}

namespace {
// A walk of a realization's nodes on the shared frames (a product's nests one level per factor), for the walkers that
// collect what its leaves say.
using LeafFrame = TraversalFrame<const Realization *, std::monostate>;
} // namespace

mlir::FailureOr<math::Names> foundBounds(mlir::MLIRContext *context, math::ExactExprs &exact,
                                         normalize::Queries &queries, const math::Names &names, const Realization &p,
                                         std::optional<std::string> &declined, std::string_view model) {
  math::Names out = names;
  // no gate is written: a scratch circuit for the context's builder, the families' registers by their shapes alone
  const mlir::Location loc = mlir::UnknownLoc::get(context);
  mlir::OwningOpRef<mlir::ModuleOp> scratch = mlir::ModuleOp::create(loc);
  mlir::OpBuilder builder = mlir::OpBuilder::atBlockEnd(scratch->getBody());
  circuit::CircuitBuilder b(builder, loc, "found");
  LowerContext lx{
      .builder = b, .exact = exact, .queries = queries, .names = names, .model = model, .families = {}, .branches = {}};
  using Frame = TraversalFrame<const Realization *, mlir::LogicalResult>;
  const auto walk = [&](const Realization *q) -> Frame {
    if (q->op == Op::leaf) {
      co_return q->leaf->construction->foundBound(lx, *q->leaf, out);
    }
    const bool family = q->op == Op::sum || q->op == Op::dsum;
    if (family) {
      lx.families.push_back(construct::FamilyRegister{.name = q->var, .shape = q->shape, .qubits = {}});
    }
    for (const std::shared_ptr<const Realization> &part : q->parts) {
      MARBLE_CO_CHECK_OK(co_await part.get());
    }
    if (family) {
      lx.families.pop_back();
    }
    co_return mlir::success();
  };
  if (mlir::failed(Frame::run(&p, walk))) {
    declined = std::move(lx.declined); // a budget's refusal met reading a leaf's values: no diagnostic
    return mlir::failure();
  }
  return out;
}

std::optional<std::string> refusal(math::ExactExprs &exact, normalize::Queries &queries, const math::Names &names,
                                   const Realization &p) {
  using Frame = TraversalFrame<const Realization *, std::optional<std::string>>;
  return Frame::run(&p, [&](const Realization *q) -> Frame {
    if (q->op == Op::leaf) {
      co_return q->leaf->construction->refusal(exact, queries, names, *q->leaf);
    }
    for (const std::shared_ptr<const Realization> &part : q->parts) {
      if (std::optional<std::string> why = co_await part.get()) {
        co_return why;
      }
    }
    co_return std::nullopt;
  });
}

std::vector<std::pair<const construct::LeafData *, std::optional<std::string>>>
foundRefusals(math::ExactExprs &exact, normalize::Queries &queries, const math::Names &names, const Realization &p) {
  std::vector<std::pair<const construct::LeafData *, std::optional<std::string>>> out;
  (void)LeafFrame::run(&p, [&](const Realization *q) -> LeafFrame { // the leaves in order, each where it is reached
    if (q->op == Op::leaf) {
      if (exact.reads_found(q->leaf->alpha)) {
        out.emplace_back(q->leaf->data.get(), q->leaf->construction->foundRefusal(exact, queries, names, *q->leaf));
      }
      co_return std::monostate{};
    }
    for (const std::shared_ptr<const Realization> &part : q->parts) {
      co_await part.get();
    }
    co_return std::monostate{};
  });
  return out;
}

std::vector<const construct::LeafData *> openLeaves(math::ExactExprs &exact, const Realization &p) {
  std::vector<const construct::LeafData *> out;
  (void)LeafFrame::run(&p, [&](const Realization *q) -> LeafFrame { // the leaves in order, each where it is reached
    if (q->op == Op::leaf) {
      if (exact.reads_found(q->leaf->alpha)) {
        out.push_back(q->leaf->data.get());
      }
      co_return std::monostate{};
    }
    for (const std::shared_ptr<const Realization> &part : q->parts) {
      co_await part.get();
    }
    co_return std::monostate{};
  });
  return out;
}

} // namespace marble::lower
