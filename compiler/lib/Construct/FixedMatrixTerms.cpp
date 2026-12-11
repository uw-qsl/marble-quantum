#include "Construct/FixedMatrixTerms.h"

#include "Construct/RegisterPlanTerms.h"

#include "Construct/Registers.h"
#include "Construct/StepList.h"
#include "marble/Support/Check.h"

namespace marble::construct {
namespace {
using Block = RationalBlock;
using math::Rational;
using math::XId;

// f's block on the two shapes, padded with zero rows to n and zero columns to the column register's codes: none where
// f reads a parameter or a family, or a value is not rational; nullopt after a diagnostic.
inline std::optional<std::optional<Block>> blockOf(MatchContext &cx, const normalize::Term &comp,
                                                   const std::vector<math::Integer> &rows,
                                                   const std::vector<math::Integer> &cols, std::uint64_t n,
                                                   std::uint64_t reached) {
  Block out(n, std::vector<Rational>(reached, Rational(0)));
  math::Denoter denoter(cx.exact, cx.fixed);
  const mlir::FailureOr<std::vector<Stored>> storedRows =
      storedValuesOrReportedFault(cx.queries.terms().here(), "reading a dense block", rows);
  const mlir::FailureOr<std::vector<Stored>> storedCols =
      storedValuesOrReportedFault(cx.queries.terms().here(), "reading a dense block", cols);
  if (mlir::failed(storedRows) || mlir::failed(storedCols)) {
    return std::nullopt;
  }
  for (const Stored &r : *storedRows) {
    for (const Stored &c : *storedCols) {
      const math::Denoter::Variables at{{comp.row, r.value}, {comp.col, c.value}};
      std::expected<XId, math::Error> v = denoter.scalar(comp.formula, at);
      if (!v.has_value()) {
        if (v.error().code == math::ErrorCode::misuse) {
          return std::optional<Block>();
        }
        (void)reportInternalError(cx.queries.terms().here(), "evaluating a dense block", v.error(), {}, {},
                                  "cannot evaluate a dense block: ");
        return std::nullopt;
      }
      std::optional<Rational> q = cx.exact.rational(*v);
      if (!q.has_value()) {
        return std::optional<Block>();
      }
      out[r.code][c.code] = *std::move(q);
    }
  }
  return std::optional<Block>(std::move(out));
}

// For a rational diagonal, each column of 0 < |a_j| < max |a| needs a
// rotation on its own pair (j, n+j). Its half angle has rational cosine
// strictly between zero and one, so is off the π/4 grid. The incumbent has already
// proved the diagonal's norm. Read only diagonal entries and compare bit lengths.
inline mlir::FailureOr<bool> diagonalDominated(MatchContext &cx, const normalize::Term &comp,
                                               const std::vector<math::Integer> &shape, const DenseWidths &widths,
                                               XId alpha) {
  MARBLE_CHECK(stored, storedValuesOrReportedFault(cx.queries.terms().here(), "reading a dense diagonal", shape));
  math::Denoter denoter(cx.exact, cx.fixed);
  llvm::SmallVector<std::int64_t> exponents;
  for (const Stored &entry : *stored) {
    const auto value = denoter.scalar(comp.formula, {{comp.row, entry.value}, {comp.col, entry.value}});
    if (!value) {
      if (math::implementation_fault(value.error().code)) {
        return reportInternalError(cx.queries.terms().here(), "reading a dense diagonal", value.error());
      }
      return false;
    }
    const auto &node = cx.exact.node(*value);
    if (node.op != math::XOp::number) {
      return false;
    }
    if (!node.number.is_zero()) {
      exponents.push_back(static_cast<std::int64_t>(node.number.numerator_bits()) -
                          static_cast<std::int64_t>(node.number.denominator_bits()));
    }
  }
  if (exponents.empty()) {
    return false;
  }
  // 2^(e−1) < |a| < 2^(e+1), so two exponents at least two apart put the smaller below the larger.
  const auto maximum = std::ranges::max(exponents);
  const auto turns =
      static_cast<std::uint64_t>(std::ranges::count_if(exponents, [maximum](auto e) { return e + 2 <= maximum; }));
  return turns && cx.exact.closed(alpha)
             ? cx.dominatedInClass(alpha, rotationFloor(cx.exact, widths.rows, 1 + widths.bits - widths.rows,
                                                        widths.bits, turns, turns))
             : mlir::FailureOr<bool>(false);
}

} // namespace

mlir::FailureOr<declaration::RegisterCircuitPrice> priceRegisterCircuit(const TwoLevelCompletion &value,
                                                                        MatchContext &match) {
  const auto number = [&](unsigned count) { return match.exact.number(Rational(static_cast<std::int64_t>(count))); };
  const auto width = std::max(value.widths.rows, value.widths.cols);
  select::Inventory inventory{
      .width = number(width), .ancillas = number(value.core.d - width), .temporaries = number(0)};
  coreLemma(match.exact, value.core, inventory);
  return declaration::RegisterCircuitPrice{.inventory = std::move(inventory), .claim = select::ExactCount{}};
}

mlir::LogicalResult writeRegisterCircuit(const TwoLevelCompletion &value, LowerContext &lower,
                                         llvm::ArrayRef<circuit::Qubit> input, llvm::ArrayRef<circuit::Qubit> output) {
  const CoreWork work = coreWork(lower.builder, input, output, value.widths.bits);
  writeCore(lower, value.core, work.qubits);
  work.release(lower.builder);
  return mlir::success();
}

declaration::RegisterCircuitChoice projectedCompletion(const TwoLevelCompletion &value, std::string_view suffix) {
  return {.circuit = declaration::RegisterCircuit(std::make_shared<const TwoLevelCompletion>(value)),
          .detail = std::string(value.core.bound ? "A ≥ σ₁" : "σ₁") + std::string(suffix),
          .sigma1 = !value.core.bound};
}

mlir::FailureOr<std::optional<DenseCore>> completeRationalBlock(MatchContext &cx, RationalBlock block, unsigned wr,
                                                                unsigned wc, MatchContext::ClassDominance dominance) {
  const unsigned d0 = denseBits(wr, wc);
  math::ExactExprs &x = cx.exact;
  const auto dominated = [&](XId alpha, std::uint64_t rotations) -> mlir::FailureOr<bool> {
    return dominance(alpha, rotationFloor(x, std::max(wr, wc), 1 + d0 - std::max(wr, wc), d0, rotations));
  };
  using Dominance = llvm::function_ref<mlir::FailureOr<bool>(XId, std::uint64_t)>;
  const auto coreResult = dominance ? Dominance(dominated) : Dominance();
  std::optional<std::optional<DenseCore>> core =
      denseCore(cx, ScaledBlock::unscaled(std::move(block)), d0, std::nullopt, coreResult);
  if (!core) {
    return mlir::failure();
  }
  if (!core->has_value()) {
    return std::optional<DenseCore>();
  }
  return *std::move(core);
}

} // namespace marble::construct

namespace marble::declaration {

std::optional<FixedEntryExtents> fixed_entry_extents(const EntryRegisters &registers) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &cx = reading.context;
  const auto &comp = reading.entry;
  using math::Rational;
  const auto read = [&]() -> mlir::FailureOr<std::optional<FixedEntryExtents>> {
    const math::Context &ctx = cx.queries.context();
    FixedEntryExtents shapes;
    for (const ShapeType shape : {comp.type.getRows(), comp.type.getCols()}) {
      std::optional<std::vector<math::PolyId>> extents = cx.queries.extents(shape);
      if (!extents) {
        return mlir::failure();
      }
      std::vector<math::Integer> fixed;
      for (const math::PolyId p : *extents) {
        const std::optional<math::Rational> m = ctx.constant_value(p);
        if (!m.has_value()) {
          return std::optional<FixedEntryExtents>{}; // a parametric shape
        }
        fixed.push_back(m->numerator());
      }
      shapes.axes.push_back(std::move(fixed));
    }
    return std::optional(std::move(shapes));
  };
  auto result = read();
  if (mlir::failed(result)) {
    reading.recordFailure();
    return std::nullopt;
  }
  return *std::move(result);
}

namespace {

// A candidate of the same matrix whose fixed diagonal or fixed states were read, and the bound test the class offers:
// with such a candidate, or for the requested matrix itself.
struct ClassBounds {
  const construct::Leaf *known = nullptr;
  construct::MatchContext::ClassDominance dominance;
};

ClassBounds classBounds(const construct::MatchContext &cx) {
  ClassBounds bounds;
  if (cx.firstClassWitness)
    bounds.known = cx.firstClassWitness(
        [](const construct::Leaf &leaf) { return leaf.provesFixedDiagonalNorm || leaf.fixedStateFactors.has_value(); });
  if (bounds.known || cx.classIsRequested)
    bounds.dominance = cx.dominatedInClass;
  return bounds;
}

} // namespace

std::optional<DenseWidths> completion_widths(const EntryRegisters &registers, const FixedEntryExtents &shapes) {
  return construct::denseWidthsIfFits(detail::EntryRegistersAccess::reading(registers).context, shapes.axes.front(),
                                      shapes.axes.back(), "dense");
}

std::optional<bool> found_candidate_is_cheaper(const EntryRegisters &registers, const FixedEntryExtents &shapes,
                                               const DenseWidths &widths) {
  using namespace construct;
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &cx = reading.context;
  const auto &comp = reading.entry;
  const auto &rows = shapes.axes.front();
  const auto &columns = shapes.axes.back();
  const auto [known, dominance] = classBounds(cx);
  const auto beaten = [&]() -> mlir::FailureOr<bool> {
    if (!known || !dominance)
      return false;
    if (known->provesFixedDiagonalNorm) {
      MARBLE_CHECK(diagonal, diagonalDominated(cx, comp, rows, widths, known->alpha));
      if (*diagonal)
        return true;
    }
    const auto fills = [](const auto &extents) {
      return llvm::all_of(
          extents, [](const math::Integer &extent) { return math::power2(math::register_width(extent)) == extent; });
    };
    if (const auto &factors = known->fixedStateFactors;
        factors && (!factors->rows.empty() || fills(rows)) && (!factors->columns.empty() || fills(columns))) {
      if (const auto lower = rankOneDenseFloor(cx.exact, *known, widths))
        return dominance(known->alpha, *lower);
    }
    return false;
  };
  const auto isBeaten = beaten();
  if (mlir::failed(isBeaten)) {
    reading.recordFailure();
    return std::nullopt;
  }
  const bool cheaper = *isBeaten;
  return cheaper;
}

std::optional<RationalBlock> rational_entries(const EntryRegisters &registers, const FixedEntryExtents &shapes,
                                              const DenseWidths &widths) {
  return detail::readRegisterEntry(
      registers, fixed_rational_entries(),
      [&](construct::MatchContext &match, const normalize::Term &term,
          const normalize::Env &) -> mlir::FailureOr<std::optional<construct::RationalBlock>> {
        auto values = construct::blockOf(match, term, shapes.axes.front(), shapes.axes.back(),
                                         std::uint64_t{1} << widths.bits, std::uint64_t{1} << widths.cols);
        if (!values)
          return mlir::failure();
        return *std::move(values);
      });
}

std::optional<DenseCore> orthonormal_completion(const EntryRegisters &registers, RationalBlock values,
                                                const DenseWidths &widths) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &match = reading.context;
  auto core = construct::completeRationalBlock(match, std::move(values), widths.rows, widths.cols,
                                               classBounds(match).dominance);
  if (mlir::failed(core)) {
    reading.recordFailure();
    return std::nullopt;
  }
  return *std::move(core);
}

ExactNumber subnormalization_of(const DenseCore &completion) {
  if (auto *reading = detail::building_register_circuit())
    return reading->exact_number(completion.alpha);
  return 0;
}

std::optional<FixedBlockCompletion> fixed_block_completion(const EntryRegisters &registers, Qubits rows,
                                                           Qubits columns) {
  const auto extents = fixed_entry_extents(registers);
  if (!extents)
    return std::nullopt;
  const auto widths = completion_widths(registers, *extents);
  if (!widths)
    return std::nullopt;
  const auto cheaper = found_candidate_is_cheaper(registers, *extents, *widths);
  if (!cheaper || *cheaper)
    return std::nullopt;
  auto values = rational_entries(registers, *extents, *widths);
  if (!values)
    return std::nullopt;
  auto completion = orthonormal_completion(registers, *std::move(values), *widths);
  if (!completion)
    return std::nullopt;
  return FixedBlockCompletion{.completion = completed_matrix(registers, *completion),
                              .normalization = formula_of(registers, completion->alpha),
                              .data = widths->rows > widths->cols ? joined({columns, rows.from(Index(widths->cols))})
                                                                  : columns,
                              .fresh_data = Index(widths->bits) - Index(std::max(widths->rows, widths->cols))};
}

Matrix completed_matrix(const EntryRegisters &registers, const DenseCore &core) {
  return detail::EntryRegistersAccess::reading(registers).found_value(
      construct::declaration::FoundValue::of(construct::steps::UnitaryCompletion{.core = core}));
}

} // namespace marble::declaration
