#include "Construct/BitProductTerms.h"

#include <algorithm>
#include <format>

#include "Construct/Registers.h"
#include "Support/PowerOfTwo.h"
#include "marble/Support/Check.h"
#include "marble/math/Decide.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::declaration {

using math::Rational;
using math::XId;

std::optional<CorrespondingBitFactors> corresponding_bit_factors(const EntryRegisters &registers) {
  using namespace construct;
  return detail::readRegisterEntry(
      registers, product_of_bit_entries(),
      [](MatchContext &match, const normalize::Term &entry,
         const normalize::Env &env) -> mlir::FailureOr<std::optional<CorrespondingBitFactors>> {
        const auto rows = match.queries.extents(entry.type.getRows());
        const auto columns = match.queries.extents(entry.type.getCols());
        if (mlir::failed(rows) || mlir::failed(columns))
          return mlir::failure();
        if (rows->size() != 1 || *rows != *columns)
          return std::optional<CorrespondingBitFactors>{};
        MARBLE_CHECK(factors, bitProductOf(match, entry, env));
        if (!*factors)
          return std::optional<CorrespondingBitFactors>{};
        return std::optional(CorrespondingBitFactors{
            .shape = entry.type.getRows(), .extent = rows->front(), .factors = **std::move(factors)});
      });
}

BitRegisterWidth bit_register_width(const EntryRegisters &registers, math::PolyId extent) {
  auto &match = detail::EntryRegistersAccess::reading(registers).context;
  auto &exact = match.exact;
  const auto power = compiler::exponentOfTwo(match.queries.context(), extent);
  const auto *exponent = power ? std::get_if<math::PolyId>(&*power) : nullptr;
  if (exponent)
    return {.value = exact.size(*exponent), .exponent = *exponent, .padded = false};
  return {.value = power ? exact.number(Rational(std::get<math::Integer>(*power))) : exact.width(exact.size(extent)),
          .padded = !power};
}

std::optional<BitMatrices> decompose_bit_factors(const EntryRegisters &registers, const CorrespondingBitFactors &entry,
                                                 BitRegisterWidth width) {
  using namespace construct;
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &cx = reading.context;
  auto &x = cx.exact;
  auto &context = cx.queries.context();
  const auto &product = entry.factors;
  const XId w = width.value;
  const XId bits = product.bits ? x.size(*product.bits) : w;
  const XId inside = x.equals(bits, w) == math::Truth::yes ? w : x.neg(x.max(x.neg(bits), x.neg(w))); // min(B, w)
  const XId past = x.sub(bits, inside);
  BitTable both{};
  for (std::size_t i = 0; i < both.size(); ++i) {
    both[i] = x.mul(product.binders[i], product.every[i]);
  }
  std::vector<PositionedBitMatrix> positioned;
  if (!product.positioned.empty() && product.bits) {
    return std::nullopt; // the factors over a binder and over a specific position are separate
                         // readings
  }
  for (const auto &bit : product.positioned) {
    const auto position = x.number(Rational(bit.position));
    const auto insideRegister = x.less(position, w);
    if (insideRegister != math::Truth::yes) {
      if (!width.exponent || insideRegister == math::Truth::no) {
        return std::nullopt;
      }
      // The extent is 2^n, with n an integer in the declared parameter domain.
      const auto requiredWidth = context.constant(Rational(bit.position + math::Integer(1)));
      const auto gap = cx.queries.answered(context.sub(*width.exponent, requiredWidth));
      const auto proved =
          mlir::succeeded(gap) ? cx.queries.answered(math::nonneg(context, *gap)) : mlir::FailureOr<math::Tri>();
      if (mlir::failed(proved)) {
        reading.recordFailure();
        return std::nullopt;
      }
      if (*proved != math::Tri::true_) {
        return std::nullopt;
      }
    }
    BitTable table;
    for (std::size_t i = 0; i < table.size(); ++i) {
      table[i] = x.mul(bit.table[i], product.every[i]);
    }
    auto matrix = decomposeBitMatrix(x, table);
    if (!matrix) {
      return std::nullopt;
    }
    positioned.push_back({.position = bit.position, .matrix = *std::move(matrix), .table = table});
  }
  const XId other = x.sub(inside, x.number(Rational(math::Integer::from_natural(positioned.size()))));
  std::vector<RepeatedBitMatrix> runs;
  for (const auto &[table, count] : {std::pair(both, other), std::pair(product.every, x.sub(w, inside))}) {
    if (x.is_zero(count) == math::Truth::yes) {
      continue;
    }
    auto matrix = decomposeBitMatrix(x, table);
    if (!matrix) {
      return std::nullopt; // decided 0 (the zero matrix's), or complex and not diagonal
    }
    runs.push_back(RepeatedBitMatrix{.matrix = *std::move(matrix), .table = table, .count = count});
  }
  if (runs.empty() && positioned.empty())
    return std::nullopt;
  return BitMatrices{.runs = std::move(runs),
                     .positioned = std::move(positioned),
                     .valuePastWidth = product.binders[0],
                     .bitsPastWidth = past};
}

bool all_diagonal(const BitMatrices &matrices) {
  const auto diagonal = [](const auto &factor) { return factor.matrix.diagonal; };
  return llvm::all_of(matrices.runs, diagonal) && llvm::all_of(matrices.positioned, diagonal);
}

std::optional<TensorProductScalars> tensor_product_scalars(const EntryRegisters &registers,
                                                           llvm::ArrayRef<math::ExprId> constants,
                                                           const BitMatrices &matrices, bool) {
  const auto coefficient = entry_factor_product(registers, constants);
  if (!coefficient)
    return std::nullopt;
  auto &x = detail::EntryRegistersAccess::reading(registers).context.exact;
  const XId scalar = x.mul(x.scalar(*coefficient), x.pow(matrices.valuePastWidth, matrices.bitsPastWidth));
  const XId coefficientMagnitude = x.abs(scalar);
  std::vector<XId> norms;
  std::vector<XId> phase{x.arg(scalar)};
  const auto record = [&](const construct::BitDecomposition &, XId norm, XId angle) {
    norms.push_back(norm);
    phase.push_back(angle);
  };
  for (const auto &run : matrices.runs) {
    const XId norm = x.pow(run.matrix.alpha, run.count);
    const XId angle = x.mul(run.count, run.matrix.global);
    record(run.matrix, norm, angle);
  }
  for (const auto &bit : matrices.positioned)
    record(bit.matrix, bit.matrix.alpha, bit.matrix.global);
  return TensorProductScalars{.coefficientMagnitude = exact_number(registers, coefficientMagnitude),
                              .productOfNorms = exact_number(registers, x.mul(norms)),
                              .angle = exact_number(registers, x.add(phase))};
}

std::optional<BitPieces> bit_pieces(const EntryRegisters &registers, const BitMatrices &matrices,
                                    BitRegisterWidth width) {
  auto &x = detail::EntryRegistersAccess::reading(registers).context.exact;
  BitPieces pieces;
  const auto matrixOf = [&](const construct::BitTable &table) {
    return matrix_of_entries({exact_number(registers, table[0]), exact_number(registers, table[1]),
                              exact_number(registers, table[2]), exact_number(registers, table[3])},
                             Index(2));
  };
  const auto add = [&](const construct::BitTable &table, XId start, XId count) {
    pieces.matrices.push_back(matrixOf(table));
    pieces.starts.push_back(exact_index(registers, start));
    pieces.counts.push_back(exact_index(registers, count));
  };
  if (matrices.positioned.empty()) {
    XId start = x.number(Rational(0));
    for (const auto &run : matrices.runs) {
      add(run.table, start, run.count);
      start = x.add(start, run.count);
    }
    return pieces;
  }
  if (matrices.runs.size() != 1)
    return std::nullopt;
  std::vector<const PositionedBitMatrix *> pinned;
  pinned.reserve(matrices.positioned.size());
  for (const auto &bit : matrices.positioned)
    pinned.push_back(&bit);
  marble::sort(pinned, [](auto *a, auto *b) { return a->position < b->position; });
  math::Integer next(0); // the first bit not yet covered
  for (const PositionedBitMatrix *bit : pinned) {
    if (bit->position > next) // the ordinary bits before it
      add(matrices.runs.front().table, x.number(Rational(next)), x.number(Rational(bit->position - next)));
    add(bit->table, x.number(Rational(bit->position)), x.number(Rational(1)));
    next = bit->position + math::Integer(1);
  }
  const XId rest = x.sub(width.value, x.number(Rational(next)));
  if (x.is_zero(rest) != math::Truth::yes)
    add(matrices.runs.front().table, x.number(Rational(next)), rest);
  return pieces;
}

} // namespace marble::declaration
