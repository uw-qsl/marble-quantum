#include "Lower/LowerBlocks.h"
#include "marble/Support/Check.h"

#include <bit>
#include <format>
#include <numeric>

#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::lower {
using circuit::Control;
using circuit::Qubit;

mlir::FailureOr<std::vector<Qubit>> sharedPool(construct::LowerContext &lx,
                                               llvm::ArrayRef<select::RealizationRef> parts, std::size_t in,
                                               std::vector<Qubit> clean) {
  std::size_t need = 0;
  for (const select::RealizationRef &part : parts) {
    const std::expected<math::Integer, math::Error> width =
        lx.exact.count(select::registersOf(lx.exact, *part).width, lx.names);
    if (!width) {
      return lx.declineOrReportFault("lowering a sum's parts", "cannot size a part's data register", width.error());
    }
    const std::optional<std::uint64_t> w = width->as_natural_at_most(std::numeric_limits<unsigned>::max());
    if (!w) { // alloc's unsigned, as the builder's own registers (Registers.cpp: registerWidthIfRepresentable)
      return lx.reportInternalError(
          "lowering a sum's parts",
          std::format("A part's data register of {} qubits must fit the circuit's 2^32 - 1", width->text()));
    }
    if (*w > in) {
      need = std::max<std::size_t>(need, *w - in);
    }
  }
  if (clean.size() < need) {
    const std::vector<Qubit> fresh =
        circuit::CircuitBuilder::qubits(lx.builder.alloc(static_cast<unsigned>(need - clean.size())));
    clean.insert(clean.end(), fresh.begin(), fresh.end());
  }
  return clean;
}

mlir::FailureOr<std::vector<Control>> termLiterals(circuit::CircuitBuilder &b, llvm::ArrayRef<Qubit> term,
                                                   std::size_t code) {
  const auto needed = static_cast<std::size_t>(std::max(1, std::bit_width(code)));
  if (needed > term.size()) {
    b.reject(math::internal_error(std::format("Selecting term {} needs at least {} control qubits, received {}", code,
                                              needed, term.size()))
                 .error());
    return mlir::failure();
  }
  // a code of at most the register's bits, on one bit at least: its literals, and their AND a control
  return *circuit::equalityLiterals( // NOLINT(bugprone-unchecked-optional-access): the code fits, checked above
      term, math::Integer(static_cast<std::int64_t>(code)));
}

mlir::LogicalResult whenTermSelected(circuit::CircuitBuilder &b, llvm::ArrayRef<Qubit> term, std::size_t code,
                                     llvm::function_ref<mlir::LogicalResult(Control)> body) {
  MARBLE_CHECK(literals, termLiterals(b, term, code));
  const circuit::AllControlsHeld chosen(b, *literals);
  return body(*chosen.control()); // NOLINT(bugprone-unchecked-optional-access): one literal at least, so a control
}

// The multiplexed Ry of one preparation, level by level (the table state's, over the level register as well): the
// term register's bit w − 1 − ℓ under the level register's bits and the term register's above it, the most
// significant first.
mlir::LogicalResult prepareTerms(circuit::CircuitBuilder &b, llvm::ArrayRef<Qubit> level, llvm::ArrayRef<Qubit> term,
                                 const std::vector<std::vector<math::XId>> &angles, bool inverse) {
  if (angles.size() > term.size()) {
    b.reject(math::internal_error(
                 std::format("Term preparation has {} angle levels for {} target qubits", angles.size(), term.size()))
                 .error());
    return mlir::failure();
  }
  std::vector<std::size_t> order(angles.size());
  std::ranges::iota(order, std::size_t{0});
  if (inverse) {
    std::ranges::reverse(order);
  }
  for (const std::size_t l : order) {
    const std::size_t span = term.size() - l;
    std::vector<Qubit> controls(level.rbegin(), level.rend());
    for (std::size_t above = term.size(); above-- > span;) {
      controls.push_back(term[above]);
    }
    circuit::multiplexedRy(b, controls, term[span - 1], angles[l], inverse);
    if (b.failure()) {
      return mlir::failure();
    }
  }
  return mlir::success();
}

Traversal<mlir::LogicalResult> lowerBlocks(construct::LowerContext &lx, const select::Realization &p,
                                           llvm::ArrayRef<Qubit> in, llvm::ArrayRef<Qubit> out,
                                           std::vector<Qubit> clean, LowerPart into) {
  const select::Blocks &d = p.blocks;
  circuit::CircuitBuilder &b = lx.builder;
  // the level register the highest component, or the lowest (`low`, X_k ⊗ E(r_k, s_k))
  const std::vector<Qubit> level = d.low ? std::vector<Qubit>(in.begin(), in.begin() + d.levelWidth)
                                         : std::vector<Qubit>(in.end() - d.levelWidth, in.end());
  const llvm::ArrayRef<Qubit> bodyIn = d.low ? in.drop_front(d.levelWidth) : in.drop_back(d.levelWidth);
  std::optional<std::vector<math::Integer>> rows = construct::extentsAt(lx, p.parts.front()->type.getRows());
  if (!rows) {
    co_return mlir::failure();
  }
  MARBLE_CO_CHECK(width, construct::widthOf(b, *rows));
  std::vector<Qubit> natural = construct::registerOf(b, bodyIn, clean, *width);
  const mlir::Value reg = b.alloc(d.termWidth);
  const std::vector<Qubit> term = circuit::CircuitBuilder::qubits(reg);
  MARBLE_CO_CHECK_OK(prepareTerms(b, level, term, d.prepare, false));
  // the qubits of `natural` past the body's input are clean, and the rest of the caller's: the terms' own registers
  // come from them, topped up once
  const std::size_t taken = std::min(bodyIn.size(), natural.size());
  std::vector<Qubit> spare(natural.begin() + static_cast<std::ptrdiff_t>(taken), natural.end());
  spare.insert(spare.end(), clean.begin(), clean.end());
  MARBLE_CO_CHECK(pool, sharedPool(lx, p.parts, bodyIn.size(), std::move(spare)));
  for (std::size_t k = 0; k < p.parts.size(); ++k) { // each term under [T = k] (whenTermSelected's scope)
    MARBLE_CO_CHECK(literals, termLiterals(b, term, k));
    const circuit::AllControlsHeld selected(b, *literals);
    const Control chosen = *selected.control(); // NOLINT(bugprone-unchecked-optional-access): one literal at least
    {
      const circuit::CircuitBuilder::Controlled under(b, llvm::ArrayRef(chosen));
      MARBLE_CO_CHECK_OK(co_await [&] { return into(*p.parts[k], bodyIn, natural, *pool); });
    }
    const math::Integer shift = math::modulo_power2(math::Integer(static_cast<std::int64_t>(d.rows[k])) -
                                                        math::Integer(static_cast<std::int64_t>(d.cols[k])),
                                                    d.levelWidth);
    circuit::addConstantControlled(b, level, shift, chosen);
  }
  MARBLE_CO_CHECK_OK(prepareTerms(b, level, term, d.unprepare, true));
  b.postselect(reg);
  natural.insert(d.low ? natural.begin() : natural.end(), level.begin(), level.end());
  construct::transfer(b, natural, out);
  co_return mlir::success();
}

} // namespace marble::lower
