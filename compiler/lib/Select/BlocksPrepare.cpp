#include "BlocksPrepare.h"
#include "marble/Support/InternalDiagnostic.h"

#include "marble/Circuit/Gadgets.h"

namespace marble::select {

using math::XId;

mlir::FailureOr<std::vector<std::vector<XId>>> preparation(Combine &c, unsigned levelWidth, unsigned termWidth,
                                                           llvm::ArrayRef<unsigned> levelOf,
                                                           llvm::ArrayRef<XId> squares, std::size_t slack) {
  math::ExactExprs &x = c.exact;
  const XId zero = x.number(math::Rational(0));
  const XId one = x.number(math::Rational(1));
  const std::size_t values = std::size_t{1} << termWidth;
  std::vector<std::vector<XId>> thetas(termWidth);
  for (unsigned level = 0; level < termWidth; ++level) {
    thetas[level].assign((std::size_t{1} << levelWidth) << level, zero);
  }
  for (std::size_t v = 0; v < (std::size_t{1} << levelWidth); ++v) {
    std::vector<XId> state(values, zero);
    std::vector<XId> used;
    for (std::size_t k = 0; k < levelOf.size(); ++k) {
      if (levelOf[k] == v) {
        state[k] = x.sqrt(squares[k]);
        used.push_back(squares[k]);
      }
    }
    const XId rest = used.empty() ? one : x.sub(one, x.add(used));
    if (x.less(rest, zero) == math::Truth::yes) {
      return reportInternalError(
          c.queries.terms().here(), "preparing a block encoding's weights",
          math::internal_error(
              std::format("The Schur test's block weights must sum to at most 1, leaving {}", x.text(rest)))
              .error(),
          c.model.name());
    }
    state[slack] = x.is_zero(rest) == math::Truth::yes ? zero : x.sqrt(rest);
    std::expected<circuit::TableAngles, std::string> angles = circuit::tableStateAngles(x, termWidth, state);
    if (!angles.has_value()) {
      return mlir::emitError(c.queries.terms().here()) << "cannot prepare the blocks' weights: " << angles.error();
    }
    for (unsigned level = 0; level < termWidth; ++level) {
      std::ranges::copy(angles->levels[level], thetas[level].begin() + static_cast<std::ptrdiff_t>(v << level));
    }
  }
  return thetas;
}

void rotations(math::ExactExprs &x, const std::vector<std::vector<XId>> &thetas, bool inverse, Inventory &own) {
  for (const std::vector<XId> &level : thetas) {
    for (const XId angle : circuit::walshAngles(x, level)) {
      own.groups.push_back(GateGroup{
          .kind = GateKind::ry, .angle = inverse ? x.neg(angle) : angle, .count = x.number(math::Rational(1))});
    }
    own.groups.push_back(GateGroup{.kind = GateKind::x,
                                   .controls = 1,
                                   .count = x.number(math::Rational(static_cast<std::int64_t>(level.size()))),
                                   .cancels = true});
  }
}

} // namespace marble::select
