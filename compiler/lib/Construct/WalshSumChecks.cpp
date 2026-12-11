// The side conditions of a Walsh-sum group: every window its forms read must lie inside the register at every size,
// so the highest bit any member of the family reads is decided to be one of the register's.

#include "Construct/WalshSumGroups.h"
#include "marble/Support/Check.h"

namespace marble::construct {

using math::PolyId;

mlir::FailureOr<bool> WalshChecker::atLeast(PolyId p, std::int64_t c) {
  std::optional<PolyId> gap = cx_.queries.answered(ctx_.sub(p, number(c)));
  if (!gap) {
    return mlir::failure();
  }
  return cx_.queries.decidedNonnegative(comp_, env_, *gap);
}

mlir::FailureOr<bool> WalshChecker::inside(PolyId last) {
  const std::vector<PolyId> shifted{number(1), last};
  std::optional<PolyId> power = cx_.queries.answered(ctx_.opaque(math::OpaqueOp::shl, shifted));
  if (!power) {
    return mlir::failure();
  }
  std::optional<PolyId> gap = cx_.queries.answered(ctx_.sub(rows_, *power));
  if (!gap) {
    return mlir::failure();
  }
  return atLeast(*gap, 1);
}

// The highest bit a form reads over the family: the last window's end, or the modulus − 1; nullopt where it is not
// decided to start at 0 or above with a step of at least 0, or to be one bit wide (a modulus).
mlir::FailureOr<std::optional<PolyId>> WalshChecker::lastBit(const ReadForm &f, PolyId extent) {
  using Out = std::optional<PolyId>;
  mlir::FailureOr<bool> from = atLeast(f.start, 0);
  mlir::FailureOr<bool> up = atLeast(f.step, 0);
  mlir::FailureOr<bool> long_ = atLeast(f.n, 1);
  mlir::FailureOr<bool> some = f.modulus ? atLeast(*f.modulus, 1) : mlir::FailureOr<bool>(true);
  if (mlir::failed(from) || mlir::failed(up) || mlir::failed(long_) || mlir::failed(some)) {
    return mlir::failure();
  }
  if (!*from || !*up || !*long_ || !*some) {
    return Out();
  }
  if (f.modulus) { // one bit, below the modulus
    return is(f.n, 1) ? Out(cx_.queries.answered(ctx_.sub(*f.modulus, number(1)))) : Out();
  }
  // start + step·(extent − 1) + n − 1
  const std::vector<PolyId> rest{f.start, f.n, number(-1)};
  std::optional<PolyId> lastK = cx_.queries.answered(ctx_.sub(extent, number(1)));
  std::optional<PolyId> moved = lastK ? cx_.queries.answered(ctx_.mul(f.step, *lastK)) : std::optional<PolyId>();
  std::optional<PolyId> tail = cx_.queries.answered(ctx_.sum(rest));
  if (!moved || !tail) {
    return mlir::failure();
  }
  return Out(cx_.queries.answered(ctx_.add(*moved, *tail)));
}

mlir::FailureOr<std::optional<SignProduct>> WalshChecker::group(const Mono &m) {
  using Out = std::optional<SignProduct>;
  math::ExactExprs &x = cx_.exact;
  const PolyId extent = m.extent ? *m.extent : number(1);
  MARBLE_CHECK(some, atLeast(extent, 1));
  if (!*some) {
    return Out();
  }
  SignProduct out{.coef = m.coef, .extent = x.size(extent), .forms = {}};
  for (const ReadForm &f : m.forms) {
    MARBLE_CHECK(last, lastBit(f, extent));
    if (!last->has_value()) {
      return Out();
    }
    MARBLE_CHECK(held, inside(**last));
    if (!*held) {
      return Out();
    }
    SignWindowPosition pos{.start = x.size(f.start), .step = x.size(f.step), .modulus = std::nullopt};
    if (f.modulus) {
      pos.modulus = x.size(*f.modulus);
    }
    out.forms.push_back(SignWindow{.c0 = f.c0, .u = f.u, .n = x.size(f.n), .doubling = f.doubling, .pos = pos});
  }
  return Out(std::move(out));
}

} // namespace marble::construct
