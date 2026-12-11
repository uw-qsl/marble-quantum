#include "marble/math/ExactExpr.h"

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "Cost.h"
#include "ExactAlgebraic.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::math {
namespace {

// Operand ids are ordered in their own arena. Restore that order after remapping in a fixed number of
// stable counting passes, one per byte of the id. Comparison sorting would cost superlinear work on wide nodes.
void orderOperands(std::span<XId> operands, std::vector<XId> &scratch) {
  if (std::ranges::is_sorted(operands)) {
    return;
  }
  constexpr unsigned kByteBits = std::numeric_limits<unsigned char>::digits;
  constexpr unsigned kRadix = 1U << kByteBits;
  scratch.resize(operands.size());
  const auto byte = [](XId id, unsigned shift) { return (id.value >> shift) & (kRadix - 1); };
  for (unsigned shift = 0; shift < std::numeric_limits<std::uint32_t>::digits; shift += kByteBits) {
    std::array<std::size_t, kRadix> offset{};
    for (const XId id : operands) {
      ++offset[byte(id, shift)];
    }
    std::size_t next = 0;
    for (std::size_t &count : offset) {
      next += std::exchange(count, next);
    }
    for (const XId id : operands) {
      scratch[offset[byte(id, shift)]++] = id;
    }
    std::ranges::copy(scratch, operands.begin());
  }
}

} // namespace

std::expected<XId, Error> ExactExprs::adopt(const ExactExprs &source, XId value) {
  if (&source == this) {
    return value;
  }
  if (!source.closed(value)) {
    return fail(ErrorCode::misuse, "the exact value reads a parameter, a const or a bound found at a size");
  }
  llvm::DenseMap<std::uint32_t, XId> made;
  std::vector<XId> scratch;
  using Frame = TraversalFrame<XId, std::expected<XId, Error>>;
  return Frame::run(value, [&](XId current) -> Frame {
    if (const auto known = made.find(current.value); known != made.end()) {
      co_return known->second;
    }
    const Node &written = source.node(current);
    MARBLE_CO_RETURN_IF_ERROR(ctx_.spend_ops(SaturatingCount(1) + SaturatingCount(written.args.size()),
                                             "an exact expression copied between arenas"));
    XId result;
    if (written.op == XOp::algebraic) {
      MARBLE_CO_ASSIGN_OR_RETURN(result, algebraic().adopt(source.algebraic(), written.leaf));
    } else {
      const auto bits = std::max(written.number.numerator_bits(), written.number.denominator_bits());
      if (bits > ctx_.budget().number_bits) {
        co_return over_resource("math.value-bits", knobName(Knob::number_bits), bits, ctx_.budget().number_bits,
                                "copying a number between exact expression arenas");
      }
      if (written.op == XOp::number || written.op == XOp::root) {
        MARBLE_CO_RETURN_IF_ERROR(
            ctx_.spend_ops(detail::built_ops(written.number), "the digits of an exact number copied between arenas"));
      }
      Node copy{.op = written.op, .number = written.number, .leaf = written.leaf};
      copy.args.reserve(written.args.size());
      for (const XId child : written.args) {
        MARBLE_CO_TRY(operand, (co_await child));
        copy.args.push_back(operand);
      }
      if (written.op == XOp::call) {
        const auto function = registered(source.functions_[written.leaf].name);
        if (!function.has_value()) {
          co_return fail(ErrorCode::misuse, "the exact value reads a function absent from the destination arena");
        }
        copy.leaf = *function;
      }
      if ((written.op == XOp::add && !source.shared_sum(current)) || written.op == XOp::mul || written.op == XOp::max) {
        auto operands = std::span<XId>(copy.args);
        if (!operands.empty() && node(operands.front()).op == XOp::number) {
          operands = operands.subspan(1);
        }
        orderOperands(operands, scratch);
      }
      result = make(std::move(copy));
    }
    if (const auto &error = ctx_.meter_refusal(); error.has_value()) {
      co_return std::unexpected(*error);
    }
    made.try_emplace(current.value, result);
    co_return result;
  });
}

} // namespace marble::math
