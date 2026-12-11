#pragma once

#include <bit>

#include "Construct/Construction.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/math/BudgetCuts.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::construct {

struct FixedVectorAngles {
  std::vector<math::XId> values;
  circuit::TableAngles angles;
};

inline math::SaturatingCount statePreparationOps(std::uint64_t codes) {
  // An exact evaluation for each tree angle (2 atan2) and each norm of an internal child.
  return codes == 1 ? math::SaturatingCount(0) : (math::SaturatingCount(codes - 1) + (codes - 2)) * math::kStepOps;
}

class FixedVectorAngleCache {
public:
  [[nodiscard]] bool hasPreparationFor(std::uint64_t codes) const { return preparedWidths_ & codes; }

  std::expected<std::shared_ptr<const FixedVectorAngles>, std::string> prepare(math::ExactExprs &x,
                                                                               std::vector<math::XId> values) {
    if (const auto found = preparations_.find(values); found != preparations_.end()) {
      return found->second;
    }
    // The qubits that hold the table's codes: a table of any length is a state on them, 0 at the codes past its end.
    const auto width = values.empty() ? 0U : static_cast<unsigned>(std::bit_width(values.size() - 1));
    if (const auto charged =
            x.context().spend_ops(statePreparationOps(std::uint64_t{1} << width), "preparing a rank-one table");
        !charged) {
      return std::unexpected(charged.error().message);
    }
    const math::BudgetCuts cuts(x.context());
    auto angles = circuit::tableStateAngles(x, width, values);
    if (!angles) {
      return std::unexpected(std::move(angles).error());
    }
    auto prepared = std::make_shared<const FixedVectorAngles>(std::move(values), *std::move(angles));
    if (!cuts.seen()) {
      preparations_.try_emplace(llvm::ArrayRef(prepared->values), prepared);
      preparedWidths_ |= std::uint64_t{1} << width;
    }
    return prepared;
  }

private:
  std::uint64_t preparedWidths_ = 0; // each (power-of-two) code count marks a register width
  // A key borrows the immutable values from its entry. Equal tables can occur in different classes.
  llvm::DenseMap<llvm::ArrayRef<math::XId>, std::shared_ptr<const FixedVectorAngles>> preparations_;
};

} // namespace marble::construct
