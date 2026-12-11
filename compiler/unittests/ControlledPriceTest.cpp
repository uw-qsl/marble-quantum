#include "Select/CostModel.h"
#include "Select/Inventory.h"
#include "marble/math/Context.h"
#include "marble/math/Formula.h"
#include "llvm/ADT/STLExtras.h"

#include <array>
#include <gtest/gtest.h>

namespace marble::select {
namespace {

TEST(ControlledPriceTest, TheJudgedCountsGrowWithinOneForm) {
  math::Context context;
  math::Formulas formulas;
  math::ExactExprs exact(context, formulas);
  const auto number = [&](int value) { return exact.number(math::Rational(value)); };
  const auto zero = number(0);
  const auto one = number(1);
  const auto angle = [&](int denominator) { return exact.quotient(exact.pi(), number(denominator)); };
  const std::array gates{GateKind::x,    GateKind::z,  GateKind::h,     GateKind::s,      GateKind::t,
                         GateKind::swap, GateKind::ry, GateKind::phase, GateKind::gphase, GateKind::andGate};
  const std::array folds{Fold::none, Fold::conjunction, Fold::child, Fold::around};
  for (const std::string_view modelName : {"t+r", "t@1/16", "clifford+t@1/16"}) {
    const auto model = CostModel::parse(modelName);
    ASSERT_TRUE(model);
    for (const auto gate : gates) {
      auto angles = llvm::SmallVector<std::optional<math::XId>, 6>{std::nullopt};
      if (gate == GateKind::ry || gate == GateKind::phase || gate == GateKind::gphase) {
        llvm::append_range(angles, std::array{zero, angle(1), angle(2), angle(4), angle(7)});
      }
      for (const auto fold : folds) {
        if (gate != GateKind::andGate && fold != Fold::none) {
          continue;
        }
        for (const auto gateAngle : angles) {
          for (unsigned own = 0; own < (gate == GateKind::andGate || gate == GateKind::gphase ? 1U : 3U); ++own) {
            for (const bool tolerant : {false, true}) {
              for (const bool cancels : {false, true}) {
                if (fold != Fold::none && cancels) {
                  continue;
                }
                const Inventory inventory{.groups = {{.kind = gate,
                                                      .controls = own,
                                                      .angle = gateAngle,
                                                      .count = one,
                                                      .cancels = cancels,
                                                      .fold = fold,
                                                      .tolerant = tolerant}},
                                          .width = number(4),
                                          .ancillas = one,
                                          .temporaries = one};
                CountMemo memo;
                const math::Names names;
                const auto registers = registersAt(exact, inventory, names, memo);
                ASSERT_TRUE(registers);
                math::OpenIntegers arithmetic(exact);
                const auto price = [&](unsigned extra, unsigned branches) {
                  const auto tally = tallyAt(exact, inventory, extra, branches, names, memo, model->countsCliffords());
                  EXPECT_TRUE(tally);
                  if (!tally) {
                    return std::array<math::Integer, 6>{};
                  }
                  const auto complete = withPeak(arithmetic, *tally, *registers);
                  const auto counts = countsOf(arithmetic, complete, *registers);
                  return std::array{model->cost(*counts.t.written(), *counts.r.written(), *counts.cliffords.written()),
                                    *counts.gates.written(),
                                    *counts.qubits.written(),
                                    *complete.peak.written(),
                                    *registers->width.written(),
                                    *registers->ancillas.written()};
                };
                for (unsigned extra = 0; extra < 5; ++extra) {
                  for (unsigned branches = 0; branches <= extra; ++branches) {
                    SCOPED_TRACE(::testing::Message() << modelName << ' ' << static_cast<unsigned>(gate) << ' '
                                                      << static_cast<unsigned>(fold) << ' ' << own << ' ' << tolerant
                                                      << ' ' << cancels << ' ' << extra << ' ' << branches);
                    const auto before = price(extra, branches);
                    for (const auto &after : {price(extra + 1, branches), price(extra + 1, branches + 1)}) {
                      for (std::size_t coord = 0; coord < before.size(); ++coord) {
                        EXPECT_LE(before[coord], after[coord]) << coord;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

} // namespace
} // namespace marble::select
