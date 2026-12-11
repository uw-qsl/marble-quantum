#include "Construct/CircuitPlacement.h"

#include <format>

#include "Circuit/ComparisonBits.h"
#include "Construct/Diagonal.h"
#include "Construct/Registers.h"
#include "Normalize/IntervalPartitions.h"
#include "marble/Circuit/Predicate.h"
#include "llvm/ADT/StringExtras.h"

namespace marble::normalize::declaration {

std::shared_ptr<const DeclarationReading::PartitionReading> DeclarationReading::intervalPartitions(Term term) {
  if (const auto known = partitionProducts_.find(term.position); known != partitionProducts_.end())
    return known->second;
  const auto save = [&](std::shared_ptr<const PartitionReading> result) {
    partitionProducts_.try_emplace(term.position, result);
    return result;
  };
  const auto *weight = weightFactors(operands(term).front());
  if (!weight || weight->reading.empty())
    return save(nullptr);
  const auto &entry = scope_.entry();
  const auto extents = scope_.answer(scope_.queries.extents(entry.type.getRows()));
  if (!extents || extents->size() != 1)
    return save(nullptr);
  auto product =
      scope_.answer(normalize::readIntervalPartitions(scope_.queries, entry, scope_.env, weight->reading, true));
  if (!product || !*product)
    return save(nullptr);
  math::order_interval_partitions(scope_.queries.context(), **product);
  auto scaled = math::scale_interval_partitions(exact_, extents->front(), **product);
  const auto bound = scope_.answer(scope_.queries.answered(math::interval_partition_maximum(exact_, scaled)));
  if (!bound)
    return save(nullptr);
  return save(std::make_shared<PartitionReading>(PartitionReading{.partitions = std::move(scaled), .maximum = *bound}));
}

} // namespace marble::normalize::declaration

namespace marble::construct::declaration {
namespace {

using math::Integer;
using math::Rational;
using math::XId;

// Count the actual comparison ladder at a fitted threshold, before its result is used.
// Grouping the symbolic totals keeps a large extent expression from being copied for every cut.
struct IntervalComparisonCounts {
  Integer comparisons;
  Integer andPairs;
  Integer bitFlips;
  Integer scratch;
};

std::expected<IntervalComparisonCounts, math::Error> comparisonCounts(std::span<const Integer> args,
                                                                      const math::Context &context) {
  const auto charge = context.spend_ops(math::SaturatingCount(args.size()), "pricing interval comparisons");
  if (!charge) {
    return std::unexpected(charge.error());
  }
  IntervalComparisonCounts counts;
  const auto &extent = args.front();
  const auto width = math::register_width(extent);
  llvm::DenseMap<std::uint64_t, llvm::SmallVector<const Integer *, 1>> distinct;
  for (const auto &cut : args.subspan(1)) {
    if (cut.sign() <= 0 || cut >= extent) {
      continue;
    }
    auto &sameHash = distinct[cut.hash()];
    if (llvm::any_of(sameHash, [&](const Integer *known) { return *known == cut; })) {
      continue;
    }
    sameHash.push_back(&cut);
    const auto comparison = circuit::comparisonBits(width, cut);
    if (!comparison) {
      return math::internal_error("The interval threshold must fit its positive extent");
    }
    const auto ands = static_cast<std::int64_t>(comparison->combinations);
    counts.comparisons += 1;
    counts.andPairs += ands;
    counts.bitFlips += 2 * static_cast<std::int64_t>(comparison->invertedCombinations);
    counts.scratch = std::max(counts.scratch, Integer(ands));
  }
  return counts;
}

std::string comparisonArguments(std::span<const std::string> arguments) {
  return std::format("extent={}, cuts=[{}]", arguments.front(),
                     llvm::join(arguments.begin() + 1, arguments.end(), ", "));
}

template <auto Member>
std::expected<XId, math::Error> countIn(math::ExactExprs &exact, std::string name, llvm::ArrayRef<XId> arguments) {
  const auto function = exact.function(
      std::move(name),
      [](std::span<const Integer> values,
         const math::Context &context) -> std::expected<std::optional<Integer>, math::Error> {
        auto counts = comparisonCounts(values, context);
        if (!counts) {
          return std::unexpected(counts.error());
        }
        return std::move((*counts).*Member);
      },
      math::Growth::polylog, comparisonArguments);
  return exact.call(function, arguments);
}

} // namespace

void Circuit::recordThresholdRotations(
    Axis axis, std::shared_ptr<const normalize::declaration::DeclarationReading::PartitionReading> plan) {
  // Every distinct cut inside the coordinate can require one rotation and one comparison.
  // At the target, equal successive angles need neither.
  llvm::SmallVector<XId> cuts{plan->partitions.arguments.front()};
  constexpr std::size_t valuesPerPartition = 3; // cut, weight below, weight at or above
  for (std::size_t index = 1; index < plan->partitions.arguments.size(); index += valuesPerPartition)
    cuts.push_back(plan->partitions.arguments[index]);
  using Counts = IntervalComparisonCounts;
  const auto count = [&]<auto Member>(std::string reason) {
    return scope_->answer(scope_->queries.answered(countIn<Member>(exact_, std::move(reason), cuts)));
  };
  const auto comparisons = count.template operator()<&Counts::comparisons>("interval product comparisons");
  const auto ands = count.template operator()<&Counts::andPairs>("interval product AND gates");
  const auto flips = count.template operator()<&Counts::bitFlips>("interval product X gates");
  const auto scratch = count.template operator()<&Counts::scratch>("interval product scratch qubits");
  if (!comparisons || !ands || !flips || !scratch)
    return;
  const SequenceView view{.node = sequenceNodes_.size()};
  sequenceNodes_.push_back({.contents = ThresholdRotations{.axis = axis,
                                                           .plan = std::move(plan),
                                                           .comparisons = *comparisons,
                                                           .ands = *ands,
                                                           .flips = *flips,
                                                           .scratch = *scratch},
                            .reversible = false});
  appendSequence(view);
}

void Circuit::countThresholdRotations(const ThresholdRotations &plan, XId copies) {
  const auto append = [&](select::GateGroup group) {
    group.count = multiplyUnlessOne(exact_, group.count, copies);
    select::append(exact_, inventory_, group);
  };
  append({.kind = select::GateKind::ry, .count = integer(1), .unclassified = true});
  append({.kind = select::GateKind::andGate, .count = plan.ands, .cancels = true});
  append({.kind = select::GateKind::x, .count = plan.flips, .cancels = true});
  append({.kind = select::GateKind::ry, .controls = 1, .count = plan.comparisons, .unclassified = true});
  boundsCounts_ = true;
}

void Circuit::writeThresholdRotations(const ThresholdRotations &plan) {
  auto &lower = *lower_;
  llvm::SmallVector<Integer> arguments;
  for (const XId argument : plan.plan->partitions.arguments) {
    auto value = exact_.count(argument, lower.names);
    if (!value) {
      failed_ = mlir::failed(lower.declineOrReportFault("lowering an interval product",
                                                        "cannot lower an interval product", value.error()));
      return;
    }
    arguments.push_back(*std::move(value));
  }
  const auto values = math::interval_partition_values(arguments, lower.queries.context());
  if (!values) {
    failed_ = mlir::failed(
        lower.declineOrReportFault("lowering an interval product", "cannot lower an interval product", values.error()));
    return;
  }
  const auto angleOf = [&](const Integer &value) {
    const auto normalized = values->maximum.is_zero() ? Rational(0) : *Rational::fraction(value, values->maximum);
    return exact_.mul(integer(2), exact_.acos(exact_.number(normalized)));
  };
  auto &builder = lower.builder;
  const auto &data = registers_[coordinateRegister(plan.axis)].qubits;
  const auto flag = builder.alloc(1);
  const circuit::Qubit target{.reg = flag, .bit = 0};
  auto previous = angleOf(values->first);
  builder.ry(target, previous);
  for (const auto &[cut, value] : values->changes) {
    const auto angle = angleOf(value);
    if (angle != previous)
      circuit::withAtLeast(builder, data, cut, [&](circuit::Control predicate) {
        builder.ry(target, exact_.sub(angle, previous), {predicate});
      });
    previous = angle;
  }
  builder.postselect(flag);
}

} // namespace marble::construct::declaration
