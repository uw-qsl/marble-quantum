#include "marble/math/IntervalPartitionValues.h"

#include <format>

namespace marble::math {

std::expected<IntervalValues, Error> interval_partition_values(std::span<const Integer> args, const Context &context) {
  struct Partition {
    const Integer *cut;
    const Integer *below;
    const Integer *above;
  };
  const auto charged = context.spend_ops(SaturatingCount(args.size()), "reading an interval product");
  if (!charged) {
    return std::unexpected(charged.error());
  }
  IntervalValues result;
  const Integer &extent = args.front();
  llvm::SmallVector<Partition> inside;
  Integer nonzeroProduct(1);
  std::size_t zeros = 0;
  const auto multiplyIn = [&](const Integer &weight) {
    if (weight.is_zero()) {
      ++zeros;
    } else {
      nonzeroProduct *= weight;
    }
  };
  std::uint64_t bits = 0;
  for (std::size_t factor = 1; factor < args.size(); factor += 3) {
    const auto &[cut, below, above] = std::tie(args[factor], args[factor + 1], args[factor + 2]);
    multiplyIn(cut.sign() <= 0 ? above : below);
    if (cut.sign() > 0 && cut < extent) {
      inside.push_back({.cut = &cut, .below = &below, .above = &above});
      bits = std::max(bits, cut.bits());
    }
  }
  if (!std::ranges::is_sorted(inside, {}, [](const Partition &factor) -> const Integer & { return *factor.cut; })) {
    // Radix sort the cuts within the extent. Its work is linear in their count times the input's bit width.
    llvm::SmallVector<Partition> ordered(inside.size());
    for (std::uint64_t bit = 0; bit < bits; ++bit) {
      const auto charge = context.spend_ops(SaturatingCount(inside.size()), "ordering interval cuts");
      if (!charge) {
        return std::unexpected(charge.error());
      }
      auto out = ordered.begin();
      for (const bool set : {false, true}) {
        for (const auto &factor : inside) {
          if (math::bit(*factor.cut, bit) == set) {
            *out++ = factor;
          }
        }
      }
      inside.swap(ordered);
    }
  }
  result.first = zeros == 0 ? nonzeroProduct : Integer(0);
  result.maximum = abs(result.first);
  for (auto at = inside.begin(); at != inside.end();) {
    const Integer &cut = *at->cut;
    do {
      const auto &[threshold, below, above] = *at;
      if (below->is_zero()) {
        --zeros;
      } else {
        nonzeroProduct = divexact(nonzeroProduct, *below);
      }
      multiplyIn(*above);
      ++at;
    } while (at != inside.end() && *at->cut == cut);
    Integer value = zeros == 0 ? nonzeroProduct : Integer(0);
    result.maximum = std::max(result.maximum, abs(value));
    result.changes.emplace_back(cut, std::move(value));
  }
  return result;
}

ScaledPartitions scale_interval_partitions(ExactExprs &exact, PolyId extent, const IntervalPartitionProduct &product) {
  ScaledPartitions scaled;
  scaled.arguments.push_back(exact.size(extent));
  llvm::SmallVector<XId> denominators;
  for (const auto &part : product.partitions) {
    const Integer denominator = lcm(part.below.denominator(), part.at_or_above.denominator());
    const auto integerWeight = [&](const Rational &weight) {
      return exact.number(Rational(weight.numerator() * divexact(denominator, weight.denominator())));
    };
    scaled.arguments.append({exact.size(part.cut), integerWeight(part.below), integerWeight(part.at_or_above)});
    denominators.push_back(exact.number(*Rational::fraction(Integer(1), denominator)));
  }
  scaled.scale = exact.mul(denominators);
  return scaled;
}

std::expected<XId, Error> interval_partition_maximum(ExactExprs &exact, const ScaledPartitions &partitions) {
  const auto maximum = exact.function(
      "interval product maximum",
      [](std::span<const Integer> args, const Context &context) -> std::expected<std::optional<Integer>, Error> {
        auto values = interval_partition_values(args, context);
        if (!values) {
          return std::unexpected(values.error());
        }
        return std::move(values->maximum);
      },
      Growth::constant, interval_partition_arguments);
  const auto bound = exact.call(maximum, partitions.arguments);
  if (!bound) {
    return std::unexpected(bound.error());
  }
  return exact.mul(partitions.scale, *bound);
}

std::expected<XId, Error> interval_partition_squared_sum(ExactExprs &exact, PolyId extent,
                                                         const IntervalPartitionProduct &product) {
  const auto scaled = scale_interval_partitions(exact, extent, product);
  const auto sum = exact.function(
      "interval product squared sum",
      [](std::span<const Integer> args, const Context &context) -> std::expected<std::optional<Integer>, Error> {
        const auto values = interval_partition_values(args, context);
        if (!values) {
          return std::unexpected(values.error());
        }
        Integer total;
        Integer start;
        const Integer *weight = &values->first;
        for (const auto &[cut, after] : values->changes) {
          total += (cut - start) * *weight * *weight;
          start = cut;
          weight = &after;
        }
        total += (args.front() - start) * *weight * *weight;
        return total;
      },
      Growth::uncertified, interval_partition_arguments);
  const auto squared = exact.call(sum, scaled.arguments);
  if (!squared) {
    return std::unexpected(squared.error());
  }
  return exact.mul(std::array{*squared, scaled.scale, scaled.scale});
}

std::string interval_partition_arguments(std::span<const std::string> arguments) {
  std::string text = std::format("extent={}, partitions=[", arguments.front());
  for (std::size_t i = 1; i < arguments.size(); i += 3) {
    if (i != 1) {
      text += ", ";
    }
    text += std::format("(cut={}, below={}, at or above={})", arguments[i], arguments[i + 1], arguments[i + 2]);
  }
  return text + "]";
}

} // namespace marble::math
