// The swaps that move a Kronecker product's factors' registers onto the caller's qubits (kronSwaps, Combinators.h):
// at two factors in closed form, otherwise one swap per moved position less one per closed orbit of the induced
// permutation, its cycles counted on intervals (RegisterCycles).

#include "Combinators.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <list>
#include <numeric>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::select {
namespace {

struct RegisterRange {
  std::uint64_t position;
  std::uint64_t label;
  std::uint64_t length;
  bool artificial = false;
};

// Complete the partial permutation by joining its omitted domain and range intervals. A cycle using an artificial
// interval was a path in the original partial permutation; only cycles with all their original edges save a swap.
class RegisterCycles {
public:
  RegisterCycles(llvm::ArrayRef<RegisterRange> ranges, std::uint64_t rows, std::uint64_t columns, std::uint64_t &work)
      : ranges_(ranges.begin(), ranges.end()), work_(work) {
    llvm::SmallVector<std::size_t> domain, labels, original, spares;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
      ++work_;
      domain.push_back(i);
      (ranges[i].label < columns ? original : spares).push_back(i);
    }
    const auto positionLess = [&](std::size_t a, std::size_t b) { return ranges_[a].position < ranges_[b].position; };
    const auto labelLess = [&](std::size_t a, std::size_t b) { return ranges_[a].label < ranges_[b].label; };
    std::ranges::merge(original, spares, std::back_inserter(labels), labelLess); // check_names: allow (numbers)
    const auto domainGaps = gaps(domain, rows, &RegisterRange::position);
    const auto labelGaps = gaps(labels, rows, &RegisterRange::label);
    llvm::SmallVector<std::size_t> artificial;
    std::size_t from = 0;
    std::size_t to = 0;
    std::uint64_t usedFrom = 0;
    std::uint64_t usedTo = 0;
    while (from < domainGaps.size()) {
      ++work_;
      const auto &[position, length] = domainGaps[from];
      const auto &[label, available] = labelGaps[to];
      const std::uint64_t width = std::min(length - usedFrom, available - usedTo);
      artificial.push_back(ranges_.size());
      ranges_.push_back(
          {.position = position + usedFrom, .label = label + usedTo, .length = width, .artificial = true});
      usedFrom += width;
      usedTo += width;
      if (usedFrom == length) {
        ++from;
        usedFrom = 0;
      }
      if (usedTo == available) {
        ++to;
        usedTo = 0;
      }
    }
    std::ranges::merge(domain, artificial, std::back_inserter(top_), positionLess); // check_names: allow (numbers)
    std::ranges::merge(labels, artificial, std::back_inserter(bottom_), labelLess); // check_names: allow (numbers)
    upper_ = positions(top_);
    lower_ = positions(bottom_);
  }

  // It holds iterators into its own lists, which a copy or a move would leave pointing into the original.
  RegisterCycles(const RegisterCycles &) = delete;
  RegisterCycles &operator=(const RegisterCycles &) = delete;
  RegisterCycles(RegisterCycles &&) = delete;
  RegisterCycles &operator=(RegisterCycles &&) = delete;
  ~RegisterCycles() = default;

  std::uint64_t count() {
    std::uint64_t cycles = 0;
    while (!top_.empty()) {
      ++work_;
      const auto a = top_.back();
      const auto b = bottom_.back();
      if (a == b) {
        cycles += ranges_[a].artificial ? 0 : ranges_[a].length;
        top_.pop_back();
        bottom_.pop_back();
      } else if (ranges_[a].length == ranges_[b].length) {
        // Both suffixes disappear. The input of b now reaches the output of a, through the removed suffix.
        ranges_[b].artificial |= ranges_[a].artificial;
        *lower_[a] = b;
        lower_[b] = lower_[a];
        top_.pop_back();
        bottom_.pop_back();
      } else if (ranges_[a].length > ranges_[b].length) {
        advance(a, bottom_, lower_);
      } else {
        advance(b, top_, upper_);
      }
    }
    return cycles;
  }

private:
  // Stable list positions let an interval's suffix be spliced in place without touching intervening ranges.
  using Order = std::list<std::size_t>;
  using Positions = llvm::SmallVector<Order::iterator>;

  llvm::SmallVector<std::pair<std::uint64_t, std::uint64_t>>
  gaps(llvm::ArrayRef<std::size_t> order, std::uint64_t width, std::uint64_t RegisterRange::*coordinate) {
    llvm::SmallVector<std::pair<std::uint64_t, std::uint64_t>> out;
    std::uint64_t end = 0;
    for (const auto i : order) {
      ++work_;
      const auto &range = ranges_[i];
      const auto start = range.*coordinate;
      if (start > end) {
        out.emplace_back(end, start - end);
      }
      end = start + range.length;
    }
    if (width > end) {
      out.emplace_back(end, width - end);
    }
    return out;
  }

  Positions positions(Order &order) {
    Positions out(ranges_.size());
    for (auto at = order.begin(); at != order.end(); ++at) {
      ++work_;
      out[*at] = at;
    }
    return out;
  }

  // Induce the permutation on the shorter prefix. Removing a suffix of the winning interval composes it with the
  // opposite last interval, retaining the cycle count. A full rotation of the opposite suffix leaves its order the
  // same, so divide out all such rotations in one step (the subtraction form of Euclid's algorithm).
  void advance(std::size_t winner, Order &opposite, const Positions &where) {
    auto &range = ranges_[winner];
    const auto after = std::next(where[winner]);
    auto start = opposite.end();
    std::uint64_t moved = 0;
    while (start != after) {
      ++work_;
      const auto previous = std::prev(start);
      auto &other = ranges_[*previous];
      if (other.length >= range.length - moved) {
        break;
      }
      other.artificial |= range.artificial;
      moved += other.length;
      start = previous;
    }
    if (start == after) {
      range.length -= ((range.length - 1) / moved) * moved;
    } else {
      range.length -= moved;
      opposite.splice(after, opposite, start, opposite.end());
    }
  }

  llvm::SmallVector<RegisterRange> ranges_;
  std::uint64_t &work_;
  Order top_;
  Order bottom_;
  Positions upper_;
  Positions lower_;
};

} // namespace

std::uint64_t kronSwaps(llvm::ArrayRef<std::pair<std::uint64_t, std::uint64_t>> widths, std::uint64_t &work) {
  // Lowest factor first, as Lower.cpp lays out the input and output.
  if (widths.size() == 2) {
    ++work;
    const auto [highIn, highOut] = widths.front();
    const auto [lowIn, lowOut] = widths.back();
    if (lowOut <= lowIn) {
      // The surviving bits of the low factor stay put. Every bit of the high factor
      // shifts up in label order by at least the difference.
      return lowOut == lowIn ? 0 : highOut;
    }
    const std::uint64_t extra = lowOut - lowIn;
    const std::uint64_t removed = highIn - std::min(highIn, highOut);
    const std::uint64_t orbits = std::gcd(extra, highIn);
    // The growing factor's extra bits rotate past the high input. A shortened high
    // output truncates the rotation. Its removed suffix hits one orbit per residue
    // modulo the gcd, until it hits them all.
    return extra + std::min(highIn, highOut) - (orbits - std::min(orbits, removed));
  }

  std::uint64_t columns = 0;
  std::uint64_t rows = 0;
  for (const auto &[columnsWidth, rowsWidth] : widths) {
    columns += columnsWidth;
    rows += rowsWidth;
  }
  // Each factor supplies at most two ranges: the input bits it keeps, then the
  // spare bits it takes. Their labels increase in order from the total input width.
  llvm::SmallVector<RegisterRange> ranges;
  std::uint64_t position = 0;
  std::uint64_t low = 0;
  std::uint64_t spare = columns;
  std::uint64_t swaps = 0;
  bool increases = false;
  bool decreases = false;
  const auto keep = [&](std::uint64_t label, std::uint64_t length) {
    if (length == 0) {
      return;
    }
    ++work;
    if (label != position) {
      swaps += length;
      const auto inside = label < rows ? std::min(length, rows - label) : 0;
      if (inside != 0) {
        increases |= label > position;
        decreases |= label < position;
        ranges.push_back({.position = position, .label = label, .length = inside});
      }
    }
    position += length;
  };
  for (const auto &[input, output] : llvm::reverse(widths)) {
    const auto shared = std::min(input, output);
    keep(low, shared);
    keep(spare, output - shared);
    low += input;
    spare += output - shared;
  }
  if (!increases || !decreases) {
    return swaps;
  }
  // Each path needs one swap per moved position. Each closed orbit needs one fewer.
  return swaps - RegisterCycles(ranges, rows, columns, work).count();
}

} // namespace marble::select
