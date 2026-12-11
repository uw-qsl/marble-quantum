// The words route's runs (AnchoredRuns.h): which factors with no earlier-qubit sign make one pass of unary iteration,
// and the passes they make (the rules are AnchoredWords.cpp's).

#include <algorithm>
#include <map>
#include <ranges>

#include "Construct/AnchoredRuns.h"
#include "marble/math/Sorting.h"

namespace marble::construct {

using circuit::Mono;

namespace {

// The run search over the pieces [from, to), none with an earlier-qubit sign, linear in them. From a start k, a run [k,
// end) makes one pass reading the registers as they are where its pieces' index sets nest, their sizes rise then fall,
// and a piece's digits are the run's whole index set (its cover). The first two hold for every part of a run that has
// them, so the pieces that keep them from k form a window [k, V(k)) whose end only moves forward as the start does.
// Inside it the sets form a chain, so the run's index set is its largest: it grows at most once per index (its levels),
// each level running from the first piece of that size to the first larger one, and the longest run is the end of the
// highest level with a cover in it, its first. Tables of the next larger piece and of the next cover of each size
// answer each level at once; each piece's sets are read once.
class RunSearch {
public:
  RunSearch(const std::vector<WordPiece> &fs, std::size_t from, std::size_t to, std::size_t *visited)
      : n_(to - from), visited_(visited) {
    std::size_t widest = 0;
    for (std::size_t k = 0; k < n_; ++k) {
      look();
      reads_.push_back(readSlots(fs[from + k].anchor));
      const std::vector<std::size_t> own = digitSlots(fs[from + k].anchor);
      covers_.push_back(IndexSet(own.begin(), own.end()) == reads_.back());
      widest = std::max(widest, reads_.back().size());
      falls_.push_back((k > 0 && reads_[k].size() < reads_[k - 1].size() ? 1 : 0) + (k > 0 ? falls_[k - 1] : 0));
    }
    larger_.assign(n_ + 1, std::vector<std::size_t>(widest + 1, n_));
    coverOf_.assign(n_ + 1, std::vector<std::size_t>(widest + 1, n_));
    for (std::size_t k = n_; k-- > 0;) {
      for (std::size_t size = 0; size <= widest; ++size) {
        larger_[k][size] = reads_[k].size() > size ? k : larger_[k + 1][size];
        coverOf_[k][size] = covers_[k] && reads_[k].size() == size ? k : coverOf_[k + 1][size];
      }
    }
  }

  // The end of the longest run from `k` (an offset in [from, to), the starts increasing) and its cover; `k` where
  // there is none. As offsets from `from`.
  std::pair<std::size_t, std::size_t> run(std::size_t k) {
    for (; begin_ < k; ++begin_) { // the pieces before the start leave the window
      if (begin_ < end_ && --window_[reads_[begin_]] == 0) {
        window_.erase(reads_[begin_]);
      }
    }
    end_ = std::max(end_, k);
    for (; end_ < n_; ++end_) { // the window grows while its pieces nest and rise then fall
      look();
      const IndexSet &r = reads_[end_];
      const bool nests = std::ranges::all_of(window_, [&](const auto &entry) {
        return std::ranges::includes(r, entry.first) || std::ranges::includes(entry.first, r);
      });
      const bool fell = end_ > k + 1 && falls_[end_ - 1] > falls_[k];
      if (!nests || (end_ > k && r.size() > reads_[end_ - 1].size() && fell)) {
        break;
      }
      ++window_[r];
    }
    std::pair<std::size_t, std::size_t> out{k, k};
    for (std::size_t at = k; at < end_;) { // the levels: the run's index set at its size from `at` on
      look();
      const std::size_t size = reads_[at].size();
      const std::size_t next = std::min(larger_[at][size], end_);
      if (coverOf_[at][size] < next) {
        out = {next, coverOf_[at][size]};
      }
      at = next;
    }
    return out;
  }

private:
  void look() {
    if (visited_ != nullptr) {
      ++*visited_;
    }
  }

  std::size_t n_;
  std::size_t *visited_;
  std::vector<IndexSet> reads_;
  std::vector<bool> covers_;                      // the piece's digits are its index set
  std::vector<std::size_t> falls_;                // the pieces up to each whose set is smaller than the one before
  std::vector<std::vector<std::size_t>> larger_;  // the first piece from k whose set is larger than a size
  std::vector<std::vector<std::size_t>> coverOf_; // the first cover from k of a size
  std::size_t begin_ = 0;
  std::size_t end_ = 0;
  std::map<IndexSet, std::size_t> window_; // the window's sets, a chain, with their pieces
};

// The pass of [from, to) reading the registers as they are: its order the cover's digits, those of the smaller index
// sets first; each gate at the depth of its qubit's indices, after the deeper ones where it follows the last full one.
FusedPlan nestedPass(const std::vector<WordPiece> &fs, std::size_t from, std::size_t to, std::size_t cover) {
  std::vector<IndexSet> reads;
  for (std::size_t k = from; k < to; ++k) {
    reads.push_back(readSlots(fs[k].anchor));
  }
  std::vector<IndexSet> nested = reads;
  marble::sort(nested, {}, &IndexSet::size);
  FusedPlan out{.slots = {}, .held = {}, .ops = {}, .shifts = {}, .inPlace = true};
  for (const IndexSet &set : nested) {
    for (const std::size_t s : digitSlots(fs[cover].anchor)) {
      if (set.contains(s) && !std::ranges::contains(out.slots, s)) {
        out.slots.push_back(s);
      }
    }
  }
  std::size_t last = 0;
  for (std::size_t k = 0; k < reads.size(); ++k) {
    last = reads[k].size() == out.slots.size() ? k : last;
  }
  for (std::size_t k = 0; k < reads.size(); ++k) {
    for (const Mono g : fs[from + k].gates) {
      out.ops.push_back(FusedPlan::Op{.anchor = fs[from + k].anchor,
                                      .gate = g,
                                      .depth = reads[k].size(),
                                      .after = reads[k].size() < out.slots.size() && k > last});
    }
  }
  // the levels: each depth ends a run of slots whose order is free (ShiftTracker::hold orders them)
  out.levels.push_back(out.slots.size());
  for (const IndexSet &set : nested) {
    out.levels.push_back(set.size());
  }
  marble::sort(out.levels);
  out.levels.erase(std::ranges::unique(out.levels).begin(), out.levels.end());
  return out;
}

// The pass of [from, to) of one anchor's digits, its registers shifted to them: every gate at the full depth.
FusedPlan shiftedPass(const std::vector<WordPiece> &fs, std::size_t from, std::size_t to) {
  FusedPlan out{.slots = digitSlots(fs[from].anchor), .held = {}, .ops = {}, .shifts = {}, .inPlace = false};
  for (std::size_t k = from; k < to; ++k) {
    for (const Mono g : fs[k].gates) {
      out.ops.push_back(FusedPlan::Op{.anchor = fs[k].anchor, .gate = g, .depth = out.slots.size(), .after = false});
    }
  }
  return out;
}

} // namespace

void passes(const std::vector<WordPiece> &fs, std::size_t from, std::size_t to, std::vector<StepPlan> &steps,
            std::size_t *visited) {
  RunSearch search(fs, from, to, visited);
  for (std::size_t k = from; k < to;) {
    const auto [end, cover] = search.run(k - from);
    if (end > k - from) {
      steps.emplace_back(nestedPass(fs, k, from + end, from + cover));
      k = from + end;
      continue;
    }
    // a table read at an index the digits do not read: the registers shifted to the digits, for every next piece of
    // the same digits too
    std::size_t same = k + 1;
    while (same < to && fs[same].anchor.digits == fs[k].anchor.digits) {
      ++same;
    }
    steps.emplace_back(shiftedPass(fs, k, same));
    k = same;
  }
}

} // namespace marble::construct
