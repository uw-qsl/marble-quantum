#pragma once

// Symbolic answers shared by the sizes of one compiled family. A hit needs no work on the reader's meter.
// A cut during a miss leaves the question open for the next size with room.

#include <cassert>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "marble/math/Budget.h"
#include "marble/math/BudgetCuts.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace marble::certify {

// The operations of one look-up or insertion of an id in a table, a sixteenth of a step: the unit a walk that no
// arithmetic charges pays per item it reads (every loop costs something).
inline constexpr std::uint64_t kLookupOps = math::kStepOps / 16;

template <class Key, class Value> class SharedAnswers {
public:
  explicit SharedAnswers(const math::Context &ctx) : ctx_(ctx) {}

  // The making of the answer for one key: the key marked as being made (a recursive read of it has no answer yet), and
  // the cuts since it began watched, so that keep() keeps only an answer no cut made. A walker on the shared frames
  // holds one while its child makes the answer; makings nest, the latest begun ending first.
  class Making {
  public:
    Making(SharedAnswers &answers, Key key) : answers_(answers), key_(std::move(key)), cuts_(answers.ctx_) {
      answers_.making_.insert(key_);
      answers_.underWay_.push_back(this);
    }
    Making(const Making &) = delete;
    Making &operator=(const Making &) = delete;
    Making(Making &&) = delete;
    Making &operator=(Making &&) = delete;
    ~Making() {
      answers_.making_.erase(key_);
      assert(answers_.underWay_.back() == this && "makings end in the order opposite to their beginning");
      answers_.underWay_.pop_back();
    }
    // `holdsWhateverItRead`: the answer is true whatever answer still being made it read (a success: a matrix times a
    // vector is that whichever node gave it). Any other answer is kept only where it read no answer still being made
    // below its own (a cycle's empty answer, asked from outside the cycle, may be none).
    void keep(const Value &answer, bool holdsWhateverItRead) {
      answers_.making_.erase(key_);
      if (!cuts_.seen() && (holdsWhateverItRead || !readAnAnswerUnderWay_)) {
        answers_.kept_.emplace(key_, answer);
      }
    }

  private:
    friend class SharedAnswers;
    SharedAnswers &answers_;
    Key key_;
    const math::BudgetCuts cuts_;
    bool readAnAnswerUnderWay_ = false;
  };

  // The answer kept for `key`, an empty one while it is being made, or none: then the caller makes it (making()). An
  // empty answer read while it is made is a cycle's: the makings begun since that key's read it (readOpen).
  [[nodiscard]] std::optional<Value> known(const Key &key) {
    if (const auto found = kept_.find(key); found != kept_.end()) {
      return found->second;
    }
    if (making_.contains(key)) {
      readOpen([&](const Key &open) { return open == key; });
      return std::optional<Value>(std::in_place); // read again while it is made: an empty answer
    }
    return std::nullopt;
  }
  [[nodiscard]] Making making(Key key) { return Making(*this, std::move(key)); }
  // A reader found a question still open: the oldest making whose key `open` holds for; every making begun since read
  // its unfinished answer, and keeps an answer only where it holds whatever it read. The makings under way are read
  // one by one, each charged (a refused charge leaves every one of them seeing the cut: none keeps its answer).
  void readOpen(llvm::function_ref<bool(const Key &)> open) {
    std::ignore = ctx_.spend_ops(math::SaturatingCount(underWay_.size()) * kLookupOps, "reading an answer still made");
    for (std::size_t at = 0; at < underWay_.size(); ++at) {
      if (open(underWay_[at]->key_)) {
        for (std::size_t later = at + 1; later < underWay_.size(); ++later) {
          underWay_[later]->readAnAnswerUnderWay_ = true;
        }
        return;
      }
    }
  }

  template <class Make, class HoldsWhateverItRead>
  Value get(const Key &key, Make make, HoldsWhateverItRead holdsWhateverItRead) {
    if (std::optional<Value> found = known(key)) {
      return *std::move(found);
    }
    Making making(*this, key);
    Value answer = make();
    making.keep(answer, holdsWhateverItRead(answer));
    return answer;
  }

  template <class Make> Value get(const Key &key, Make make) {
    return get(key, std::move(make), [](const Value &) { return true; });
  }

private:
  const math::Context &ctx_;
  std::map<Key, Value> kept_;
  std::set<Key> making_;
  std::vector<Making *> underWay_; // the makings under way, the oldest first
};

} // namespace marble::certify
