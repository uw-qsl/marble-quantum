#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <new>
#include <utility>

#include "llvm/ADT/SmallVector.h"

namespace marble::traversal_detail {

// Coroutine allocation receives no driver argument. The current traversal owns its blocks for the
// duration of run(), including while a nested traversal temporarily installs its own storage. A traversal's first
// block is a page at least, which a shallow walk's frames fit in, and the thread keeps the largest such block for its
// next traversal: a compile starts a walk for each value it asks of a part, and those walks then allocate nothing.
class FrameStorage {
  struct alignas(std::max_align_t) Header {
    FrameStorage *owner;
    Header *start;
  };
  struct Block {
    std::unique_ptr<std::byte, decltype([](void *block) { ::operator delete(block); })> memory;
    std::size_t capacity = 0;
    std::size_t used = 0;
  };
  static constexpr std::size_t kFirstBlockUnits = 4096 / sizeof(Header);

public:
  template <class Work> static auto run(Work &&work) {
    FrameStorage storage;
    storage.previous_ = std::exchange(current_, &storage);
    return std::forward<Work>(work)();
  }
  FrameStorage(const FrameStorage &) = delete;
  FrameStorage &operator=(const FrameStorage &) = delete;
  ~FrameStorage() {
    current_ = previous_;
    if (!blocks_.empty() && blocks_.front().capacity > kept().capacity) {
      kept() = std::move(blocks_.front());
      kept().used = 0;
    }
  }

  static void *allocate(std::size_t bytes, std::size_t alignment) {
    const auto units = unitsFor(bytes, alignment);
    auto *start = current_ ? current_->reserve(units) : static_cast<Header *>(::operator new(units * sizeof(Header)));
    void *frame = start + 1;
    if (alignment > alignof(Header)) {
      auto space = (units - 1) * sizeof(Header);
      frame = std::align(alignment, bytes, frame, space);
    }
    std::construct_at(static_cast<Header *>(frame) - 1, Header{.owner = current_, .start = start});
    return frame;
  }

  static void release(void *frame) noexcept {
    const auto *header = static_cast<Header *>(frame) - 1;
    if (auto *storage = header->owner) {
      auto &block = storage->blocks_[storage->active_ - 1];
      block.used =
          static_cast<std::size_t>(reinterpret_cast<std::byte *>(header->start) - block.memory.get()) / sizeof(Header);
      if (block.used == 0) {
        --storage->active_;
      }
    } else {
      ::operator delete(header->start);
    }
  }

private:
  FrameStorage() = default;

  static std::size_t unitsFor(std::size_t bytes, std::size_t alignment) {
    // Each slot starts on a Header boundary. Round up for the header, the
    // frame, and the largest possible gap before an over-aligned frame.
    const auto padding = std::max(alignment, alignof(Header)) - alignof(Header);
    return 2 + (bytes + padding - 1) / sizeof(Header);
  }

  // The block the thread keeps between its traversals (none at first).
  static Block &kept() {
    static thread_local Block block;
    return block;
  }

  Header *reserve(std::size_t units) {
    if (active_ == 0 || units > blocks_[active_ - 1].capacity - blocks_[active_ - 1].used) {
      if (active_ == blocks_.size() || blocks_[active_].capacity < units) {
        Block block = active_ == 0 && kept().capacity >= units ? std::exchange(kept(), Block{}) : fresh(units);
        if (active_ == blocks_.size()) {
          blocks_.push_back(std::move(block));
        } else {
          blocks_[active_] = std::move(block);
        }
      }
      ++active_;
    }
    auto &block = blocks_[active_ - 1];
    auto *start = reinterpret_cast<Header *>(block.memory.get() + sizeof(Header) * block.used);
    block.used += units;
    return start;
  }

  // A new block for `units` more: the first a page at least, each later one twice the one before at least.
  [[nodiscard]] Block fresh(std::size_t units) const {
    const auto capacity = std::max(units, active_ != 0 ? blocks_[active_ - 1].capacity * 2 : kFirstBlockUnits);
    return Block{.memory = decltype(Block::memory)(static_cast<std::byte *>(::operator new(capacity * sizeof(Header)))),
                 .capacity = capacity};
  }

  inline static thread_local FrameStorage *current_ = nullptr;
  FrameStorage *previous_;
  llvm::SmallVector<Block, 4> blocks_;
  std::size_t active_ = 0;
};

} // namespace marble::traversal_detail
