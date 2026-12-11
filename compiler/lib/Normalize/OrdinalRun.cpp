// A comparison's run, and the caches the pool keeps for later runs (OrdinalImpl.h). Term sources are dropped where
// their production was cut short; every cache is dropped where a run ends over its limit or the pool holds more than
// one comparison's work, so what is kept stays bounded.

#include "llvm/ADT/SmallVector.h"

#include "OrdinalSource.h"

namespace marble::normalize {

Run::Run(Ordinals &pool, std::uint64_t limit, std::uint64_t bits) : pool_(pool), limit_(limit), bits_(bits) {}

// Drops the sources whose production was cut short and keeps the others (polynomials are always whole); `all` drops
// every cache. A dropped source stays alive until the run ends, since a frame above may be inside it.
void Run::dropCaches(bool all) {
  Ordinals::Cache &cache = pool_.cache_;
  llvm::SmallVector<const Ordinal::Node *> gone;
  for (auto &[node, source] : cache.sources) {
    if (all || source->dirty()) {
      cache.dropped.push_back(std::move(source));
      gone.push_back(node);
    }
  }
  for (const Ordinal::Node *node : gone) {
    cache.sources.erase(node);
  }
  if (all) { // also the other caches, all of which can be recomputed
    cache.polys.clear();
    cache.orders.clear();
    cache.numbers.clear();
    cache.finite.clear();
    cache.held = 0;
  }
}

void Run::hold(std::uint64_t weight) { pool_.cache_.held += weight; }

Run::~Run() {
  if (over_ || pool_.cache_.held > limit_) {
    dropCaches(true);
  }
  pool_.cache_.dropped.clear(); // safe now: no frame is above the run's own
}

Ordinals::Ordinals() = default;
Ordinals::~Ordinals() = default; // defined here, where Source is complete

const Run::Term *Run::term(const Ordinal &a, std::size_t i) {
  if (a.isZero()) {
    return nullptr;
  }
  std::unique_ptr<Source> &slot = pool_.cache_.sources[a.node()];
  if (slot == nullptr) {
    slot = makeSource(*a.node());
  }
  return slot->at(*this, i); // at() may grow the map, but slot is read before the call
}

} // namespace marble::normalize
