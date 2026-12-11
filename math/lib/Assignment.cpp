#include "marble/math/Assignment.h"

namespace marble::math {

void Assignment::set(SymbolId symbol, Integer value) {
  for (Entry &entry : entries_) {
    if (entry.symbol == symbol) {
      entry.value = std::move(value);
      return;
    }
  }
  entries_.push_back(Entry{.symbol = symbol, .value = std::move(value)});
}

const Integer *Assignment::find(SymbolId symbol) const {
  for (const Entry &entry : entries_) {
    if (entry.symbol == symbol) {
      return &entry.value;
    }
  }
  return nullptr;
}

} // namespace marble::math
