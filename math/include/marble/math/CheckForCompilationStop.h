#pragma once

#include <expected>

#include "marble/math/Budget.h"
#include "marble/math/CompilationStop.h"
#include "marble/math/Error.h"

namespace marble::math {

// Use between units of work paid for by a single charge. The active meter records the located fault and
// acknowledges the watcher, without charging work again.
[[nodiscard]] std::expected<void, Error> check_for_compilation_stop(auto &account) {
  const CompilationStop *stop = compilation_stop_of_this_thread();
  if (stop != nullptr && stop->requested()) {
    return account.spend_ops(SaturatingCount(0), "checking for a compilation stop");
  }
  return {};
}

} // namespace marble::math
