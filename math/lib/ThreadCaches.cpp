#include "marble/math/ThreadCaches.h"

#include <flint/flint.h>
#include <mpfr.h>

namespace marble::math {

void release_number_caches_of_this_thread() {
  flint_cleanup(); // FLINT's and Arb's (Arb registers its constants' caches with FLINT's cleanup)
  mpfr_free_cache();
}

} // namespace marble::math
