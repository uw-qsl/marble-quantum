#pragma once

// The number libraries under marble_math (FLINT with its Arb, and MPFR) keep caches per thread: FLINT's pool of
// integers and its tables of primes, Arb's and MPFR's constants such as pi. Only the thread that made them can free
// them, and nothing frees them when a thread ends, so a thread made to run work (a compilation's thread,
// Support/DeepNesting.h) frees them when its work ends; otherwise each such thread leaves them behind.

namespace marble::math {

// Frees the number caches the calling thread holds. Safe at any time: the next use of a number on this thread makes
// what it needs again.
void release_number_caches_of_this_thread();

} // namespace marble::math
