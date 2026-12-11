#pragma once

// MARBLE_NOINLINE: the function is never inlined into its callers. The recursive readers (FormulaReader.h,
// PolyReader.h) nest as deep as their limits allow, so whatever one of their frames holds is held once per level: their
// cold work (a formatted message, a refusal, the building of a node) is done in functions marked so, which keeps it out
// of the frames that nest. Internal to math/lib.
#if defined(__GNUC__) || defined(__clang__)
#define MARBLE_NOINLINE [[gnu::noinline]]
#elif defined(_MSC_VER)
#define MARBLE_NOINLINE __declspec(noinline)
#else
#define MARBLE_NOINLINE // a compiler with no spelling for it decides alone, and the readers' frames may be larger
#endif
