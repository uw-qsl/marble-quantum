"""Front-end limits and the units used to count formula text against marble_math's budget."""

# Whole bytes in a name per extra text node (math/lib/TextSize.cpp, payload(string_view)).
NAME_BYTES_PER_TEXT_NODE = 8
# Bits in a numerator or denominator per extra text node (math/lib/TextSize.cpp, payload(Rational)).
NUMBER_BITS_PER_TEXT_NODE = 64
# Largest uint64 usage in a resource diagnostic (math/include/marble/math/Error.h, Resource.used). Bound each shared subtree's count.
MAX_REPORTED_TEXT_NODES = (1 << 64) - 1
# Estimated working bytes per output digit when checking that a decimal conversion fits physical memory.
DECIMAL_WORK_BYTES_PER_DIGIT = 8

# Significant digits requested for each non-rational component of the displayed matrix.
DEFAULT_DISPLAY_DIGITS = 6

# The most digits a message writes a number in full with (2^130 has 40), and the digits a longer one keeps at each end
# beside its count of digits (marble.diagnostics.number_in_message), so that no message grows with a number of the
# program: 2^20000 is 3980276840...3406309376 (6021 digits).
MOST_DIGITS_IN_FULL = 40
DIGITS_KEPT_AT_EACH_END = 10

MAX_BITS = 2 ** 16          # a number past it is refused: an Index value, a numerator or denominator of an exact one
MAX_DIM = 2 ** 8            # rows or columns of any matrix, including intermediate ones
MAX_VALUES = 2 ** 16        # values of one binder
VECTOR_LIMIT = 2 ** 22      # array elements before a Value sum or product falls back to a loop
# Axes of the denotation's grid: each binder of a nested sum or product adds one, and numpy's np.broadcast_arrays,
# which the evaluator's sums call, takes arrays of at most 32 axes (a limit of numpy's, not of a machine).
GRID_AXES = 32

# The padded Unicode array written by eval --npy is counted in native words.
MAX_NUMPY_DISPLAY_WORDS = 2 ** 25
