"""An entry of k products, each a closed factor times a sum that reads the row and the column, normalizes in work linear
in k: entry sum reads the entry once and gives each product a matrix of its own, and distribution multiplies each out
there. Rewriting one term of the whole entry at a time would read the entry again for each term."""
import growth_targets
import marble_quantum as marble
from boundary import needs_opt, needs_statistics
from marble_quantum.syntax import core_mlir
from test_same_work_every_run import statistics


@needs_opt
@needs_statistics
def test_the_work_of_an_entry_of_k_products_is_linear_in_k():
    """An entry of k terms, each a closed factor times a sum that reads i and j: the normalization's terms, the
    operands it built (its work) and marble_math's steps grow at most linearly over the upper half of k = 8 .. 128."""
    rungs = [8, 16, 32, 64, 128]
    sources = ['param N >= 2\n[| ' + ' + '.join(f'{t + 1} * (i + {t + 1} * j + {t})' for t in range(k)) +
               ' | i, j : Range N |]' for k in rungs]
    text = '\n// -----\n'.join(core_mlir.program(marble.check_source(source, 'ladder.mb')) for source in sources)
    counts = statistics(text, len(rungs), '')
    for name in ('terms', 'operands', 'math-steps'):
        points = [(k, float(count[name])) for k, count in zip(rungs, counts)]
        assert growth_targets.order(points) <= growth_targets.LINEAR_ORDER, (name, points)
