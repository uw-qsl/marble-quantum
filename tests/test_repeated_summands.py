"""A matrix written as copies of itself, (A) + (A) and (A) + (A) + (A): selection flattens a sum's nested sums reading
each class once and giving each summand its copies (compiler/lib/Saturate/Summands.h). The others summed beside a
candidate take a summand's copies as one summand scaled by them, the fused sum as a factor of its rank-one summands'
scale, the blocks place a block's first copy and sum the rest beside (PlaceBlockTermsTest), and the exclusive shifts
decline copies (each residue once). For every corpus program at its smallest target size, and for a program of each
route: the least α of k copies is k times A's, and each sum's circuit (lowered, a test oracle) is k·A. The
copies' own realizations are mostly dominated by k·A's (normalization merges like terms), so most programs check that
nothing changed; the fused sum's program reaches them (its realization required). The summands are listed once,
not once a path: a chain of sums sharing their children would list 2^depth of them (test_shared_sums.py)."""
import json
from pathlib import Path

import numpy as np
import pytest

import corpus_compile as C
import marble_quantum as marble
from circuit_compare import result_of
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

ROOT = Path(__file__).resolve().parent.parent
SLACK = 1e-8  # the report's decimals: ten digits
COPIES = (2, 3)

# a program of each route at a small size, its consts, and a text a simulated realization of its two copies has: the
# fused sum's reads them (its −I's copies scaled beside it), the others' k·A's, normalized (the blocks' entries doubled;
# the exclusive shifts declining copies)
ROUTES = {
    'exclusive shifts': ('eval/programs/ssh_chain_periodic.mb', {'n': 2}, {'v': '1', 'w': '1/2'}, 'exclusive shifts'),
    'blocks': ('eval/programs/queue_coxian3.mb', {'b': 1}, {'lam': '4/5'}, 'blocks⟨'),
    'fused sum': ('eval/programs/lbm_d3q27_moment_collision.mb', {}, {},
                  'fused sum⟨orthogonal⟩ + ((diagonal⟨identity⟩ ⊗ diagonal⟨identity⟩) ⊗ 2 · -1 · diagonal⟨identity⟩)'),
}


def copies(text: str, k: int) -> str:
    """The program with its result (corpus_compile.result_span) written k times: (A) + (A) + ..."""
    lines = text.splitlines()
    start, end = C.result_span(text)
    result = '\n'.join(lines[start:end])
    return '\n'.join(lines[:start] + [' + '.join(f'({result})' for _ in range(k))] + lines[end:]) + '\n'


def least_alpha(source: str, point: dict, consts: dict, path: Path, explore: bool = False) -> float | None:
    """The frontier's least α at `point`; None where no result's α is a number (W01's per-value loader)."""
    text, *_ = compiler.compile(core_mlir.program(marble.check_source(source, path=path)),
                                {p: [str(v)] for p, v in point.items()}, consts, False, explore, False)
    return min((float(m['alpha']['decimal'][0]) for m in json.loads(text)['frontier']
                if m['alpha']['decimal'][0] != 'unknown'), default=None)


def every_result_is_its_matrix(source: str, point: dict, consts: dict, path: Path, require: str | None = None,
                               explore: bool = False):
    """The headlines' circuits and, a test oracle, those of the frontier's other sums (the copies' realizations are
    sums; a lone loader's circuit is the slowest to simulate and reads no copies), each simulated on every column of its
    padded space against the denotation, padding 0; with `require`, a realization with that text among them."""
    prog = marble.check_source(source, path=path)
    core, targets = core_mlir.program(prog), {p: [str(v)] for p, v in point.items()}
    _, runs, _ = compiler.simulate_columns(core, targets, consts, [0], exploratory=explore, frontier=' + ')
    report, runs, _ = compiler.simulate_columns(core, targets, consts, list(range(runs[0][1])), exploratory=explore,
                                                frontier=' + ')
    report = json.loads(report)
    checked = []
    for entry, (rows, cols, nonzeros, error, _) in zip(report['circuits'], runs):
        if entry.get('refusal'):
            continue  # no circuit at this size
        assert not error, error
        result = result_of(report, entry)
        block = np.zeros((rows, cols), dtype=complex)
        for col, column in enumerate(nonzeros):
            for row, amplitude in column:
                block[row, col] = amplitude
        alpha = float(result['alpha']['decimal'][entry['target']])
        assert C.compare(prog, point, consts, block, alpha) is None, (result['realization'], entry['headline'])
        checked.append(result['realization'])
    assert checked, ('no circuit was simulated', report['circuits'])
    if require is not None:
        assert any(require in realization for realization in checked), (require, checked)


def close(a: float, b: float) -> bool:
    return abs(a - b) <= SLACK * max(abs(a), abs(b))


def check(path: Path, point: dict, consts: dict, require: str | None = None, explore: bool = False):
    """k copies' least α is k times A's (none where no α of A is a number, so none of the copies'), and two copies'
    circuits are their matrix."""
    text = path.read_text()
    base = least_alpha(text, point, consts, path, explore)
    for k in COPIES:
        alpha = least_alpha(copies(text, k), point, consts, path, explore)
        assert (alpha is None) == (base is None), (k, base, alpha)
        assert base is None or close(alpha, k * base), (k, base, alpha)
    every_result_is_its_matrix(copies(text, 2), point, consts, path, require, explore)


@pytest.mark.corpus
@pytest.mark.parametrize('name', C.names())
def test_a_corpus_programs_copies(name):
    """At its smallest target size; a program with an expected obligation error compiled as --lenient compiles it
    (C.exploratory: its obligations are warnings)."""
    check(C.CORPUS / f'{name}.mb', C.target_points(name)[0], C.consts(name), explore=C.exploratory(name))


@pytest.mark.parametrize('route', sorted(ROUTES))
def test_a_routes_copies(route):
    """The route reads the copies' sum (its result among those simulated) and the circuits are k·A."""
    file, point, consts, require = ROUTES[route]
    check(ROOT / file, point, consts, require)
