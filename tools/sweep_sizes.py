"""The sizes of the 2^100 sweep: for each program the size at each rung of the ladder, the
register's bits k = 8, 16, 32, 64 and 100, each parameter at the least value where the first register it sizes has at
least 2^k values (N = 2^k for Range N; n = k for Qubits n; L = 10 at k = 100 for Qubits (L * L)), the others at their
domain's minimum. A parameter that sizes no register is 2^k (it counts steps or levels, not values). The eval corpus's
2^100 sizes are expected.json's (sweep_2e100 and report_only_2e100), which this rule agrees with or the sweep says
where it does not."""
from __future__ import annotations

import json
import re
from pathlib import Path

from marble_quantum.diagnostics import MarbleError
from marble_quantum.types import rtypes as R

ROOT = Path(__file__).resolve().parent.parent
RUNGS = (8, 16, 32, 64, 100)  # the register's bits at each rung
TOP = RUNGS[-1]


def expand(value) -> int:
    """A size of expected.json: an int, a decimal string, or "2^100"."""
    if isinstance(value, int):
        return value
    base, power = re.fullmatch(r'(\d+)(?:\^(\d+))?', value.strip()).groups()
    return int(base) ** int(power or 1)


def registers(prog) -> list:
    """The shapes' axes in the order the rule reads them: the input's, then the output's."""
    return [*R.axes(prog.result_type.inp), *R.axes(prog.result_type.out)]


def count(axis, params: dict) -> int:
    return R.count(axis, params)


def depends(axis, params: dict, name: str) -> bool:
    return count(axis, {**params, name: params[name] + 1}) != count(axis, params)


def least(axis, params: dict, name: str, bits: int, floor: int) -> int:
    """The least value of `name` (at least `floor`) where the axis has at least 2^bits values: doubled until it does,
    then bisected, so that no count is taken far past 2^bits."""
    want = 2 ** bits
    high = max(floor, 1)
    while count(axis, {**params, name: high}) < want:
        high *= 2
    low = high // 2 if high > max(floor, 1) else floor
    while low < high:
        middle = (low + high) // 2
        if count(axis, {**params, name: middle}) >= want:
            high = middle
        else:
            low = middle + 1
    # N = 2^k where N - 1 or N + 1 would do (Range (m + 1) at m = 2^k)
    return 2 ** bits if high + 1 == 2 ** bits and count(axis, {**params, name: 2 ** bits}) >= want else high


def at_bits(prog, bits: int) -> dict[str, int]:
    """The size of every parameter at the rung of `bits`."""
    minima = dict(prog.domain().minima)
    params = {p: minima.get(p, 0) for p in prog.parameters}
    for name in sorted(prog.parameters):
        axis = next((a for a in registers(prog) if depends(a, params, name)), None)
        params[name] = least(axis, params, name, bits, params[name]) if axis is not None else 2 ** bits
    try:
        prog.domain().check(params)
    except MarbleError:  # a size outside the domain (a constraint the rule does not read): the minima, reported
        raise ValueError(f'the rule\'s size {params} is outside the domain') from None
    return params


def eval_entry(run_id: str, index: int) -> dict:
    run = next(r for r in json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs'] if r['id'] == run_id)
    return run['programs'][index]


def ladder(prog, listed: dict | None) -> list[tuple[int, dict[str, int]]]:
    """[(bits, sizes)] for the rungs: the rule's, and at the top the listed size (expected.json's) where there is one."""
    if not prog.parameters:  # one size: the rungs would be the same compile five times
        return [(TOP, {})]
    out = [(k, at_bits(prog, k)) for k in RUNGS]
    if listed is not None:
        out[-1] = (TOP, {p: expand(v) for p, v in listed.items()})
    return out



def label(kind: str, name: str, index: str | None = None) -> str:
    """A program's name in the sweep: the corpus's `corpus:L01`, the eval's `eval:R26#1/hubbard_torus_majorana` (the
    run, then the program's place in it, since two programs of a run can share a file at other consts)."""
    if kind == 'corpus':
        return f'corpus:{name}'
    return f'eval:{name}#{index}/{Path(eval_entry(name, int(index))["file"]).stem}'
