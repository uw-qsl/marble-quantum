"""What the compiler counts at sizes near the limits of a 64-bit integer, against what is derived by hand: the counts
it reports and the work it does there (tools/int64_limits.py runs the same programs under the sanitizers).

  the diagonalization's counts
                        the on-site Z family on K·L² qubits (K lanes of an L by L lattice, one Z a qubit) compiles to
                        the diagonalization, whose lemma counts T = 4bM + 4KL·max(0, L/2 - 2) + 4(M - 1) and R =
                        4KL·max(0, (b - 4) L/2 + 4) + 2(L² - 1) for M = K·L² modes, L = 2^b with b >= 2 and K a power of
                        two (its two transforms' Hadamard pairs at ±π/4, their merged phases at π/4 and π/8, SELECT's
                        ANDs, the two momentum states; compiler/lib/Construct/DiagonalizationLemma.cpp). Checked at K =
                        2, 2^61 and 2^62, where 4·K passes 2^63, at L = 8 and 16;
  the multiplier's counts match the controlled-addition walk at small widths, and stay exact with flat work up to
                        a width of 2^100 for the 193-bit unit in tests/int64_limits/multiplier-wide-unit.mb.

Each check compiles report-only, lowering off."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import corpus_compile  # noqa: F401  (first: MARBLE_NATIVE, via native_override)
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir
import work_measure

ROOT = Path(__file__).resolve().parent.parent
DIAGONALIZATION = 'param L >= 2\nuse pauli(Qubits ({lanes}*L*L))\nsum s : Range {lanes}, x,y : Range L. Z(s*L*L+x*L+y)\n'
MULTIPLIER = ROOT / 'tests' / 'int64_limits' / 'multiplier-wide-unit.mb'
HANG = 60  # seconds: a guard against a hang, never an assertion on time


def diagonalization_counts_by_hand(lanes: int, side: int) -> tuple[int, int]:
    """(T, R) of the diagonalization's lemma for `lanes` (a power of two) lanes of a side × side lattice, side = 2^b, b >= 2."""
    b = side.bit_length() - 1
    modes = lanes * side * side
    t = 4 * b * modes + 4 * lanes * side * max(0, side // 2 - 2) + 4 * (modes - 1)
    r = 4 * lanes * side * max(0, (b - 4) * side // 2 + 4) + 2 * (side * side - 1)
    return t, r


@pytest.mark.parametrize('lanes', [2, 2 ** 61, 2 ** 62])
def test_diagonalization_counts_by_hand(lanes):
    core = core_mlir.program(marble.check_source(DIAGONALIZATION.format(lanes=lanes)))
    sides = (8, 16)
    report = json.loads(compiler.compile(core, {'L': [str(s) for s in sides]}, {}, False, False, False)[0])
    diagonalization = [m for m in report['frontier'] if m['realization'].startswith('diagonalization')]
    assert len(diagonalization) == 1, [m['realization'] for m in report['frontier']]
    for at, side in enumerate(sides):
        t, r = diagonalization_counts_by_hand(lanes, side)
        assert (diagonalization[0]['t']['at'][at], diagonalization[0]['r']['at'][at]) == (str(t), str(r)), (side, diagonalization[0]['t'], diagonalization[0]['r'])


def multiplier_outcome(width: int) -> dict:
    """The multiplier program at n = width, compiled in a child process under the hang guard: {'report': its report}
    or {'refusal': the compiler's message}."""
    code = ('import json, sys, corpus_compile, marble_quantum as marble\n'
            'from marble_quantum._native import compiler\n'
            'from marble_quantum.syntax import core_mlir\n'
            f'core = core_mlir.program(marble.check_file({str(MULTIPLIER)!r}))\n'
            'try:\n'
            f'    print(json.dumps({{"report": json.loads(compiler.compile(core, {{"n": ["{width}"]}}, {{}}, False, '
            'False, False)[0])}))\n'
            'except compiler.CompilerError as e:\n'
            '    print(json.dumps({"refusal": str(e)}))\n')
    try:
        done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=HANG,
                              env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)}, cwd=ROOT)
    except subprocess.TimeoutExpired:
        pytest.fail(f'n = {width}: no answer after {HANG} s (the charge let a loop over the width run)')
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


def shifted_adders(width: int, unit: int) -> tuple[int, int, int]:
    """ANDs, CNOTs and peak carries by walking the circuit controlled adder by controlled adder."""
    ands = cnots = peak = 0
    mask = (1 << width) - 1
    for offset in range(width):
        addend = ((unit - 1) << offset) & mask
        if addend == 0:
            continue
        low = (addend & -addend).bit_length() - 1
        carries = width - 1 - low
        middle = (addend & ((1 << (width - 1)) - 1) & ~((1 << (low + 1)) - 1)).bit_count()
        ands += carries
        cnots += carries + addend.bit_count() + 10 * middle
        peak = max(peak, carries)
    return ands, cnots, peak


def multiplier_counts(outcome: dict) -> tuple[int, int, int]:
    assert "report" in outcome, outcome
    head = outcome["report"]["frontier"][0]
    assert head["realization"] == "map⟨· k mod M⟩"
    assert head["alpha"]["at"] == ["1"] and head["r"]["at"] == ["0"]
    return tuple(int(head[field]["at"][0]) for field in ("t", "gates", "qubits"))


@pytest.mark.parametrize("unit", [3, 7, 37, 255, 257, 715827883, 2**192 + 1, 2**192 + 2**127 + 17])
def test_multiplier_counts_match_the_controlled_adders(unit):
    source = f"param n >= 2\n[| [i == ({unit} * j) mod 2^n] | i, j : Qubits n |]\n"
    core = core_mlir.program(marble.check_source(source))
    for width in (2, 3, 4, 7, 8, 9, 29, 30, 31, 63, 64, 65, 191, 192, 193, 194, 256):
        report = json.loads(compiler.compile(core, {"n": [str(width)]}, {}, False, False, False)[0])
        ands, cnots, peak = shifted_adders(width, unit)
        assert multiplier_counts({"report": report}) == (4 * ands, 2 * ands + cnots, width + peak), (unit, width)


def test_multiplier_prices_a_ladder_through_two_to_the_hundred():
    widths = [2**power for power in (10, 14, 18, 22, 40, 60, 80, 100)]
    work = []
    for width in widths:
        outcome = multiplier_outcome(width)
        t, gates, qubits = multiplier_counts(outcome)
        live = width - 192
        ands = live * (live - 1) // 2
        assert (t, gates, qubits) == (4 * ands, 3 * ands + live, width + live - 1)
        work.append(work_measure.work(outcome["report"]))
    # Width grows by 2^60 over the upper half. Only the limbs of the counts can grow there.
    assert max(work[len(widths) // 2:]) <= 2 * min(work[len(widths) // 2:]), work
