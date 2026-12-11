"""Count the front-end work of checking, emitting MLIR and finding the comparison sizes."""

import csv
import cProfile
import pstats
from pathlib import Path

import pytest

import marble_quantum as marble
from marble_quantum.syntax import core_mlir
from sweep_sizes import RUNGS, at_bits

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "tests/ledger/frontend_call_counts.tsv"
# Allow 15% above the integration tip, leaving room for minor variations
# such as iteration order and for changes that do not revive the regression.
CALL_RATIO = 1.15


def prepare_compile(path):
    program = marble.check_file(ROOT / path)
    core_mlir.program(program)
    for bits in RUNGS:
        try:
            at_bits(program, bits)
        except ValueError:
            # compare_builds_sets.ladder omits rungs outside the domain.
            continue


def call_count(path):
    profiler = cProfile.Profile()
    profiler.runcall(prepare_compile, path)
    return pstats.Stats(profiler).total_calls


def entries():
    with LEDGER.open(newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


@pytest.mark.parametrize("entry", entries(), ids=lambda entry: Path(entry["program"]).stem)
def test_frontend_call_count(entry):
    path = entry["program"]
    prepare_compile(path)  # exclude imports and first-use initialization
    observed = call_count(path)
    baseline = int(entry["calls"])
    assert observed <= baseline * CALL_RATIO, f"{path}: {observed:,} calls versus {baseline:,} at the integration tip"
