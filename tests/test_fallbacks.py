"""No construction silently stops being polylog. Every program of the eval and of the language corpus, compiled
without lowering at the sweep's 16-bit rung (tools/sweep_sizes.py; a program of fixed sizes at its one size), prices an
efficient headline with no piece built by a fallback (the per-value or the entry loader: warning `fallback`), unless
tests/programs/fallbacks.json records the program with its fallback pieces' count and the reason. An eval program may
not be recorded: the paper's programs are polylog. A fallback that appears or disappears fails, so the record stays
exact. A per-value load of a subset type's boundary mask (fixed degrees of freedom on three components, at
2^(1 + 2·w(m + 1)) rotations) is such a fallback, which only the 2^100 sweep exposes."""
import json
from pathlib import Path

import pytest

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import corpus_compile as C
import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.syntax import core_mlir

import sweep_sizes as S

ROOT = native_override._ROOT
RECORD = ROOT / 'tests' / 'programs' / 'fallbacks.json'
BITS = 16


def _programs() -> list[tuple[str, Path, dict]]:
    """(key, file, consts): each eval program and consts once, then each corpus program. A run the ledger records as
    the language's refusal (`refused`: a table whose size grows with a parameter) has no headline; test_eval_tool.py
    holds the refusal to the ledger."""
    out, seen = [], set()
    for run in json.loads((ROOT / 'eval' / 'expected.json').read_text())['runs']:
        if run.get('refused'):
            continue
        for prog in run['programs']:
            consts = prog.get('consts', {})
            key = f"eval:{prog['file'].removeprefix('programs/').removesuffix('.mb')}{json.dumps(consts, sort_keys=True)}"
            if key not in seen:
                seen.add(key)
                out.append((key, ROOT / 'eval' / prog['file'], consts))
    out += [(f'corpus:{name}', C.CORPUS / f'{name}.mb', C.consts(name)) for name in C.names()]
    return out


PROGRAMS = _programs()


def record() -> dict:
    data = json.loads(RECORD.read_text())
    data.pop('comment', None)
    return data


@pytest.mark.parametrize('key, path, consts', PROGRAMS, ids=[k for k, *_ in PROGRAMS])
def test_every_fallback_is_recorded(key, path, consts):
    checked = marble.check_file(str(path))
    sizes = S.at_bits(checked, BITS)
    core = core_mlir.program(checked)
    targets = {p: [str(v)] for p, v in sizes.items()}
    text, _, diagnostics, failed = compiler.compile(core, targets, consts, False, False, False)
    if failed:  # an obligation's error (the corpus's warning programs): compiled as `--lenient` compiles it
        text, _, diagnostics, failed = compiler.compile(core, targets, consts, False, True, False)
    report = json.loads(text)
    assert not failed and report['frontier'], (key, diagnostics)
    pieces = [w['message'] for w in report.get('warnings', []) if w['code'] == 'fallback']
    efficient = report['frontier'][0]['efficient']
    expected = record().get(key)
    if expected is None:
        assert (len(pieces), efficient) == (0, True), (key, sizes, pieces)
    else:
        assert (len(pieces), efficient) == (expected['fallbacks'], False), (key, sizes, pieces, expected['reason'])


def test_the_record_names_corpus_programs_with_their_reasons():
    keys = {k for k, *_ in PROGRAMS}
    for key, entry in record().items():
        assert key.startswith('corpus:'), f'{key}: an eval program may not be recorded'
        assert key in keys, f'{key}: no such program'
        assert entry['fallbacks'] >= 1 and entry['reason'].strip(), key
