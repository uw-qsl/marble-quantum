"""The corpus audited, and the oracle's record against the pass.

Every program of tests/programs either checks clean or records each diagnostic of the pass (the obligations not proved) in
tests/ledger/obligations.tsv by code and site, with the reason it is expected; a new diagnostic fails here until it is
recorded. The old sympy warnings (marble.analysis.warnings) are compared with the pass: parity is the condition
for their retirement from `check`, which keeps only `never`."""
import json
import re
from collections import Counter

import pytest

import marble_quantum as marble
from marble_quantum._native import compiler
from marble_quantum.analysis.warnings import find_warnings
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import core as C
from marble_quantum.semantics.hits import COVERS
from marble_quantum.syntax import core_mlir
from obligations_audit import LEDGER, PROGRAMS, corpus_obligations, key_rows, recorded, relative
from oracle_hits import corpus_hits


@pytest.fixture(scope='module')
def corpus():
    return corpus_obligations()


def test_the_corpus_diagnostics_are_the_recorded_ones(corpus):
    keys = key_rows(corpus)
    ledger = recorded()
    assert keys == list(ledger), 'a diagnostic is new, gone or changed: python -I frontend/tests/obligations_audit.py'
    assert not [k for k, reason in ledger.items() if not reason.strip()], 'every recorded diagnostic has a reason'


def test_every_state_and_code_the_corpus_reaches_is_recorded(corpus):
    states = Counter(o['state'] for found in corpus.values() for o in found)
    assert states['proved'] > 300 and states['witnessed'] >= 20 and states['undecided'] >= 1
    assert {k[2] for k in recorded()} >= {'zero', 'modulus', 'shift', 'position', 'lookup'}


def test_w01_to_w11_record_their_outcomes(corpus):
    """W01 to W11 are the samples: each of those that warned is an error at the point the pass finds, W05 (never)
    and the samples that are guarded (W07, W08, W11) give nothing. W01 is a number power's zero."""
    by_program = {name: {k[2] for k in recorded() if k[0] == f'corpus/{name}.mb'}
                  for name in (f'W{n:02d}' for n in range(1, 12))}
    assert by_program == {'W01': {'zero'}, 'W02': {'shift'}, 'W03': {'position'}, 'W04': {'position'},
                          'W05': set(), 'W06': {'zero'}, 'W07': set(), 'W08': set(), 'W09': {'modulus'},
                          'W10': {'zero'}, 'W11': set()}
    assert {k[4] for k in recorded() if re.match(r'corpus/W\d\d', k[0])} == {'witnessed'}


# ---------------------------------------------------------------- the oracle against the pass

def comps(prog):
    return [n for n in C.walk(prog.result) if isinstance(n, (C.Comp, C.Scale))]


@pytest.fixture(scope='module')
def corpus_with_data():
    return corpus_obligations(data=True)


def test_a_site_with_hits_is_never_proved(corpus, corpus_with_data):
    """Where the evaluator reaches a convention, the pass has not proved it: the program has an obligation of the
    covering code that is witnessed or undecided. And what the pass witnesses, the oracle reaches at the sizes it tries."""
    hits = corpus_hits()
    for mode, found_by_program in (('check', corpus), ('eval, with the data', corpus_with_data)):
        unproved = {name: {o['code'] for o in found if o['state'] != 'proved'} for name, found in found_by_program.items()}
        witnessed = {name: {o['code'] for o in found if o['state'] == 'witnessed'} for name, found in found_by_program.items()}
        for name, counter in hits.items():
            for (_, convention) in counter:
                assert unproved[name] & COVERS[convention], \
                    f'{name}: the oracle reaches {convention}, the pass ({mode}) proved it'
        for name, codes in witnessed.items():
            reached = {code for (_, c) in hits.get(name, Counter()) for code in COVERS[c]}
            assert codes <= reached, f'{name}: ({mode}) witnessed {codes - reached} that the oracle does not reach'


# ---------------------------------------------------------------- parity with the sympy warnings

OLD_CODES = {'negative-power', 'shift', 'position', 'zero', 'modulus'}


def enclosing(prog, span):
    best = None
    for n in comps(prog):
        s = n.span
        if s is not None and span is not None and s.file == span.file and s.start <= span.start and span.end <= s.end:
            if best is None or (s.end - s.start) < (best.span.end - best.span.start):
                best = n
    return best


def old_and_new(path):
    try:
        prog = marble.check_file(path)
    except MarbleError:
        return None
    old = set()
    for w in find_warnings(prog):
        if w.code in OLD_CODES:
            c = enclosing(prog, w.span)
            old.add((w.code, c.span.file.rsplit('/', 1)[-1], c.span.line) if c else (w.code, w.span.file, w.span.line))
    new = {(o['code'], re.search(r'([^/"]+)":', o['location']).group(1),
            int(re.search(r'":(\d+):', o['location']).group(1)))
           for o in json.loads(compiler.obligations(core_mlir.program(prog))[0])['obligations']
           if o['state'] != 'proved' and o['code'] in OLD_CODES}
    return old, new


# What the old warnings missed or placed elsewhere, by program: the real extras of the pass, and one location.
NEW_ONLY = {('corpus/L30.mb', 'modulus'): 'j div 3^(n-1) at n = 0: the old analysis took the exponent only',
            ('corpus/L31.mb', 'modulus'): 'a literal `5 div 0`, which the old analysis did not read as a modulus',
            ('exactness/eval-zero-power-cancellation.mb', 'zero'):
                'the old negative-exponent check reads Index exponents only; this exponent is a difference of logs',
            ('exactness/report-power-halves.mb', 'zero'): 'only the pass asks whether the sum of phases can be zero',
            ('exactness/report-power-square.mb', 'zero'): 'only the pass asks whether the sum of phases can be zero'}
OLD_ONLY = {('corpus/L30.mb', 'negative-power'): 'the same site: the old warning is at the use in the definition body, '
                                                  'the pass at the comprehension that uses it'}


def test_the_new_diagnostics_cover_the_old_warnings():
    """Parity: every old warning of the five codes is a diagnostic of the pass at the same comprehension; the
    differences are listed, with the reason."""
    old_only, new_only = {}, {}
    for path in sorted(PROGRAMS.rglob('*.mb')):
        both = old_and_new(path)
        if both is None:
            continue
        name = str(path.relative_to(PROGRAMS))
        for code, *_ in both[0] - both[1]:
            old_only[(name, code)] = True
        for code, *_ in both[1] - both[0]:
            new_only[(name, code)] = True
    missing = {k for k in old_only if k not in OLD_ONLY}
    assert not missing, f'old warnings the pass does not give: {missing}'
    assert not {k for k in new_only if k not in NEW_ONLY and k[0] not in ('stress/E/E3.mb',)}, new_only
