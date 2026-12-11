"""The decider keeps its answers: every question of tests/ledger/decider.tsv is asked again;
an answer decided there (nonneg, neg, or mixed with its witness) must be the same, and an unknown may be decided now.
A question the corpus no longer asks, or a new one, fails too: the ledger is rewritten on purpose
(`.venv/bin/python -I tests/decider_ledger.py`)."""
import functools

import decider_ledger


@functools.cache
def asked() -> dict:
    """The corpus's questions and the decider's answers now, asked once for both tests."""
    return entries(decider_ledger.ledger())


def entries(lines) -> dict:
    out = {}
    for line in lines:
        program, question, said = line.split('\t')
        out[program, question] = said
    return out


def test_the_decider_keeps_its_answers_on_the_corpus():
    before = entries(decider_ledger.recorded())
    now = asked()
    # The differences alone: comparing the two key sets whole makes pytest diff thousands of keys under -vv (minutes).
    added, removed = sorted(now.keys() - before.keys()), sorted(before.keys() - now.keys())
    assert not added and not removed, (added[:5], removed[:5])
    changed = [(key, before[key], now[key]) for key in before
               if before[key] != now[key] and not before[key].startswith('unknown')]
    assert not changed, changed[:10]


def test_every_unknown_says_why():
    """Each question left unknown is labelled with what would decide it."""
    unlabelled = [key for key, said in asked().items() if said == 'unknown']
    assert not unlabelled, unlabelled
