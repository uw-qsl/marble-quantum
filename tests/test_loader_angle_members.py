"""The members left unwritten by the seed-87 generated-variants campaign, including duplicate realizations."""
import json
from collections import Counter
from pathlib import Path

import pytest

import frontier_soundness as F
import variant_soundness as S

CASES = [
    pytest.param(variant, at, id=f'{Path(variant["base"]).stem}-{variant["kind"]}-{F.sizes_text(at["point"])}')
    for variant in json.loads((Path(__file__).parent / 'ledger' / 'loader_angle_members.json').read_text())
    for at in variant['at']
]


@pytest.mark.parametrize('variant, at', CASES)
def test_every_affected_member_lowers_and_simulates_with_its_reported_counts(variant, at):
    base = Path(variant['base'])
    points, variants, consts = S.base_family(base)
    [generated] = [v for v in variants if (v.kind, v.edit) == (variant['kind'], variant['edit'])]
    assert generated.source == variant['source'] and consts == variant['consts']
    assert at['point'] in points

    observed = S.check_variant(base, generated, at['point'], consts).observed
    assert observed.status == 'compiled', observed.message
    assert not observed.findings, observed.findings
    assert not observed.unchecked, observed.unchecked
    assert observed.compared == observed.counted == observed.members
    frontier = observed.report['frontier']
    wanted = at['members']
    checked = Counter()
    for circuit in observed.report['circuits']:
        member = frontier[F.member_place(circuit['headline'], frontier)]
        realization = member['realization']
        if realization not in wanted:
            continue
        checked[realization] += 1
    assert checked == wanted
