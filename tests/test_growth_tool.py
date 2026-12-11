"""The growth sweep (tools/growth.py), without compiling: a family's order is its log-log slope over its upper half,
`compare` flags an order worse than the baseline's and a member the baseline compiled that is now lost, and never an
improvement; lowering's order skips a circuit the gates budget refused. The committed baseline
(tools/growth/baseline-main.json) is the families' of tools/growth_families.py, member by member. The targets
(tools/growth/targets.json, tools/growth_targets.py) read each kind from a run, and name families that exist.
`compare`'s known list (tools/growth/families-known.json): a recorded flag is reported known and does not fail, a
recorded flag no longer found fails until dropped; the list only shrinks, and each entry names an owner and a
reason."""
import hashlib
import json

import pytest

import growth
import growth_families
import growth_targets as T

BASE = growth.BASELINE


def family(counts: dict, stop_at=None, refused=()) -> dict:
    members = [{'x': x, 'compile': c, 'lower': c, 'classes': c,
                'circuit': {'refusal': 'the lowering budget' if x in refused else None}} for x, c in counts.items()]
    if stop_at is not None:
        members.append({'x': stop_at, 'stop': 'past the ceiling: 5000000 compile steps'})
    return growth.summarize({'axis': 'k', 'point': {}, 'example': '', 'members': members})


def test_the_order_is_the_slope_over_the_upper_half():
    assert growth.order([(x, 5 * x) for x in (1, 2, 4, 8, 16)]) == pytest.approx(1.0)
    assert growth.order([(x, 7 * x ** 3) for x in (1, 2, 4, 8, 16)]) == pytest.approx(3.0)
    # a constant below the middle does not count: flat, then quadratic from the middle up
    assert growth.order([(1, 9), (2, 9), (4, 16), (8, 64), (16, 256)]) == pytest.approx(2.0)
    assert growth.order([(4, 10)]) is None


def test_the_order_of_the_increments_ignores_a_constant_offset():
    ladder = (1, 2, 4, 8, 16, 32)
    for constant in (-270, 270):
        assert T.order_of_increments([(k, 130 * k + constant) for k in ladder]) == pytest.approx(1.0)
    assert T.order([(k, 130 * k - 270) for k in ladder]) > 1.1  # what the plain order reads
    assert T.order_of_increments([(k, 100 * k + 20 * k * k) for k in ladder]) > 1.1
    assert T.order_of_increments([(k, 7 * k ** 3) for k in ladder]) == pytest.approx(3.0, abs=0.01)


def test_the_order_of_the_increments_declines_what_it_cannot_read():
    assert T.order_of_increments([(k, 5 * k) for k in (1, 3, 9, 27)]) is None  # does not double
    assert T.order_of_increments([(k, 5 * k) for k in (1, 2, 4)]) is None  # two increments
    assert T.order_of_increments([(k, 5) for k in (1, 2, 4, 8, 16)]) is None  # flat: not positive
    assert T.order_of_increments([(k, 5 * k) for k in (1, 2, 4, 8, 16)]) == pytest.approx(1.0)


def test_a_worse_order_and_a_lost_member_are_flagged_an_improvement_is_not():
    base = {'families': {'f': family({x: 1000 * x for x in (1, 2, 4, 8, 16)})}}
    worse = {'families': {'f': family({x: 1000 * x ** 2 for x in (1, 2, 4, 8, 16)})}}
    lost = {'families': {'f': family({x: 1000 * x for x in (1, 2, 4)}, stop_at=8)}}
    better = {'families': {'f': family({x: 1000 for x in (1, 2, 4, 8, 16, 32)})}}
    stages = {f.split(':')[1].strip().split(' ')[0] for f in growth.compare(base, worse)}
    assert stages == {'compile', 'lower', 'classes'}
    assert [f for f in growth.compare(base, lost) if 'compiled in the baseline' in f] == [
        'f: k=8 compiled in the baseline, now past the ceiling: 5000000 compile steps',
        'f: k=16 compiled in the baseline, now not run']
    assert growth.compare(base, better) == []


def test_a_known_family_flag_is_reported_not_failed_and_the_list_only_shrinks(tmp_path, capsys):
    base = {'families': {'f': family({x: 1000 * x for x in (1, 2, 4, 8, 16)}),
                         'g': family({x: 1000 * x for x in (1, 2, 4, 8, 16)})}}
    lost = {'families': {'f': family({x: 1000 * x for x in (1, 2, 4)}, stop_at=8),
                         'g': family({x: 1000 * x for x in (1, 2, 4, 8, 16)})}}
    known = tmp_path / 'families-known.json'
    entries = [{'family': 'f', 'flag': 'lost', 'at': 8, 'owner': 'X', 'reason': 'past the ceiling'},
               {'family': 'g', 'flag': 'order', 'at': 'compile', 'owner': 'Y', 'reason': 'fixed since'}]
    known.write_text(growth.dump_known({'about': 'a test', 'known': entries}))
    assert growth.compare(base, lost, known) == ['f: k=16 compiled in the baseline, now not run',
                                                 'GONE g: order at compile no longer flagged (owner Y)']
    out = capsys.readouterr().out
    assert 'KNOWN f: k=8 compiled in the baseline, now past the ceiling: 5000000 compile steps; owner X' in out
    assert 'GONE g: order at compile no longer flagged (owner Y); drop it with --update-known' in out
    assert json.loads(known.read_text())['known'] == entries  # reported, not dropped, without update
    stale = growth.compare(base, lost, known)  # a stale entry fails as a new flag does, until it is dropped
    assert stale == ['f: k=16 compiled in the baseline, now not run', 'GONE g: order at compile no longer flagged (owner Y)']
    assert growth.compare(base, lost, known, update=True) == ['f: k=16 compiled in the baseline, now not run']
    assert json.loads(known.read_text())['known'] == entries[:1]  # the gone one dropped, the new one never added
    assert growth.compare({'families': {'h': base['families']['f']}}, lost, known, update=True) == []  # f not measured
    assert json.loads(known.read_text())['known'] == entries[:1]


def test_each_known_family_flag_has_an_owner_and_a_reason():
    table, entries = growth_families.families(), growth.known_flags()
    assert len({growth.known_key(e) for e in entries}) == len(entries)
    for e in entries:
        assert set(e) == {'family', 'flag', 'at', 'owner', 'reason'} and e['family'] in table, e
        assert (e['flag'], type(e['at'])) in {('lost', int), ('order', str)}, e
        assert e['flag'] == 'lost' or e['at'] in growth.STAGES, e
        assert e['owner'].strip() and e['reason'].strip(), e
    text = growth.FAMILIES_KNOWN.read_text()
    assert text == growth.dump_known(json.loads(text))  # an entry a line


def test_small_counts_are_no_flag():
    base = {'families': {'f': family({x: 2 for x in (1, 2, 4, 8)})}}
    new = {'families': {'f': family({x: 2 * x for x in (1, 2, 4, 8)})}}  # order 1 against 0, but 16 is under FLOOR
    assert growth.compare(base, new) == []


def test_lowering_skips_a_refused_circuit():
    f = family({1: 100, 2: 200, 4: 400, 8: 0}, refused={8})
    assert f['cap'] == 8 and f['order']['lower'] == pytest.approx(1.0) and f['order']['compile'] < 0


def test_the_baseline_is_the_families_member_by_member():
    base, table = json.loads(BASE.read_text()), growth_families.families()
    assert base['commit'] == '63129ad6' and set(base['families']) == set(table)
    for name, fam in base['families'].items():
        sources = dict(table[name]['members'])
        assert fam['axis'] == table[name]['axis'] and fam['members'], name
        for m in fam['members']:
            assert m['src'] == hashlib.sha1(sources[m['x']].encode()).hexdigest()[:12], (name, m['x'])
        assert fam == growth.summarize({k: fam[k] for k in ('axis', 'point', 'example', 'members')}), name


def member(x, **fields) -> dict:
    return {'x': x, 'compile': fields.pop('compile', 100), 'lower': 0, 'classes': 1, **fields}


def test_each_kind_of_target_reads_a_run():
    run = {'f': growth.summarize({'axis': 'k', 'point': {}, 'example': '', 'members': [
               member(1, alpha='4.000000000', lo='4.000000000', route='r', compile=100),
               member(2, alpha='16.00000000', lo='16.00000000', route='r', compile=400),
               member(4, alpha='256.0000000', lo='1.000000000', route='s', compile=1600),
               {'x': 8, 'stop': 'refused'}]}),
           'g': growth.summarize({'axis': 'k', 'point': {}, 'example': '', 'members': [
               member(1, alpha='4.000000000', route='r'), member(2, alpha='16.00000000', route='r'),
               member(4, alpha='256.0000000', route='r')]})}
    assert T.evaluate({'kind': 'cap', 'family': 'f', 'at_least': 8}, run)[0] is False
    assert T.evaluate({'kind': 'cap', 'family': 'f', 'at_least': 4}, run)[0] is True
    assert T.evaluate({'kind': 'order', 'family': 'f', 'stage': 'compile', 'max': 2.0, 'from': 1}, run) == (
        True, 'compile order 2.0')
    assert T.evaluate({'kind': 'order', 'family': 'f', 'stage': 'compile', 'max': 1.5, 'to': 2}, run)[0] is False
    same = T.evaluate({'kind': 'same', 'family': 'f', 'as': 'g', 'fields': ['route', 'alpha']}, run)
    assert same[0] is False and same[1].startswith('1 of 3 members differ; first at k=4')
    assert T.evaluate({'kind': 'tight', 'family': 'f'}, run)[1].startswith('1 of 3 members not tight; first at k=4')
    assert T.evaluate({'kind': 'flat', 'family': 'g', 'field': 'route'}, run)[0] is True
    assert T.evaluate({'kind': 'flat', 'family': 'g', 'field': 'alpha'}, run)[0] is False
    assert T.evaluate({'kind': 'cap', 'family': 'h', 'at_least': 1}, run) == (None, 'not measured')
    assert T.evaluate({'kind': 'known', 'family': 'f', 'field': 'lo'}, run) == (True, 'lo unknown at 0 of 3 members')
    assert T.evaluate({'kind': 'known', 'family': 'g', 'field': 'lo'}, run) == (
        False, 'lo unknown at 3 of 3 members; first at k=1: None')
    held = {'f': growth.summarize({'axis': 'k', 'point': {}, 'example': '', 'members': [
        member(x, held=100 * x * x) for x in (1, 2, 4, 8)]})}
    assert T.evaluate({'kind': 'order', 'family': 'f', 'stage': 'held', 'max': 0.25}, held) == (False, 'held order 2.0')


def test_lo_past_a_double_is_compared_by_its_exact_exponent_and_its_mantissa():
    assert T.tight({'alpha': '3.555504153e+3815970386816001547', 'lo': '3.555504153e+3815970386816001547'})
    assert not T.tight({'alpha': '3.555504153e+3815970386816001547', 'lo': '1.000000000'})
    assert not T.tight({'alpha': '2.000000000', 'lo': 'unknown'}) and T.log10('unknown') is None
    # a factor of ten apart at an exponent of 10^9, and a factor 1.0001: neither is tight (a log10 within a relative
    # 1e-8 of the exponent's took both); equal ones across a mantissa's decade are
    assert not T.tight({'alpha': '1.000000000e+1000000000', 'lo': '1.000000000e+999999999'})
    assert not T.tight({'alpha': '1.000100000e+1000000000', 'lo': '1.000000000e+1000000000'})
    assert T.tight({'alpha': '1.000000000e+1000000000', 'lo': '10.00000000e+999999999'})
    assert T.scientific('35.5e+3') == (3.55, 4) and T.scientific('0') is None


def test_the_targets_name_families_and_kinds_that_exist():
    table = growth_families.families()
    for target in json.loads(T.TARGETS.read_text())['targets']:
        target_kinds = ('cap', 'order', 'same', 'tight', 'flat', 'known')
        assert target['family'] in table and target['kind'] in target_kinds, target
        assert target.get('as', target['family']) in table and target['name'] and target['step'], target


def test_a_family_is_valued_where_its_source_stays_small_in_the_value():
    table = growth_families.families()
    assert not table['written_out_copies']['valued'] and not table['matrix_product_of_copies_shift']['valued']
    assert not table['product_of_factors']['valued'] and not table['width_cube_of_index_plus_one']['valued']
    assert table['power_of_index_plus_one']['valued'] and table['power_of_index_plus_one_symbolic']['valued'] and table['sum_value_half']['valued']


def test_a_members_point_sets_the_familys_parameter_to_its_value():
    table = growth_families.families()
    assert growth_families.point_of(table['power_of_index_plus_one'], 64) == {'n': 4}
    assert growth_families.point_of(table['power_of_index_plus_one_symbolic'], 64) == {'n': 3, 'm': 64}
    assert growth_families.point_of(table['width_cube_of_index_plus_one'], 8) == {'n': 8}
    assert growth_families.point_of(table['sum_value_half'], 1024) == {'N': 4, 'M': 1024}
