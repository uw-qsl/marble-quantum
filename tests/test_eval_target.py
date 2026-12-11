"""tools/eval_target.py: a target of the ledger at a size (a fraction, a decimal, an expression in the parameters and
consts, a condition on a parameter) and the rule by which a frontier meets it: the coarser of the target's and the
α's last written place, no other tolerance; and the reasons a target is not comparable."""
from fractions import Fraction

import pytest

import eval_target as T


def frontier(*alphas, lo='unknown'):
    return [{'alpha': a, 'lo': lo, 'realization': f'α {a}'} for a in alphas]


def value(alpha='', size=None, consts=None, decimal=''):
    return T.read({'alpha': alpha, 'decimal': decimal}, size or {}, consts or {})


def test_a_decimal_is_exact_to_its_last_place_and_a_fraction_exact():
    assert value(decimal='4.3934') == T.Value(Fraction(43934, 10000), Fraction(1, 10000))
    assert value(decimal='3/2') == T.Value(Fraction(3, 2), Fraction(0))
    assert value(decimal='12').unit == 0
    assert T.unit_of('139.4566778621') == Fraction(1, 10 ** 10)
    assert T.unit_of('unknown') == 0 and T.unit_of('') == 0


@pytest.mark.parametrize('alpha,size,consts,want', [
    ('4^(n + 1)', {'n': 2}, {}, 64),
    ('2 sigma^2 N^2 + r', {'N': 5}, {'sigma': '1/5', 'r': '1/20'}, Fraction(2 * 25, 25) + Fraction(1, 20)),
    ('(N - 1) x', {'N': 3}, {'x': '2'}, 4),
    ('n sqrt(J^2 + h^2)', {'n': 4}, {'J': '3', 'h': '4'}, 20),
    ('n sqrt(J^2 + h^2)', {'n': 3}, {'J': '1', 'h': '1'}, Fraction(3 * 2 ** 0.5)),
    ('18 L / 5 for even L', {'L': 4}, {}, Fraction(72, 5)),
    ('3 L for odd L', {'L': 5}, {}, 15),
    ('-n + 2^-1', {'n': 1}, {}, Fraction(-1, 2)),
])
def test_an_expression_is_evaluated_at_the_size_and_consts(alpha, size, consts, want):
    got = value(alpha, size, consts)
    assert got.number is not None and abs(float(got.number) - float(want)) < 1e-12 and got.unit == 0


def test_a_condition_the_size_fails_gives_no_value():
    for alpha, size, parity in [('18 L / 5 for even L', {'L': 3}, 'even'), ('3 L for odd L', {'L': 4}, 'odd')]:
        got = value(alpha, size)
        assert got.number is None and got.why == f'it holds for {parity} L only'
    assert 'no parameter' in value('L for even M', {'L': 2}).why


@pytest.mark.parametrize('alpha', ['windows at each n', '2^n times the unit-spacing alpha', 'sigma1 about 4 b 4^n: x',
                                   '__import__(os)', 'n**2**', '2 +', '(-8)^(1/3)', '1/0', '10^10^10^10'])
def test_text_that_is_no_arithmetic_has_no_value_and_runs_nothing(alpha):
    got = value(alpha, {'n': 1}, {})
    assert got.number is None and got.why


def test_met_names_the_value_it_compares():
    assert T.met({'kind': 'exact', 'alpha': '(N - 1) x'}, frontier('4.00000000'), {'N': 3}, {'x': '2'})[0] == 'met'
    assert T.met({'kind': 'exact', 'alpha': '(N - 1) x'}, frontier('5.00000000'), {'N': 3}, {'x': '2'})[0] == 'missed'
    assert T.met({'kind': 'exact', 'alpha': '18 L / 5 for even L'}, frontier('14.40000000'), {'L': 4})[0] == 'met'
    status, _ = T.met({'kind': 'exact', 'alpha': '18 L / 5 for even L'}, frontier('14.4'), {'L': 3})
    assert status.startswith('not comparable') and 'even' in status
    assert T.met({'kind': 'exact', 'decimal': '3/2'}, frontier('1.50000000'))[0] == 'met'
    assert T.met({'kind': 'exact', 'alpha': 'n sqrt(J^2 + h^2)'}, frontier('2.82842712'), {'n': 2}, {'J': 1, 'h': 1})[0] == 'met'


def test_a_target_with_few_digits_is_met_one_unit_above_and_missed_past_it():
    """4.3934: an α of 4.39350000 is one unit (10^-4) above, 4.39350001 past it. Both kinds of reading."""
    for kind in ('at most', 'at most + tau'):
        assert T.met({'kind': kind, 'decimal': '4.3934'}, frontier('4.39340000'))[0] == 'met'
        assert T.met({'kind': kind, 'decimal': '4.3934'}, frontier('4.39350000'))[0] == 'met'
        assert T.met({'kind': kind, 'decimal': '4.3934'}, frontier('4.39350001'))[0] == 'missed'
    assert T.met({'kind': 'at most', 'decimal': '4.4491'}, frontier('9', '4.4492'))[0] == 'met'
    assert T.met({'kind': 'exact', 'decimal': '4.4491'}, frontier('4.4490'))[0] == 'met'
    assert T.met({'kind': 'exact', 'decimal': '4.4491'}, frontier('4.4489'))[0] == 'below'
    assert T.met({'kind': 'exact', 'decimal': '4.4491'}, frontier('4.4493'))[0] == 'missed'


def test_the_alphas_own_rounding_widens_the_slack_and_an_integer_target_is_exact():
    """α printed to 3 places is only known to 10^-3; a target of 10 places is not met tighter than that. A target
    written as an integer has no unit of its own, so it is exact up to the α's."""
    assert T.met({'kind': 'exact', 'decimal': '1.2345678912'}, frontier('1.235'))[0] == 'met'
    assert T.met({'kind': 'exact', 'decimal': '1.2345678912'}, frontier('1.236'))[0] == 'missed'
    assert T.met({'kind': 'at most', 'decimal': '5'}, frontier('5.00000001'))[0] == 'met'
    assert T.met({'kind': 'at most', 'decimal': '5'}, frontier('5.0000002'))[0] == 'missed'


def test_a_lower_bound_is_sound_while_lo_and_alpha_keep_to_it():
    lo = T.met({'kind': 'lower bound', 'decimal': '5.7900'}, frontier('7.2', lo='5.79010000'))
    assert lo[0] == 'sound'
    assert T.met({'kind': 'lower bound', 'decimal': '5.7900'}, frontier('7.2', lo='5.79020000'))[0] == 'LO PAST σ₁'
    assert T.met({'kind': 'lower bound', 'decimal': '5.7900'}, frontier('5.70000000', lo='5.50000000'))[0] == 'ALPHA BELOW σ₁'
    status, _ = T.met({'kind': 'lower bound', 'decimal': '5.79'}, frontier('7.2'))
    assert status == 'not comparable: the report has no certified lo'


def test_reasons_a_target_is_not_comparable():
    cases = [({'kind': 'expression', 'alpha': 'windows at each n', 'decimal': ''}, frontier('1.0'), 'description'),
             ({'kind': 'other', 'decimal': '1.5'}, frontier('1.5'), 'kind "other"'),
             ({'kind': 'exact', 'decimal': '1.5'}, [], 'no numeric alpha'),
             ({'kind': 'exact', 'decimal': '1.5'}, frontier('unknown'), 'no numeric alpha'),
             ({'kind': 'exact', 'alpha': 'sigma1', 'decimal': ''}, frontier('1.5'), 'description')]
    for target, members, reason in cases:
        status, _ = T.met(target, members, {'n': 1}, {})
        assert status.startswith('not comparable') and reason in status, (target, status)


def head(lo, tight='yes', bounded='yes', low='1.000000000', high='1.131370850', hi='141.4213562'):
    return [{'alpha': '141.4213562', 'hi': hi, 'lo': lo, 'realization': 'x', 'ratio': {'low': low, 'high': high},
             'verdicts': {'tight': {'verdict': tight}, 'bounded': {'verdict': bounded}}}]


GATE = {'kind': 'lower bound', 'alpha': '5 n / 4', 'decimal': '', 'rule': 'the product state (1/2, 0, √3/2)',
        'threshold': {'n': 3}, 'tight': 'yes', 'ratio_at_most': '1.13137'}


def test_a_gate_is_reached_by_the_lo_at_the_closed_form_or_above_it():
    assert T.met(GATE, head('125.0000000'), {'n': 100})[0] == 'reached'
    assert T.met(GATE, head('125.0000001'), {'n': 100})[0] == 'reached'  # a stronger rule is welcome
    assert T.met(GATE, head('124.99990'), {'n': 100})[0] == 'short'
    assert T.met(GATE, head('unknown'), {'n': 100})[0] == 'lo unknown'
    # the lo's own last place is the slack: 125 printed to 3 places is known to 10^-3
    assert T.met(GATE, head('124.999'), {'n': 100})[0] == 'reached'
    assert T.met(GATE, head('124.98'), {'n': 100})[0] == 'short'


def test_a_gate_below_its_threshold_is_not_compared():
    status, _ = T.met(GATE, head('1.25'), {'n': 1})
    assert status.startswith('not comparable') and 'threshold' in status
    assert T.met(GATE, head('3.75'), {'n': 3})[0] == 'reached'


def test_a_gate_names_the_verdict_or_the_ratio_it_misses():
    assert T.met(GATE, head('125.0', tight='unknown'), {'n': 100})[0] == 'not tight (unknown)'
    assert T.met(GATE, head('125.0', tight='no'), {'n': 100})[0] == 'not tight (no)'
    assert T.met(GATE, head('125.0', high='1.131371'), {'n': 100})[0] == 'reached'  # one unit of 10^-5 above
    assert T.met(GATE, head('125.0', high='1.131390'), {'n': 100})[0].startswith('ratio')
    assert T.met(GATE, head('125.0', high='unknown'), {'n': 100})[0].startswith('ratio')
    bounded = {**GATE, 'bounded': 'no'}
    assert T.met(bounded, head('125.0', bounded='yes'), {'n': 100})[0] == 'not bounded (yes)'
    assert T.met(bounded, head('125.0', bounded='no'), {'n': 100})[0] == 'reached'


def test_a_gates_ratio_can_be_an_interval_to_the_places_written():
    gate = {'kind': 'lower bound', 'alpha': '4', 'rule': 'x', 'ratio_between': ['1.009448', '1.009452']}
    assert T.met(gate, head('4.0', low='1.009448', high='1.009452'), {})[0] == 'reached'
    assert T.met(gate, head('4.0', low='1.0094485', high='1.0094515'), {})[0] == 'reached'
    assert T.met(gate, head('4.0', low='1.009400', high='1.009452'), {})[0].startswith('ratio')
    assert T.met(gate, head('4.0', low='1.009448', high='1.009460'), {})[0].startswith('ratio')


def test_a_lower_bound_without_a_rule_keeps_its_sigma1_reading():
    """The ledger's older σ₁ lower bounds are checked by the same rule: sound while lo and α keep to them."""
    assert T.met({'kind': 'lower bound', 'decimal': '5.7900'}, frontier('7.2', lo='5.79010000'))[0] == 'sound'


def test_a_report_value_in_scientific_notation_has_the_unit_of_its_last_digit():
    assert T.unit_of('6.427752177e+60') == Fraction(10) ** 51
    assert T.unit_of('1.5E-3') == Fraction(1, 10 ** 4)
    assert T.unit_of('4.000') == Fraction(1, 1000)
    # 4^101 against a lo printed to ten digits: reached, the unit of 6.427752177e+60 being 10^51
    gate = {'kind': 'lower bound', 'alpha': '4^(n + 1)', 'rule': 'x'}
    assert T.met(gate, head('6.427752177e+60', hi='1e70'), {'n': 100})[0] == 'reached'
    assert T.met(gate, head('6.4276e+60', hi='1e70'), {'n': 100})[0] == 'short'


def test_a_lo_above_sigma1_is_a_bug_not_a_stronger_rule():
    """The tfim ring's gate at n = 100: the closed form 125, σ₁ ≈ 127.3, α 141.42. Without a σ₁ reference the report's hi (here its α) is the
    limit; a gate whose closed form is σ₁ itself (`upper`: "same") must not be exceeded by more than its digits."""
    assert T.met(GATE, head('130.0000000'), {'n': 100})[0] == 'reached'  # hi 141.42: nothing above it is known
    assert T.met(GATE, head('142.0000000'), {'n': 100})[0] == 'LO PAST σ₁'
    assert T.met(GATE, head('130.0', hi='126.5'), {'n': 100})[0] == 'LO PAST σ₁'  # the report's own hi
    exact = {**GATE, 'upper': 'same'}
    assert T.met(exact, head('125.0000000'), {'n': 100})[0] == 'reached'
    assert T.met(exact, head('125.0000001'), {'n': 100})[0] == 'reached'  # one unit of its last place
    assert T.met(exact, head('125.03'), {'n': 100})[0] == 'LO PAST σ₁'
    assert T.met(exact, head('130.0000000'), {'n': 100})[0] == 'LO PAST σ₁'
    bounded = {**GATE, 'upper': '5 n / 4 + 2.3'}  # an explicit upper expression
    assert T.met(bounded, head('127.3'), {'n': 100})[0] == 'reached'
    assert T.met(bounded, head('128'), {'n': 100})[0] == 'LO PAST σ₁'
