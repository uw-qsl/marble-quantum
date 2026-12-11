"""Domain.check at a target size (the CLI's error[domain] before compiling): a constraint the decider proves for every
value at or above the minima holds there without being evaluated. `Qubits (2 * L * L)` needs 2^(2L²) >= 1, which at
L = 2^100 is a number of 2^201 bits: substituting it would never end, where the compiler decides it exactly. A constraint the decider cannot prove for the
whole domain is still evaluated at the point, so a value outside the domain is still error[domain]."""
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError
from marble_quantum.types import domain as D

HUBBARD = '''param L
type Fock = Qubits (2 * L * L)
[| 1 | i, j : Fock |]
'''


def calls_of_holds(monkeypatch) -> list:
    seen = []
    real = D.Constraint.holds

    def spy(self, params):
        seen.append(self.text())
        if ('^' in self.text() or '**' in self.text()) and max(params.values(), default=0) > 2 ** 20:
            raise AssertionError(f'{self.text()} substituted at {params}: it would not end')  # fail, never hang
        return real(self, params)

    monkeypatch.setattr(D.Constraint, 'holds', spy)
    return seen


def test_a_power_of_a_huge_exponent_is_proved_not_evaluated(monkeypatch):
    prog = marble.check_source(HUBBARD, '<hubbard>')
    seen = calls_of_holds(monkeypatch)
    prog.domain().check({'L': 2 ** 100})
    assert not any('^' in t or '**' in t for t in seen), seen  # 2^(2L²) >= 1 never substituted
    prog.domain().check({'L': 1})  # the minimum: the same proof


@pytest.mark.parametrize('source, values', [
    ('param n >= 5\n[| 1 | i, j : Range n |]\n', {'n': 4}),        # below a declared minimum
    ('param n\n[| 1 | i, j : Range (n - 3) |]\n', {'n': 3}),        # an irregular constraint at a point outside it
    ('param n\n[| 1 | i, j : Qubits (n - 3) |]\n', {'n': 2}),       # a Qubits size below 0
])
def test_a_value_outside_the_domain_is_still_refused(source, values):
    prog = marble.check_source(source, '<outside>')
    with pytest.raises(MarbleError) as e:
        prog.domain().check(values)
    assert e.value.code == 'domain'


@pytest.mark.parametrize('source, values', [
    ('param n\n[| 1 | i, j : Range (n - 3) |]\n', {'n': 4}),
    ('param n\n[| 1 | i, j : Qubits (n - 3) |]\n', {'n': 2 ** 100}),  # 2^(n - 3) at n = 2^100: decided at the point
    ('param n\nparam m\n[| 1 | i, j : Qubits (n * m) |]\n', {'n': 2 ** 100, 'm': 2 ** 100}),
])
def test_a_value_inside_the_domain_is_accepted(source, values):
    marble.check_source(source, '<inside>').domain().check(values)
