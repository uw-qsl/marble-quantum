"""Where an error inside a type alias is placed: at the alias's outermost use, with the chain of
expansions that brought it there, the way the checker's walk goes (diagnostics.walked). Every type the
checker walks is walked that way, so an error in a subset's condition keeps the alias's frame, not only the condition's
own placement."""
import pytest

import marble_quantum as marble
from marble_quantum.diagnostics import MarbleError

BAD = 'x + [| 1 | i, j : Range 2 |] == 0'  # `+` of a scalar Index and a matrix, inside the condition
UNIT = '[| 1 | i, j : Range 2 |]'

CASES = [
    ('a sum over the alias', f'param N\ntype S = {{x : Range N | {BAD}}}\nsum k : S. {UNIT}\n',
     (3, 9), ['in the expansion of `S`, used here', 'the expression is at <p>:2:25']),
    ('a comprehension over the alias', f'param N\ntype S = {{x : Range N | {BAD}}}\n[| 1 | i : S, j : Range 2 |]\n',
     (3, 12), ['in the expansion of `S`, used here', 'the expression is at <p>:2:25']),
    ('an alias of the alias', f'param N\ntype S = {{x : Range N | {BAD}}}\ntype U = S * Range 2\nsum k : U. {UNIT}\n',
     (4, 9), ['in the expansion of `U`, used here', 'in the expansion of `S`, used at <p>:3:10',
              'the expression is at <p>:2:25']),
    ('two aliases sharing a definition, the second wrong',
     f'param N\ndef g(x) = x + 1\ntype S = {{x : Range N | g(x) == 0}}\ntype T = {{x : Range N * Range 2 | g(x) == 0}}\n'
     f'(sum k : S. {UNIT}) + (sum k : T. {UNIT})\n',
     (5, 50), ['in the expansion of `T`, used here', 'in the expansion of `g`, used at <p>:4:35',
               'the expression is at <p>:2:12']),
    ('a condition not a Bool', f'param N\ntype S = {{x : Range N | x + 1}}\nsum k : S. {UNIT}\n',
     (3, 9), ['in the expansion of `S`, used here', 'the expression is at <p>:2:25']),
    ('a prod over the alias', f'param N\ntype S = {{x : Range N | x + 1}}\nprod k : S. {UNIT}\n',
     (3, 10), ['in the expansion of `S`, used here', 'the expression is at <p>:2:25']),
    ('a dsum over the alias', f'param N\ntype S = {{x : Range N | x + 1}}\ndsum k : S. {UNIT}\n',
     (3, 10), ['in the expansion of `S`, used here', 'the expression is at <p>:2:25']),
    ('the alias inside a definition', f'param N\ntype S = {{x : Range N | x + 1}}\ndef A = sum k : S. {UNIT}\nA\n',
     (4, 1), ['in the expansion of `A`, used here', 'in the expansion of `S`, used at <p>:3:17',
              'the expression is at <p>:2:25']),
    ('the alias the second operand', f'param N\ntype S = {{x : Range N | x + 1}}\n'
     f'(sum k : Range 2. {UNIT}) + (sum k : S. {UNIT})\n',
     (3, 56), ['in the expansion of `S`, used here', 'the expression is at <p>:2:25']),
    ('a negative exponent in the alias', f'param N\ntype S = Range (2 ^ (0 - 1))\nsum k : S. {UNIT}\n',
     (3, 9), ['in the expansion of `S`, used here', 'the expression is at <p>:2:16']),  # the power, 2 ^ (0 - 1)
    ('an empty Range in the alias', f'param N\ntype S = Range 0\nsum k : S. {UNIT}\n',
     (3, 9), ['in the expansion of `S`, used here', 'the expression is at <p>:2:10']),
]


@pytest.mark.parametrize('name, source, at, notes', CASES, ids=[c[0] for c in CASES])
def test_an_error_in_a_type_alias_is_placed_at_its_use(name, source, at, notes):
    with pytest.raises(MarbleError) as err:
        marble.check_source(source, '<p>')
    located = err.value.located()
    assert err.value.code == 'type'
    assert (located.line, located.col) == at
    assert err.value.all_notes() == notes
