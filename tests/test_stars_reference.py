"""The star route's reference checks, ported: the model of
tests/stars_reference.py against eval/oracles.py. They check the stars' identities, not a compiler route (the stars are not
built).

1. The stars sum to H', column by column, against `hubbard_column`; t -> -t and u -> -u are other operators.
2. The rotation cascade on the five target sites equals the star at site (1, 1), spin up; u = 2t in the circuit against
   u = t in the star is not.
3. The controlled fermionic transposition built from gates (one AND, CNOTs, CZ strings) equals its definition.
4. The five members of B(p) pairwise anticommute and B(p)^2 = c^2: the star at (x, y) has norm one."""
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eval'))
import oracles  # noqa: E402
import stars_reference as S  # noqa: E402


def stars_sum(lat, st, t, u):
    """The stars' sum for the program's Hamiltonian, hopping +t: tests/stars_reference.py's star models hopping -t,
    so it is taken at -t (lambda depends on t^2 only)."""
    lam = math.sqrt(t * t + u * u / 64)
    total = {}
    for x in range(lat.L):
        for y in range(lat.L):
            for sig in (0, 1):
                for k, v in S.star_ref(lat, {st: 1.0}, x, y, sig, -t, u).items():
                    S.add(total, k, lam * v)
    return total


@pytest.mark.parametrize('L, n', [(4, 6), (8, 2)])
def test_the_stars_sum_to_the_hubbard_column(L, n):
    rng = random.Random(5)
    lat = S.Lat(L)
    for _ in range(n):
        st = rng.getrandbits(lat.N)
        for u in (4.0, 8.0):
            total = stars_sum(lat, st, 1.0, u)
            assert S.diff(total, oracles.hubbard_column(L, 1.0, u, st)) < 1e-9
            assert S.diff(total, oracles.hubbard_column(L, -1.0, u, st)) > 0.1
            assert S.diff(total, oracles.hubbard_column(L, 1.0, -u, st)) > 0.1


def test_the_rotation_cascade_is_the_star_at_the_middle_site():
    rng = random.Random(6)
    lat = S.Lat(8)
    for _ in range(8):
        st = rng.getrandbits(lat.N)
        for u in (4.0, 8.0):
            assert S.diff(S.local_action(lat, {st: 1.0}, 1.0, u),
                          S.star_ref(lat, {st: 1.0}, 1, 1, 0, 1.0, u)) < 1e-9
        assert S.diff(S.local_action(lat, {st: 1.0}, 1.0, 2.0), S.star_ref(lat, {st: 1.0}, 1, 1, 0, 1.0, 1.0)) > 0.01


def test_the_controlled_transposition_from_gates_is_its_definition():
    rng = random.Random(7)

    def gates(st, c, i, j):
        get = lambda s, k: (s >> k) & 1
        st ^= get(st, j) << i
        w = c & get(st, i)
        ph = (c & get(st, j)) ^ (get(st, j) & w)
        for k in range(min(i, j) + 1, max(i, j)):
            ph ^= w & get(st, k)
        st ^= w << j
        assert w == c & get(st, i)
        st ^= get(st, j) << i
        return (-1 if ph else 1), st

    for _ in range(3000):
        st, (i, j), c = rng.getrandbits(12), rng.sample(range(12), 2), rng.getrandbits(1)
        assert (S.fsw(st, i, j) if c else (1, st)) == gates(st, c, i, j)


def test_the_star_is_a_reflection():
    """B(p)^2 = c^2: the star's V applied twice is the identity on a state, for every branch of a 4 x 4 torus."""
    rng = random.Random(8)
    lat = S.Lat(4)
    for x in range(4):
        for y in range(4):
            for sig in (0, 1):
                st = rng.getrandbits(lat.N)
                once = S.star_ref(lat, {st: 1.0}, x, y, sig, 1.0, 4.0)
                twice = {}
                for k, a in once.items():
                    for k2, b in S.star_ref(lat, {k: 1.0}, x, y, sig, 1.0, 4.0).items():
                        S.add(twice, k2, a * b)
                assert S.diff(twice, {st: 1.0}) < 1e-9
