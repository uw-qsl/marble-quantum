"""Symbolic test vectors account for the mass of whole rows and columns."""
from decimal import Decimal, localcontext
from itertools import product

import numpy as np
import pytest

from test_certificate_growth import alpha_certificate, assert_work_growth, compile_report, EXPONENTS


@pytest.mark.parametrize("comparison, shift", [("<", -2), ("<", 0), ("<=", 0), ("<=", 2), (">", 3)])
@pytest.mark.parametrize("size", [3, 5, 12])
def test_affine_order_masks(comparison, shift, size):
    text = f"[i {comparison} j + ({shift})]"
    compare = {"<": int.__lt__, "<=": int.__le__, ">": int.__gt__}[comparison]
    matrix = np.array([[int(compare(i, j + shift)) for j in range(size)] for i in range(size)])
    check_small(f"[| {text} | i,j : Range {size} |]", matrix)


ENTRIES = [
    ("i >> 1", lambda i, j: i >> 1, ""),
    ("j mod 3", lambda i, j: j % 3, ""),
    ("bit(i xor j, 2)", lambda i, j: ((i ^ j) >> 2) & 1, ""),
    ("w[i mod 4]", lambda i, j: (1, 3, -1, 2)[i % 4],
     "table w : Range 4 -> Index = (1, 3, -1, 2)\n"),
    ("(-1)^parity(i & j)", lambda i, j: (-1) ** (i & j).bit_count(), ""),
]


@pytest.mark.parametrize("entries, value, preamble", ENTRIES, ids=[case[0] for case in ENTRIES])
@pytest.mark.parametrize("size", [5, 8, 13])
def test_test_vector_bounds_for_entries(entries, value, preamble, size):
    matrix = np.array([[value(i, j) for j in range(size)] for i in range(size)])
    check_small(f"{preamble}[| {entries} | i,j : Range {size} |]", matrix)


def check_small(source, matrix):
    proof = alpha_certificate(compile_report(source, {}))
    mass = abs(matrix.sum()) / np.sqrt(matrix.size)
    if np.all(np.abs(matrix) == 1):
        mass = max(mass, np.sqrt(matrix.shape[1]))
    lo = float(proof["lo"]["decimal"]) if proof["lo"]["decimal"] != "unknown" else 0.0
    assert lo <= np.linalg.norm(matrix, 2) + 1e-8
    assert lo >= mass * (1 - 1e-9)


@pytest.mark.parametrize("entries", ["[i < j]", "[i <= j+2]", "i >> 1", "j mod 3",
                                     "bit(i xor j, 2)", "w[i mod 4]", "(-1)^parity(i & j)"])
@pytest.mark.parametrize("spelling", ["Qubits", "Range"])
def test_symbolic_mass_through_large_registers(entries, spelling):
    reports = []
    for exponent in EXPONENTS:
        n = 1 << exponent
        preamble = "table w : Range 4 -> Index = (1, 3, -1, 2)\n" if entries.startswith("w[") else ""
        if spelling == "Qubits":
            source, sizes = "param n >= 3\n", {"n": exponent}
            register = "Qubits n"
        else:
            source, sizes = "param N >= 8\n", {"N": n}
            register = "Range N"
        report = compile_report(f"{source}{preamble}[| {entries} | i,j : {register} |]", sizes)
        with localcontext() as ctx:
            ctx.prec = 80
            except_last_residue = (0, 0, 1)[n % 3]
            lower = {
                "[i < j]": Decimal(n - 1) / 2, "[i <= j+2]": Decimal(n + 1) / 2,
                "i >> 1": Decimal(n) * (n - 2) / 4,
                "j mod 3": Decimal(3 * (n // 3) + except_last_residue),
                "bit(i xor j, 2)": Decimal(n) / 2, "w[i mod 4]": Decimal(5 * n) / 4,
                "(-1)^parity(i & j)": Decimal(n).sqrt(),
            }[entries]
            assert Decimal(alpha_certificate(report)["lo"]["decimal"]) >= lower * Decimal("0.999999999")
        reports.append(report)
    assert_work_growth(reports)


@pytest.mark.parametrize("a, b", list(product([4, 7], [3, 5])))
def test_tensor_products_use_the_factors_test_vectors(a, b):
    source = (f"[| [i < j] | i,j : Range {a} |] kron "
              f"[| 1 + (i mod 3) | i,j : Range {b} |]")
    matrix = np.kron(np.triu(np.ones((a, a)), k=1), [[1 + i % 3 for j in range(b)] for i in range(b)])
    check_small(source, matrix)
