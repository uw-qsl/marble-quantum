"""Counted worst-shape ladders for the exact Walsh classifier."""
import pytest

from growth_targets import LINEAR_ORDER, order
from selection_coverage import compiled
from test_table_work import literal_diagonal, table_alpha
from work_measure import work


def sign(mask):
    return 1 - 2 * (mask.bit_count() % 2)


def hyperplane_graphs(side):
    extent = 2 * side**2
    return [group + 1 if sign(group & low) == sign(bit) else -extent
            for group in range(side) for low in range(side) for bit in range(2)]


def signed_cosets(side):
    return [sign(group & low) * (group + 1) for group in range(side) for low in range(side)]


def crossed_cosets(side, spikes):
    extent = (8 if spikes else 2) * side**2
    values = []
    for plane in range(1 + spikes):
        for half in range(2):
            for bit in range(1 + spikes):
                for high in range(side):
                    for low in range(side):
                        group, variable = (low, high) if half else (high, low)
                        if group == side - 1 or (plane and (half or low)):
                            values.append(-extent)
                        elif plane:
                            values.append(group + 1)
                        else:
                            values.append(sign(bit ^ (group & variable)) * (group + 1))
    return values


@pytest.mark.parametrize("family, widths", (
    ("graphs", range(3, 9)),
    ("signed", range(4, 9)),
    ("crossed", range(3, 8)),
    ("spikes", range(3, 8)),
))
def test_exact_walsh_shape_work_is_subquadratic(family, widths):
    ladder = []
    for width in widths:
        side = 1 << width
        if family == "graphs":
            values = hyperplane_graphs(side)
        elif family == "signed":
            values = signed_cosets(side)
        else:
            values = crossed_cosets(side, family == "spikes")
        extent = len(values)
        report = compiled(literal_diagonal(values), {"largest_table": extent, "construction_plan_size": 1})
        assert table_alpha(report) == [str(side if family == "signed" else extent)]
        if family == "graphs":
            [table] = [m for m in report["frontier"] if m["realization"] == "diagonal⟨table⟩"]
            assert extent // 2 <= int(table["r"]["at"][0]) <= extent // 2 + side
        # Use general n^(3/2) log n work for bounded words. The shared-zero ladder still checks n log n.
        ladder.append((extent**1.5 * (extent.bit_length() - 1), work(report)))
    assert order(ladder) <= LINEAR_ORDER, ladder
