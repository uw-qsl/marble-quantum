"""Connect the source generator to the independent matrix and circuit checks."""
from __future__ import annotations

import functools
import heapq
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import frontier_soundness as F
from generators import variants as V
from variant_realizations import constructions, keys
from marble_quantum.syntax import core_mlir_read
from marble_quantum.types import rtypes
from marble_quantum.types.sizes import exponent_of_two

SEED = 87  # the reproducible campaign in this suite; the entry point also accepts other seeds
NORMAL_FORM = 'normal form differs'
RULE_RESULT = 'reduction rule result differs'
CONSTRUCTION, REDUCTION, EXPLORATION = 'construction', 'reduction', 'exploration'


def subjects() -> dict[str, list[str]]:
    return {REDUCTION: F.compiler.rules(),
            EXPLORATION: F.compiler.exploration_rule_names()}


def targets(point: dict) -> dict:
    return {p: [str(v)] for p, v in point.items()}


def fired(report: dict, field: str) -> set[str]:
    return {name for name, count in (report.get('trace') or {}).get(field, {}).items() if count}


def non_power_of_two(axes: list, point: dict) -> bool:
    for axis in axes:
        try:
            extent = rtypes.count(axis, point)
        except F.MarbleError:  # extent itself is beyond what the frontend can form
            continue
        if extent > 0 and extent & (extent - 1):
            return True
    return False


def sizes(prog) -> list[dict]:
    """Visit neighbours of the inferred minima in increasing total offset. Reuse the corpus walk for
    coupled constraints. Keep the first three points and the first non-power-of-two extent, if found.
    """
    domain, given = prog.domain(), prog.given_values()
    free = tuple(p for p in reversed(prog.parameters) if p not in given)
    least = {p: domain.minima.get(p, 0) for p in free} | given
    axes = [axis for shape in (prog.result_type.inp, prog.result_type.out) for axis in rtypes.axes(shape)
            if exponent_of_two(axis.size) is None]
    pending = [(0, ())]
    smallest, non_power = [], None
    for _ in range(F.C.WALK):
        if not pending:
            break
        distance, offsets = heapq.heappop(pending)
        point = least.copy()
        for index in offsets:
            point[free[index]] += 1
        try:
            domain.check(point)
        except F.MarbleError:
            pass
        else:
            if len(smallest) < F.C.SIZES:
                smallest.append(point)
            if non_power is None and non_power_of_two(axes, point):
                non_power = point
            if len(smallest) == F.C.SIZES and (not axes or non_power is not None):
                break
        for index in range(offsets[-1] if offsets else 0, len(free)):
            heapq.heappush(pending, (distance + 1, (*offsets, index)))
    if non_power is not None and non_power not in smallest:
        smallest.append(non_power)
    return smallest


@functools.cache
def base_family(base: Path, seed: int = SEED) -> tuple[list[dict], list[V.Variant], dict]:
    source = base.read_text()
    name = str(base)
    prog = F.marble.check_source(source, name, path=base)
    _, consts = F.program_sizes(prog, source)
    points = sizes(prog)
    if not points:
        raise ValueError(f'{base}: no admitted size in the domain walk')
    return points, V.family(source, prog, name, seed), consts


@dataclass
class Result:
    variant: V.Variant
    observed: F.Observed
    covered: dict[str, set[str]] = field(default_factory=dict)
    normal_forms: int = 0
    isolated_forms: int = 0


def compare_form(before, form: str, point: dict, consts: dict) -> str:
    """Compare both denotations at the exact size and const values used for the circuit check."""
    after = core_mlir_read.read(form)
    values = {name: Fraction(value) for name, value in consts.items()}
    expected = F.marble.evaluate_with_doubles(before, point, values)
    actual = F.marble.evaluate_with_doubles(after, {p: point[p] for p in after.parameters}, values)
    if expected.rows != actual.rows or expected.columns != actual.columns:
        return 'the read-back row or column values differ'
    return F.denotation_difference(actual.matrix, expected.matrix)


def check_form(result: Result, prog, form: str, consts: dict, kind: str, name: str) -> bool:
    observed = result.observed
    try:
        difference = compare_form(prog, form, observed.point, consts)
    except F.MarbleError as error:
        observed.unchecked.append(F.Unchecked(name, f'cannot compare read-back denotation: {error.code}: {error.message}'))
        return False
    if difference:
        observed.findings.append(F.Finding(kind, name, difference))
    return True


def check_variant(base: Path, variant: V.Variant, point: dict, consts: dict, isolated=()) -> Result:
    """Check all frontier members, the whole normal form, and any explicitly named isolated reductions."""
    try:
        prog = F.marble.check_source(variant.source, str(base), path=base)
        observed = F.check_at(prog, point, consts, check_counts=True)
    except F.MarbleError as error:
        return Result(variant, F.Observed(point, 'refused', message=f'{error.code}: {error.message}'))
    result = Result(variant, observed)
    if observed.status != 'compiled':
        return result
    # A member's alpha may be unknown. A construction earns coverage from a member whose alpha was compared.
    # Comparing a wrong result still counts as checking it, and its separate fault row remains mandatory.
    result.covered[CONSTRUCTION] = {
        part for member in observed.report['frontier'] if F.decimal(member['alpha']['decimal'][0]) not in
        (None, F.MALFORMED) for part in keys(member)
    }
    result.covered[EXPLORATION] = fired(observed.report, 'explorationRules')
    result.covered[REDUCTION] = set()
    core = F.core_mlir.program(prog)
    try:
        normal = F.compiler.normalize(core, {p: str(v) for p, v in point.items()})
        if check_form(result, prog, normal, consts, NORMAL_FORM, 'normal form'):
            result.normal_forms += 1
            result.covered[REDUCTION].update(fired(observed.report, 'rules'))
        for rule in sorted(set(isolated) - result.covered[REDUCTION]):
            alternative, applications = F.compiler.apply_rule(core, rule)
            if applications and check_form(result, prog, alternative, consts, RULE_RESULT, rule):
                result.isolated_forms += 1
                result.covered[REDUCTION].add(rule)
    except F.compiler.CompilerError as error:
        message = F.C.refusal(str(error))
        if F.C.is_compiler_fault(message):
            observed.findings.append(F.Finding(F.INTERNAL_ERROR, '', message))
        else:
            observed.unchecked.append(F.Unchecked('reduction', f'cannot read reduction: {message}'))
    return result


def check_family(base: Path, seed: int = SEED, *, isolated=()) -> list[Result]:
    """Run the whole family of one base, including generated variants that decline or select other constructions."""
    points, variants, consts = base_family(base, seed)
    results = [check_variant(base, variant, point, consts, isolated) for variant in variants for point in points]
    source = base.read_text()
    if F.hand_matrix(source) is not None:
        # The hand matrix describes the original source alone; edits can change its entries.
        _, observations = F.check_program(base, check_counts=True)
        original = V.Variant('base', 'unedited', source)
        results.extend(Result(original, observed) for observed in observations)
    return results
