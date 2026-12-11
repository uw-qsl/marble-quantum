"""How tools/compare_builds.py judges each field of a compile's record: FIELDS maps every field it knows (a path of
the record, `[]` for an entry of the report's frontier, circuits or obligations, `*` for a name such as a rule's or a
parameter's) to its rule. A rule takes the old and the new value and gives the verdict, worse, better or neither (a
change that is neither better nor worse: text, bytes, counters, names), with the reason; equal values give nothing.

Worse, the maintainers' bar for a changed result: a result lost; a headline's α or
α·(T + R) up; an efficient point lost (compare_builds_judge.py's frontier); a written circuit's counts up; a verdict or
a claim weakened (a certificate lost, an exact count turned into a bound, a count turned unknown); a count formula up,
or turned from a closed form into an opaque call; a number the paper quotes changed; work (the meter's steps) grown by
more than a quarter. Better is the same quantities moving the other way. Seconds and memory are never compared: no
record holds them except `seconds`, which IGNORED drops."""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction

import compare_builds_formula as formula
from exact_prices import order

WORK_GROWTH = Fraction(5, 4)  # the maintainers' bar: work grown by more than a quarter is worse (and shrunk so, better)
# A written circuit's deviation from its exact angles (delta, normalizedError) past this is worse: the tolerance the
# corpus's circuits are held to against their matrices (tests/corpus_compile.py, TOLERANCE)
TOLERANCE = Decimal('1e-9')
IGNORED = frozenset({'seconds'})  # wall-clock time: never compared
OUTCOMES = {'compiled': 3, 'refused': 2, 'rejected': 2, 'fault': 1, 'failed': 0}
COUNTS = ('t', 'r', 'qubits', 'gates')
COUNTS_ARE = {'exact': 2, 'upper bounds': 1, 'unknown': 0}
CIRCUIT_FILES = ('file', 'unitaryFile')
PRICE_CELLS = ('at', 'decimal')
DECIDED = ('yes', 'no')


def number(text) -> Decimal | None:
    """A report's number (an integer, a decimal, a decimal with an exponent of any size); None for "unknown", an
    expression or nothing."""
    if isinstance(text, bool) or text is None:
        return None
    try:
        v = Decimal(str(text))
    except InvalidOperation:
        return None
    return v if v.is_finite() else None


def lower(old, new, ctx):
    """A count or an α: less is better, and knowing a value is better than an unknown."""
    a, b = number(old), number(new)
    if a is not None and b is not None:
        if a == b:
            return ('neither', 'the same number written another way') if old != new else None
        return ('better', 'down') if b < a else ('worse', 'up')
    if a is not None:
        return 'worse', 'a number turned unknown'
    if b is not None:
        return 'better', 'an unknown turned a number'
    return ('neither', 'text') if old != new else None


def work(old, new, ctx):
    """The meter's steps, the same on every machine: grown by more than a quarter is worse, shrunk by as much better,
    any other change a counter's."""
    a, b = number(old), number(new)
    if a is None or b is None or a == b:
        return lower(old, new, ctx)
    if Fraction(b) > Fraction(a) * WORK_GROWTH:
        return 'worse', 'grown by more than a quarter'
    if Fraction(b) * WORK_GROWTH < Fraction(a):
        return 'better', 'shrunk by more than a quarter'
    return 'neither', 'a counter, within a quarter'


def constant(old, new, ctx):
    """The tight verdict's constant: less is better where both builds give one (the verdict's own rule judges one
    given or gone)."""
    if number(old) is not None and number(new) is not None:
        return lower(old, new, ctx)
    return ('neither', 'given with the verdict') if old != new else None


def verdict_of_realization(old, new, ctx):
    """A verdict on the headline's realization (tight, α polylog): decided (yes or no) turned undecided is worse, the
    reverse better; yes turned no worse, no turned yes better."""
    if old == new:
        return None
    if old in DECIDED and new not in DECIDED:
        return 'worse', 'a decided verdict turned undecided'
    if new in DECIDED and old not in DECIDED:
        return 'better', 'an undecided verdict decided'
    if old == 'yes' and new == 'no':
        return 'worse', 'yes turned no'
    if old == 'no' and new == 'yes':
        return 'better', 'no turned yes'
    return 'neither', 'text'


def verdict_of_matrix(old, new, ctx):
    """A verdict on the matrix itself (bounded), whatever realizes it: a decided verdict that changes is worse (one
    build is wrong, or lost it), an undecided one decided better."""
    if old == new:
        return None
    if old in DECIDED:
        return 'worse', 'a decided verdict on the matrix changed'
    if new in DECIDED:
        return 'better', 'an undecided verdict decided'
    return 'neither', 'text'


def good_when_true(old, new, ctx):
    if old == new:
        return None
    if old is True:
        return 'worse', 'true turned false'
    return ('better', 'false turned true') if new is True else ('neither', 'text')


def bad_when_true(old, new, ctx):
    if old == new:
        return None
    if new is True:
        return 'worse', 'false turned true'
    return ('better', 'true turned false') if old is True else ('neither', 'text')


def empty_good(old, new, ctx):
    """A list of what did not finish: empty is best."""
    if old == new:
        return None
    if not old:
        return 'worse', 'the search was cut short'
    return ('better', 'the search finished') if not new else ('neither', 'text')


def has_price(count: dict) -> bool:
    return any(number(count.get(field)) is not None for field in PRICE_CELLS)


def legacy_count_claim(member: dict, exact: bool) -> str:
    """The realization-wide flag gives the claim on any numeric counts available at this target."""
    if not any(has_price(member.get(count) or {}) for count in COUNTS):
        return 'unknown'
    return 'exact' if exact else 'upper bounds'


def symbolic_count_claims(old: dict, new: dict, count: str):
    """A legacy exact flag can certify a closed count formula even without a price at this target."""
    members = (old, new)
    if not any(m.get('exact') is True for m in members):
        return None
    cells = [m.get(count) or {} for m in members]
    if all(has_price(cell) for cell in cells) or any(not formula.closed(cell.get('expression')) for cell in cells):
        return None
    return tuple('exact' if m.get('exact') is True or m.get('countsAre') == 'exact' else 'unknown' for m in members)


def counts_are(old, new, ctx):
    """The counts' claim: exact, then upper bounds, then unknown."""
    if old == new:
        return None
    a, b = COUNTS_ARE.get(old), COUNTS_ARE.get(new)
    if a is None or b is None:
        return 'neither', 'text'
    return ('worse', 'a claim weakened') if b < a else ('better', 'a claim strengthened')


def proved(old, new, ctx):
    """An obligation's state; an obligation one build does not ask counts as proved."""
    old, new = old or 'proved', new or 'proved'
    if old == new:
        return None
    if old == 'proved':
        return 'worse', 'no longer proved'
    return ('better', 'now proved') if new == 'proved' else ('neither', 'text')


def outcome(old, new, ctx):
    """compiled, then refused (by the compiler, or rejected at the check), then a compiler fault, then failed (a crash
    or past the hang guard)."""
    if old == new:
        return None
    a, b = OUTCOMES.get(old, -1), OUTCOMES.get(new, -1)
    if a == b:
        return 'neither', 'another refusal'
    return ('worse', 'a result lost' if old == 'compiled' else 'a worse failure') if b < a else \
        ('better', 'a result gained' if new == 'compiled' else 'a better failure')


def written_files(circuit: dict | None, files: dict) -> set[str]:
    """The circuit's file types present in the recording, provided lowering succeeded."""
    if not circuit or circuit.get('refusal'):
        return set()
    return {key for key in CIRCUIT_FILES if circuit.get(key) in files}


def circuit_presence(old: set[str], new: set[str]):
    """Compare presence for a circuit or any subset of its files."""
    if bool(old) != bool(new):
        return ('better', 'the circuit is written') if new else ('worse', 'the circuit is no longer written')
    return None


@dataclass(frozen=True)
class Claim:
    """A number a report states as a bound on σ₁ at a target: its value (`text`: the bound's exact value, or a decimal
    the report rounded outward, itself a bound) and, where known, an enclosure of that value (`low` <= value <=
    `high`)."""
    text: str
    low: Decimal | None = None
    high: Decimal | None = None


@dataclass(frozen=True)
class StatedBounds:
    """Every bound on σ₁ a report's members state at a target (`los`, `his`: each distinct value once), and the
    greatest lower bound's and least upper bound's decimals, the previews the report shows (`lo`, `hi`)."""
    los: tuple[Claim, ...] = ()
    his: tuple[Claim, ...] = ()
    lo: str | None = None
    hi: str | None = None


BALL = re.compile(r'\[\s*([^,\]]+?)\s*,\s*([^\]]+?)\s*\]')


def exceeds(left: Claim, right: Claim) -> bool | None:
    """Whether left's value is greater than right's: by their enclosures where these settle it, else exactly (None
    where exact arithmetic cannot decide)."""
    if left.low is not None and right.high is not None and left.low > right.high:
        return True
    if left.high is not None and right.low is not None and left.high <= right.low:
        return False
    found = order(left.text, right.text)
    return None if found is None else found > 0


def stated_claims(bound: dict, lower: bool) -> list[Claim]:
    """The numbers one bound of a member states: its exact value (`at`), enclosed by its certified ball and on one
    side by its own decimal (rounded down for a lower bound, up for an upper one: so it lies between them), the decimal
    itself, and each other bound's decimal (`also`)."""
    out = []
    decimal_text = bound.get('decimal')
    decimal = number(decimal_text)
    exact = bound.get('at')
    if exact not in (None, '', 'unknown') and isinstance(exact, str):
        ball = BALL.fullmatch(bound.get('ball') or '')
        low, high = (number(ball.group(1)), number(ball.group(2))) if ball else (None, None)
        if decimal is not None:
            low, high = (max(low, decimal) if low is not None else decimal, high) if lower else \
                (low, min(high, decimal) if high is not None else decimal)
        out.append(Claim(exact, low, high))
    if decimal is not None:
        out.append(Claim(decimal_text, decimal, decimal))
    for alternative in bound.get('also') or []:
        text = alternative.get('decimal') if isinstance(alternative, dict) else None
        if (value := number(text)) is not None:
            out.append(Claim(text, value, value))
    return out


def distinct(claims: list[Claim]) -> tuple[Claim, ...]:
    """Each stated value once, with the narrowest enclosure any statement of it gives."""
    merged: dict[str, Claim] = {}
    for claim in claims:
        known = merged.get(claim.text)
        if known is None:
            merged[claim.text] = claim
            continue
        lows = [v for v in (known.low, claim.low) if v is not None]
        highs = [v for v in (known.high, claim.high) if v is not None]
        merged[claim.text] = Claim(claim.text, max(lows) if lows else None, min(highs) if highs else None)
    return tuple(merged.values())


def matrix_bounds(members, target: dict) -> StatedBounds:
    """Every certified bound on σ₁ valid at this target, read by value (StatedBounds)."""
    los, his, lo_previews, hi_previews = [], [], [], []
    for member in members:
        for side, claims, previews in (('lo', los, lo_previews), ('hi', his, hi_previews)):
            bound = member.get(side) or {}
            threshold = bound.get('validFrom') or {}
            valid = all(name in target and (minimum := number(value)) is not None and target[name] >= minimum
                        for name, value in threshold.items())
            stated = stated_claims(bound if valid else {'also': bound.get('also')}, side == 'lo')
            claims.extend(stated)
            # the previews: the bound's own decimal where it holds here, and the others' (evaluated at this target by
            # the certifier)
            for text in ([bound.get('decimal')] if valid else []) + [a.get('decimal') for a in bound.get('also') or []
                                                                      if isinstance(a, dict)]:
                if (value := number(text)) is not None:
                    previews.append((value, text))
    return StatedBounds(distinct(los), distinct(his),
                        max(lo_previews, key=lambda pair: pair[0], default=(None, None))[1],
                        min(hi_previews, key=lambda pair: pair[0], default=(None, None))[1])


def bound_strength(old: tuple[Claim, ...], new: tuple[Claim, ...], lower: bool):
    """Compare the strongest certified bounds that hold at one target."""
    if {claim.text for claim in old} == {claim.text for claim in new}:
        return None

    def stronger(left, right):
        return exceeds(left, right) if lower else exceeds(right, left)

    def strongest(claims):
        best = None
        for claim in claims:
            if best is None or stronger(claim, best) is True:
                best = claim
        return best

    before, after = strongest(old), strongest(new)
    values = (before.text if before else None, after.text if after else None)
    # A strict improvement must beat every old claim, even if their own order is undecided.
    if after and all(stronger(after, claim) is True for claim in old):
        return 'better', *values, 'up' if lower else 'down'
    if before and all(stronger(before, claim) is True for claim in new):
        return 'worse', *values, 'down' if lower else 'up'
    if (before and after and all(stronger(claim, before) is False for claim in new)
            and all(stronger(claim, after) is False for claim in old)):
        return None
    return 'not judged', *values, 'the exact bounds could not be ordered'


def exact_sigma(bounds: StatedBounds) -> Claim | None:
    """σ₁ itself where the report pins it: a lower bound equal to an upper bound."""
    return next((lo for lo in bounds.los for hi in bounds.his
                 if exceeds(lo, hi) is False and exceeds(hi, lo) is False), None)


def certificate_problem(bounds: StatedBounds, sigma: Claim | None) -> str | None:
    """Where the bounds cannot all hold: a lower bound above an upper bound, or (σ₁ pinned by the other report) a
    lower bound above σ₁ or an upper bound below it, each decided exactly."""
    for lo in bounds.los:
        for hi in bounds.his:
            if exceeds(lo, hi) is True:
                return f'hi {hi.text} is below lo {lo.text}'
    if sigma is not None:
        if (lo := next((lo for lo in bounds.los if exceeds(lo, sigma) is True), None)) is not None:
            return f'lo {lo.text} is above σ₁ = {sigma.text}'
        if (hi := next((hi for hi in bounds.his if exceeds(sigma, hi) is True), None)) is not None:
            return f'hi {hi.text} is below σ₁ = {sigma.text}'
    return None


def headline_results_not_written(old, new, ctx):
    """The headline's results that lowering refused at the size (`notWritten`, each with its reason; the next result
    on the headline's ladder is written instead): none refused is the headline's own result written."""
    if old == new:
        return None
    if not old:
        return 'worse', "the headline's own result is no longer written"
    return ('better', "the headline's own result is written") if not new else ('neither', 'text')


def tolerance(old, new, ctx):
    a, b = number(old), number(new)
    if old == new:
        return None
    if a is not None and b is not None and a <= TOLERANCE < b:
        return 'worse', f'past the stated tolerance {TOLERANCE}'
    if a is not None and b is not None and b <= TOLERANCE < a:
        return 'better', f'within the stated tolerance {TOLERANCE}'
    return 'neither', 'rounding of the written angles'


def count_formula(old, new, ctx):
    """A count's formula: closed turned opaque is worse, the reverse better; between closed forms, the exact values at
    the record's target and at shared targets of the same family and route."""
    if old == new:
        return None
    a, b = formula.closed(old), formula.closed(new)
    if a != b:
        return ('worse', 'a closed form turned into an opaque call') if a else \
            ('better', 'an opaque call turned into a closed form')
    if not a:
        return 'neither', 'text (neither is a closed form)'
    up = down = None
    reasons, evaluated = set(), 0
    for old_at, new_at in ctx['points']:
        try:
            x, y = formula.value(old, old_at), formula.value(new, new_at)
        except formula.NotEvaluated as err:
            reasons.add(str(err))
            continue
        evaluated += 1
        at = {name: value for name, value in old_at.items() if new_at.get(name) == value}
        if y > x and up is None:
            up = at
        if y < x and down is None:
            down = at
    if up is not None:
        return 'worse', f'up at {sizes_text(up)}'
    if down is not None:
        return 'better', f'down at {sizes_text(down)}, up nowhere evaluated'
    if not evaluated:
        return 'neither', 'text (not evaluated: ' + ('; '.join(sorted(reasons)) or 'no size') + ')'
    return 'neither', 'written another way, the same values where evaluated'


def neither(old, new, ctx):
    return ('neither', 'text, bytes, a counter or a name') if old != new else None


def sizes_text(at: dict) -> str:
    return ', '.join(f'{k} = {v}' for k, v in at.items()) or 'no parameter'


R, M, C, O = 'report.', 'report.frontier[].', 'report.circuits[].', 'report.obligations.obligations[].'
FIELDS = {
    'outcome': outcome, 'failed': bad_when_true, 'kind': neither, 'message': neither, 'files.*': neither,
    R + 'targets': neither, R + 'leastRequestedSizes.*': neither, R + 'warnings': neither, R + 'refusals': neither,
    R + 'explorationStopped': empty_good, R + 'explorationStopped.limit': empty_good,
    R + 'explorationNotFinished': empty_good, R + 'selectionNotFinished': empty_good,
    R + 'selectionExhaustive': good_when_true,  # the old layout, before selectionNotFinished
    R + 'work.steps': work, R + 'trace.rules': neither, R + 'trace.rules.*': neither, R + 'trace.explorationRules': neither,
    R + 'trace.explorationRules.*': neither, R + 'costModel.*': neither, R + 'sizeHints': neither,
    **{R + 'work.' + k: neither
       for k in ('classes', 'nodes', 'held', 'expressions', 'matrixEntries', 'passes', 'bits', 'labels', 'joinPairs',
                 'formulaSize', 'questionsAskedOfMath', 'questionsAnsweredFromMemory')},
    # a frontier member, at the record's one size
    M + 'realization': neither, M + 'parts': neither, M + 'headline': neither, M + 'blockers': neither,
    M + 'alpha.expression': neither, M + 'alpha.at': neither, M + 'alpha.decimal': neither,
    M + 'alphaFoundByLowering': neither, M + 'alphaCost.expression': neither, M + 'alphaCost.at': neither,
    M + 'alphaCost.decimal': neither, M + 'efficient': good_when_true, M + 'countsAre': counts_are,
    M + 'alphaPolylog.verdict': verdict_of_realization, M + 'alphaPolylog.cause': neither,
    M + 'ratio.low': neither, M + 'ratio.high': neither, M + 'excludedAtSize': neither,
    **{M + f'{side}.{k}': neither for side in ('lo', 'hi')
       for k in ('expression', 'rule', 'validFrom.*', 'validFrom', 'at', 'decimal', 'ball', 'also')},
    **{M + f'{c}.expression': count_formula for c in COUNTS},
    **{M + f'{c}.{cell}': lower for c in COUNTS for cell in PRICE_CELLS},
    M + 'verdicts.tight.verdict': verdict_of_realization, M + 'verdicts.tight.constant': constant,
    M + 'verdicts.tight.witness': neither, M + 'verdicts.tight.witness.*': neither,
    M + 'verdicts.tight.from': neither,  # `from`: the old layout
    # the claims proved before a cut witness search completed on retry, beside the verdict and its constant, which
    # are judged: text, as a bound's `also` is
    M + 'verdicts.tight.also': neither,
    M + 'verdicts.tight.from.*': neither, M + 'verdicts.bounded.verdict': verdict_of_matrix,
    M + 'verdicts.bounded.witness': neither, M + 'verdicts.bounded.witness.*': neither, M + 'verdicts.tried': neither,
    M + 'verdicts.stoppedBy': neither,  # the budgets that stopped certification: the verdicts say what it cost
    # a written circuit: as built, and as written (after the passes)
    **{C + k: lower for k in ('t', 'r', 'qubits', 'gates', 'depth', 'unitaryT')},
    **{C + 'afterPasses.' + k: lower for k in ('t', 'r', 'qubits', 'gates', 'depth')},
    C + 'target': neither, C + 'headline': neither, **{C + key: neither for key in CIRCUIT_FILES},
    C + 'refusal': neither, C + 'notWritten': headline_results_not_written,
    # the result written in place of a refused headline result: its circuit's counts are judged by the fields above
    C + 'writtenInstead.realization': neither, C + 'writtenInstead.alpha': neither,
    C + 'writtenInstead.alphaExact': neither,
    **{C + 'layout.' + k: neither for k in ('columns', 'rows', 'columnShape', 'rowShape', 'postselectedColumns',
                                            'ancillas.start', 'ancillas.postselectedOn', 'ancillas.qubits')},
    **{C + f'{k}.{d}': neither for k in ('angles', 'expressions') for d in ('count', 'sha256')},
    **{C + f'{k}.{d}': tolerance for k in ('delta', 'normalizedError') for d in ('printed', 'doubles')},
    # an obligation, its path condition read in full from the report's guards table (each guard once: the table, text)
    **{O + k: neither
       for k in ('location', 'code', 'convention', 'site', 'obligation', 'path', 'witness', 'witness.*')},
    O + 'state': proved, R + 'obligations.guards': neither,
}
# A dictionary a field lives in, given as null or empty (a refused circuit's counts, a member without a bound): text.
PARENTS = frozenset('.'.join(p.split('.')[:k]) for p in FIELDS for k in range(1, p.count('.') + 1)) - set(FIELDS)
FIELDS.update(dict.fromkeys(PARENTS, neither))
# A member's fields that are lists with one entry per target size (one size per record: the entry is the value);
# the old build gave the verdicts as one value (the paper guard's same()).
PER_SIZE = ('alpha.at', 'alpha.decimal', 'alphaCost.at', 'alphaCost.decimal', 'model.cost.at', 'model.cost.decimal',
            'countsAre', 'ratio.low', 'ratio.high',
            *(f'{c}.{k}' for c in COUNTS for k in ('at', 'decimal')),
            *(f'{s}.{k}' for s in ('lo', 'hi') for k in ('expression', 'rule', 'validFrom', 'at', 'decimal', 'ball')),
            'verdicts.tight.verdict', 'verdicts.tight.constant', 'verdicts.tight.witness', 'verdicts.tight.from',
            'verdicts.bounded.verdict', 'verdicts.bounded.witness')
# Per size in the new build (a list of lists), one list for the compile in the old layout, its entries' decimals per
# size.
PER_SIZE_LISTS = ('lo.also', 'hi.also', 'verdicts.tight.also', 'verdicts.tried', 'verdicts.stoppedBy')
# A dictionary with named entries uses `*` in FIELDS. A rule in only one build counts as a layout difference.
NAMED = (R + 'trace.rules', R + 'trace.explorationRules', 'files', R + 'leastRequestedSizes', R + 'costModel',
         M + 'lo.validFrom', M + 'hi.validFrom', M + 'verdicts.tight.from', M + 'verdicts.tight.witness',
         M + 'verdicts.bounded.witness', O + 'witness')
LAYOUT_BY_NAME = (R + 'trace.rules', R + 'trace.explorationRules')
OPTIONAL_FIELDS = frozenset(R + suffix for suffix in (
    'explorationStopped', 'explorationStopped.limit', 'explorationNotFinished',
))  # An omitted record or list means exploration finished.
# What the paper quotes (the paper guard's rules): every quoted row keeps its least-α headline's α and verdicts (the
# headline marked least α, or both); a quoted circuit (the paper's programs, the RQ3 families, the RQ4 benchmarks) keeps
# its bytes, and so every count of it.
QUOTED_HEADLINE = ('alpha.decimal', 'alpha.at', 'efficient', 'alphaPolylog.verdict', 'verdicts.tight.verdict',
                   'verdicts.tight.constant', 'verdicts.bounded.verdict')
